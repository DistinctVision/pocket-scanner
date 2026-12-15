"""Convert aligned Pocket Scanner frames to model tensors and back."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from tools.splat_training.capture import View

SIDES = {"small": 392, "metric": 504, "sam3": 1008}
FloatMap = NDArray[np.float32]


def fit(width: int, height: int, side: int) -> tuple[int, int, int, int]:
    """Centered aspect-preserving placement of a camera image in a square."""
    scale = side / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    return (side - w) // 2, (side - h) // 2, w, h


def write_input(path: Path, image: Image.Image, model: str, point: tuple[float, float] | None) -> None:
    """Write CHW pixels followed, for SAM3, by a positive point in network pixels."""
    side = SIDES[model]
    if model == "sam3":
        if point is None or not (0 <= point[0] < image.width and 0 <= point[1] < image.height):
            raise ValueError("SAM3 needs a point inside the original frame")
        resized = image.resize((side, side), Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, np.float32) / 127.5 - 1
    else:
        x, y, w, h = fit(*image.size, side)
        resized = image.resize((w, h), Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, np.float32) / 255
        pixels = np.pad(pixels, ((y, side - h - y), (x, side - w - x), (0, 0)), mode="edge")
        pixels -= [0.485, 0.456, 0.406]
        pixels /= [0.229, 0.224, 0.225]
    with path.open("wb") as stream:
        pixels.transpose(2, 0, 1).astype("<f4", copy=False).tofile(stream)
        if model == "sam3" and point is not None:
            (np.array(point) * side / image.size).astype("<f4").tofile(stream)


def restore(raw: FloatMap, view: View) -> FloatMap:
    """Remove padding before upsampling to the original camera grid."""
    x, y, w, h = fit(view.width, view.height, raw.shape[0])
    crop = Image.fromarray(raw[y : y + h, x : x + w])
    return np.asarray(crop.resize((view.width, view.height), Image.Resampling.BILINEAR))


def meters(depth: FloatMap, sky: FloatMap, view: View) -> FloatMap:
    """DA3 Metric predicts canonical depth for a 300 px focal length."""
    fx, fy = view.intrinsics[:2]
    if min(fx, fy) <= 0:
        raise ValueError("Invalid focal length")
    _, _, w, h = fit(view.width, view.height, depth.shape[0])
    focal = (fx * w / view.width + fy * h / view.height) / 2
    z = restore(depth, view) * (focal / 300)
    return np.where((restore(sky, view) < 0.5) & (z > 0) & np.isfinite(z), z, 0)


def z16(depth: FloatMap, scale: float) -> NDArray[np.uint16]:
    """Encode axial metres as little-endian sensor units. Invalid readings stay zero."""
    raw = np.rint(depth * scale)
    return np.where((raw > 0) & (raw <= 65535), raw, 0).astype("<u2")


def comparison(predicted: FloatMap, sensor: FloatMap) -> dict[str, float | int]:
    """Measure disagreement on shared valid pixels without fitting to the sensor."""
    valid = (sensor > 0.2) & (sensor < 6)
    overlap = valid & (predicted > 0) & np.isfinite(predicted)
    stats = {"reference_pixels": int(valid.sum()), "overlap_pixels": int(overlap.sum())}
    if not overlap.any():
        return stats
    reference = sensor[overlap]
    estimate = predicted[overlap]
    error = np.abs(estimate - reference)
    return {
        **stats,
        "median_abs_cm": float(np.median(error) * 100),
        "p95_abs_cm": float(np.percentile(error, 95) * 100),
        "abs_rel": float(np.mean(error / reference)),
        "median_ratio": float(np.median(estimate / reference)),
    }


def select_mask(masks: FloatMap, scores: FloatMap, presence: float, view: View) -> NDArray[np.bool_]:
    """Select the predicted best mask and resize logits before thresholding."""
    if not np.isfinite(scores).all() or not np.isfinite(presence) or not np.isfinite(masks).all():
        raise ValueError("Non-finite SAM3 output")
    logits = Image.fromarray(masks[np.argmax(scores)])
    full = logits.resize((view.width, view.height), Image.Resampling.BILINEAR)
    return (np.asarray(full) > 0) & (presence > 0)
