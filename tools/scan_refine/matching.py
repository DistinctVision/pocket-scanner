"""Find co-visible frames and verify RGB-D feature matches in metric space."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from tools.slam_replay.native import NeuralMatcher
from tools.splat_training.capture import Capture, Intrinsics

from .arrays import DepthMap, Indices, Matches, Poses


@dataclass
class Features:
    """Camera-space XYZ points in metres and the descriptor for each row."""

    xyz: NDArray[np.float64]
    descriptors: NDArray[np.float32]


FrameFeatures = tuple[Features, Features]


def unproject(
    uv: NDArray[np.float32 | np.float64 | np.intp],
    z: NDArray[np.float32 | np.float64],
    intrinsics: Intrinsics | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Lift N pixel coordinates and axial depths to N×3 camera-space points."""
    fx, fy, cx, cy = intrinsics
    return np.column_stack(((uv - (cx, cy)) / (fx, fy), np.ones(len(z)))) * z[:, None]


def lift(
    uv: NDArray[np.float32 | np.float64],
    descriptors: NDArray[np.float32],
    depth: DepthMap,
    intrinsics: Intrinsics,
) -> Features:
    """Keep descriptors whose 5×5 depth neighborhood gives a stable median."""
    h, w = depth.shape
    x, y = np.rint(uv).astype(int).T
    dx, dy = np.mgrid[-2:3, -2:3].reshape(2, -1)
    patches = depth[
        np.clip(y[:, None] + dy, 0, h - 1), np.clip(x[:, None] + dx, 0, w - 1)
    ]
    low, z, high = np.percentile(patches, [20, 50, 80], axis=1)
    good = (z > 0.2) & (z < 6) & (high - low < 0.025 + 0.012 * z * z)
    return Features(unproject(uv[good], z[good], intrinsics), descriptors[good])


def extract(capture: Capture, depths: Sequence[DepthMap]) -> Iterator[FrameFeatures]:
    """Yield XFeat and RootSIFT features, in that order, for each keyframe."""
    models = Path(__file__).resolve().parents[2] / "android/app/src/main/assets/slam"
    net = NeuralMatcher(models)
    sift = cv2.SIFT.create(nfeatures=650, contrastThreshold=0.015)
    for view, depth in zip(capture.views, depths):
        gray = np.asarray(capture.color(view).convert("L"))
        resized = cv2.resize(gray, (384, 288), interpolation=cv2.INTER_AREA)
        xy, features = net.features(np.asarray(resized, dtype=np.uint8))
        uv = (xy[0] + 0.5) * np.array(
            [view.width / 384, view.height / 288], np.float32
        ) - 0.5
        # OpenCV accepts None for an unrestricted mask, omitted in the 4.12 stubs.
        points, desc = sift.detectAndCompute(gray, None)  # type: ignore[call-overload]
        if desc is None:
            desc = np.empty((0, 128), np.float32)
        rootsift = np.sqrt(desc / (desc.sum(1, keepdims=True) + 1e-8))
        yield (
            lift(uv, features[0], depth, view.intrinsics),
            lift(
                np.array([p.pt for p in points]).reshape(-1, 2),
                rootsift,
                depth,
                view.intrinsics,
            ),
        )


def candidates(poses: Poses) -> list[tuple[int, int]]:
    """Use several depths along each optical axis, with temporal non-maximum suppression."""
    origin, axis = poses[:, :3, 3], poses[:, :3, 2]
    cosine = axis @ axis.T
    distances = []
    for depth in (1.0, 2.0, 3.5):
        points = origin + depth * axis
        distances.append(np.linalg.norm(points[:, None] - points, axis=2) / depth)
    score = np.minimum.reduce(distances) + 0.25 * (1 - cosine)
    n = len(poses)
    pairs = {(i, j) for i in range(n) for j in range(i + 1, min(n, i + 6))}
    for i in range(n):
        selected: list[int] = []
        for j in score[i].argsort():
            if score[i, j] > 1.05 or len(selected) >= 12:
                break
            if (
                abs(i - j) <= 5
                or cosine[i, j] < -0.3
                or any(abs(j - k) < 5 for k in selected)
            ):
                continue
            selected.append(int(j))
            pairs.add((min(i, int(j)), max(i, int(j))))
    return sorted(pairs)


def mutual(
    left: NDArray[np.float32 | np.float64],
    right: NDArray[np.float32 | np.float64],
    ratio: float,
) -> tuple[Indices, Indices] | Indices:
    """Return indices passing mutual nearest-neighbor and ratio tests.

    Unpack as left and right indices. With fewer than two descriptors on
    either side, the result is an empty 2×0 index array.
    """
    if min(len(left), len(right)) < 2:
        return np.empty((2, 0), dtype=int)
    scores = left @ right.T
    best = scores.argmax(1)
    a = np.flatnonzero(scores.argmax(0)[best] == np.arange(len(left)))
    b = best[a]
    top = scores[a, b]
    scores[a, b] = -np.inf
    good = (1 - top) < ratio**2 * (1 - scores[a].max(1))
    return a[good], b[good]


def rigid(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit a proper rotation and translation for row vectors y ≈ x @ R + t, optionally batched."""
    a, b = x.mean(-2, keepdims=True), y.mean(-2, keepdims=True)
    u, _, vt = np.linalg.svd((x - a).swapaxes(-1, -2) @ (y - b))
    u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
    r = u @ vt
    return r, b - a @ r


def verify(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    minimum: int,
    seed: int,
) -> NDArray[np.bool_] | None:
    """Return a RANSAC inlier mask or None for weak or poorly spread matches."""
    if len(x) < minimum:
        return None
    samples = np.random.default_rng(seed).integers(len(x), size=(96, 3))
    a, b = x[samples], y[samples]
    cross = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    valid = np.linalg.norm(cross, axis=1) > 0.004
    if not valid.any():
        return None
    r, t = rigid(a[valid], b[valid])
    limit = np.minimum(0.09, 0.025 + 0.005 * (x[:, 2] ** 2 + y[:, 2] ** 2))

    def error(r: NDArray[np.float64], t: NDArray[np.float64]) -> NDArray[np.float64]:
        """Normalize each alignment error by its depth-dependent inlier threshold."""
        return np.linalg.norm(x @ r + t - y, axis=-1) / limit

    errors = error(r, t)
    mask = errors[np.argmin(np.minimum(errors**2, 1).sum(1))] < 1
    for _ in range(2):
        if mask.sum() < minimum:
            return None
        r, t = rigid(x[mask], y[mask])
        mask = error(r, t) < 1
    if mask.sum() < max(minimum, 0.25 * len(x)):
        return None
    spread = np.linalg.svd(x[mask] - x[mask].mean(0), compute_uv=False) / np.sqrt(
        mask.sum()
    )
    if spread[1] < 0.04:
        return None
    return mask


def match_pair(
    i: int,
    j: int,
    features: Sequence[FrameFeatures],
    poses: Poses,
) -> Matches | None:
    """Return up to 64 verified correspondences or None for a rejected frame pair."""
    rows = []
    for left, right, ratio in zip(features[i], features[j], (0.9, 0.83)):
        left_ids, right_ids = mutual(left.descriptors, right.descriptors, ratio)
        rows.append(np.column_stack((left.xyz[left_ids], right.xyz[right_ids])))
    points = np.vstack(rows)
    loop = j - i >= 20
    mask = verify(points[:, :3], points[:, 3:], 12 if loop else 7, i * len(poses) + j)
    if mask is None:
        return None
    x, y = points[mask, :3], points[mask, 3:]
    a = x @ poses[i, :3, :3].T + poses[i, :3, 3]
    b = y @ poses[j, :3, :3].T + poses[j, :3, 3]
    delta = np.linalg.norm(a - b, axis=1)
    if np.median(delta) > (0.85 if loop else 0.35):
        return None
    # Cap the influence of highly textured regions.
    if len(x) > 64:
        idx = np.linspace(0, len(x) - 1, 64, dtype=int)
        x, y = x[idx], y[idx]
    return np.column_stack((np.full(len(x), i), np.full(len(x), j), x, y))
