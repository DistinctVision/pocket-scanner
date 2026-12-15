"""Run an Android CPU probe on selected .pscan keyframes, leaving the capture intact."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from tools.splat_training.capture import Capture, View

from .frames import (
    SIDES,
    FloatMap,
    comparison,
    meters,
    restore,
    select_mask,
    write_input,
    z16,
)

FILES = {
    "metric": ["metric.onnx", "metric.onnx_data"],
    "small": ["DA3-SMALL-392.onnx"],
    "sam3": [
        "sam3.onnx",
        "vision_encoder_q4.onnx_data",
        "prompt_encoder_mask_decoder.onnx",
        "prompt_encoder_mask_decoder.onnx_data",
    ],
}
OUTPUTS = {"metric": ["depth", "sky"], "small": ["depth"], "sam3": ["scores", "masks", "object"]}


def android(serial: str, cache: Path, work: Path, model: str, count: int) -> list[dict]:
    """Run one session on the chosen ARM64 device. No APK, root or camera required."""
    adb = ["adb", "-s", serial]
    files = [cache / name for name in ["probe", "jni/arm64-v8a/libonnxruntime.so", *FILES[model]]]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run build.sh and prepare first.")
    remote = subprocess.check_output(
        [*adb, "shell", "mktemp -d /data/local/tmp/pocket-XXXXXXXX"], text=True
    ).strip()
    if not re.fullmatch(r"/data/local/tmp/pocket-[A-Za-z0-9]{8}", remote):
        raise RuntimeError(f"Unexpected device directory {remote!r}")
    try:
        subprocess.run([*adb, "push", *files, *work.glob("*.input"), remote + "/"], check=True)
        cmd = f"cd {remote} && chmod 700 probe && LD_LIBRARY_PATH=. ./probe {model} {count}"
        stats = subprocess.check_output([*adb, "shell", cmd], text=True)
        rows = [json.loads(line) for line in stats.splitlines()]
        if len(rows) != count:
            raise RuntimeError("Incomplete inference")
        for i in range(count):
            outputs = [f"{remote}/{i}.{ext}" for ext in OUTPUTS[model]]
            subprocess.run([*adb, "pull", *outputs, work], check=True)
        return rows
    finally:
        subprocess.run([*adb, "shell", "rm", "-rf", remote], check=False)


def process(
    capture: Capture, view: View, model: str, work: Path, index: int, output: Path, stats: dict
) -> FloatMap | None:
    """Save aligned predictions. Return depth suitable for fusion when available."""

    def read(name: str) -> FloatMap:
        return np.fromfile(work / f"{index}.{name}", "<f4")

    if model == "sam3":
        scores = read("scores")
        presence = read("object").item()
        mask = select_mask(read("masks").reshape(3, 288, 288), scores, presence, view)
        stats.update(
            predicted_iou=float(scores.max()), object_logit=presence, mask_pixels=int(mask.sum())
        )
        Image.fromarray(mask).save(output / f"{view.id}.mask.png")
        raw = np.where(mask, capture.raw_depth(view), 0).astype("<u2")
    else:
        side = SIDES[model]
        depth = read("depth").reshape(side, side)
        if not np.isfinite(depth).all() or not (depth > 0).any():
            raise ValueError(f"Invalid depth for frame {view.id}")
        if model == "small":
            relative = restore(depth, view)
            np.save(output / f"{view.id}.relative.npy", relative)
            # Diagnostic only. The sensor is required to estimate this scale for each view.
            sensor = capture.depth(view)
            valid = (sensor > 0.2) & (sensor < 6) & (relative > 0)
            if valid.any():
                scale = float(np.median(sensor[valid] / relative[valid]))
                stats.update(sensor_scale=scale, after_scale=comparison(relative * scale, sensor))
            return None
        metric = meters(depth, read("sky").reshape(side, side), view)
        stats.update(comparison(metric, capture.depth(view)))
        raw = z16(metric, capture.depth_scale)
    raw.tofile(output / f"{view.id}.z16")
    return raw.astype(np.float32) / capture.depth_scale


def main() -> None:
    """Write sidecars, per-frame measurements and optionally a mesh of the selected views."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("model", choices=FILES)
    parser.add_argument("--device", required=True, help="adb serial")
    parser.add_argument("--frames", type=int, nargs="+", required=True, help="manifest IDs")
    parser.add_argument(
        "--point",
        type=float,
        nargs=2,
        action="append",
        metavar=("X", "Y"),
        help="SAM3 positive point in original pixels, repeat once per frame",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mesh-cm", type=float, help="also fuse these views at this voxel size")
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/pocket-scanner/neural-frames"
    )
    args = parser.parse_args()
    if len(set(args.frames)) != len(args.frames):
        parser.error("Duplicate frame IDs")
    if len(args.point or []) != (len(args.frames) if args.model == "sam3" else 0):
        parser.error("Specify exactly one --point per frame for SAM3 only")
    if args.mesh_cm is not None and (args.model == "small" or not 1 <= args.mesh_cm <= 100):
        parser.error("Mesh requires metric or sam3 and a voxel size of 1–100 cm")
    with ZipFile(args.scan) as archive, TemporaryDirectory() as temp:
        work = Path(temp)
        capture = Capture(archive)
        by_id = {v.id: v for v in capture.views}
        if missing := set(args.frames) - by_id.keys():
            parser.error(f"Missing training frames at the first resolution: {sorted(missing)}")
        capture.views = [by_id[i] for i in args.frames]
        for i, view in enumerate(capture.views):
            point = tuple(args.point[i]) if args.point else None
            write_input(work / f"{i}.input", capture.color(view), args.model, point)
        args.output.mkdir(parents=True, exist_ok=False)
        rows = android(args.device, args.cache, work, args.model, len(capture.views))
        depths = []
        for i, (view, stats) in enumerate(zip(capture.views, rows, strict=True)):
            stats["id"] = view.id
            if args.point:
                stats["point"] = args.point[i]
            z = process(capture, view, args.model, work, i, args.output, stats)
            if args.mesh_cm is not None:
                depths.append(z)
        report = {
            "model": args.model,
            "device": args.device,
            "width": capture.width,
            "height": capture.height,
            "depthScale": float(capture.depth_scale),
            "frames": rows,
            "voxel_cm": args.mesh_cm,
        }
        (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if args.mesh_cm is not None:
            from tools.scan_refine.fusion import integrate

            poses = np.stack([view.pose for view in capture.views]).astype(float)
            mesh = integrate(capture, poses, depths, args.mesh_cm / 100)
            (args.output / "mesh.ply").write_bytes(mesh)


if __name__ == "__main__":
    main()
