"""Refine a saved .pscan from its own poses and RGB-D keyframes."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict, TypeVar
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
from numpy.typing import NDArray

from tools.splat_training.capture import Capture, Intrinsics

from .arrays import Matches, Poses
from .dense import Dense
from .fusion import integrate, save
from .matching import candidates, extract, match_pair
from .solver import residuals, solve, transform


class AlignmentMetrics(TypedDict):
    """Match counts and 3D and reprojection errors for a subset of frame pairs."""

    pairs: int
    matches: int
    median_cm: float
    p95_cm: float
    median_px: float
    p95_px: float


def validate(capture: Capture) -> Poses:
    """Check calibration and return one rigid camera-to-world transform per frame."""
    views = capture.views
    frames = json.loads(capture.archive.read("manifest.json"))["frames"]
    if len(views) != len(frames):
        raise ValueError("Mixed image sizes or mesh-only frames are unsupported")
    if len(views) < 3 or min(capture.width, capture.height) < 32:
        raise ValueError("Need at least three RGB-D views of at least 32x32")
    if (
        any(v.intrinsics != views[0].intrinsics for v in views)
        or min(views[0].intrinsics[:2]) <= 0
    ):
        raise ValueError("Expected fixed intrinsics with positive focal lengths")
    poses = np.stack([v.pose for v in views]).astype(float)
    r = poses[:, :3, :3]
    if (
        not np.allclose(poses[:, 3], (0, 0, 0, 1))
        or not np.allclose(r.swapaxes(1, 2) @ r, np.eye(3), atol=0.001)
        or (np.linalg.det(r) < 0).any()
    ):
        raise ValueError("Invalid camera-to-world transform")
    return poses


_Rows = TypeVar("_Rows", Matches, NDArray[np.intp])


def split(pairs: _Rows) -> tuple[_Rows, _Rows]:
    """Hold out whole frame pairs, keeping small graphs entirely in the fit set."""
    i, j = pairs[:, :2].T.astype(int)
    held = (17 * i + 31 * j) % 10 == 0
    if held.all() or len(np.unique(pairs[:, :2], axis=0)) < 10:
        held[:] = False
    return pairs[~held], pairs[held]


def measure(
    poses: Poses, points: Matches, intrinsics: Intrinsics
) -> AlignmentMetrics | None:
    """Measure 3D and reprojection errors or return None for an empty subset."""
    if not len(points):
        return None
    i, j = points[:, :2].T.astype(int)
    local = transform(np.linalg.inv(poses), j, transform(poses, i, points[:, 2:5]))
    observed = points[:, 5:]
    uv = (
        local[:, :2] / np.maximum(local[:, 2:], 0.001)
        - observed[:, :2] / observed[:, 2:]
    )
    px = np.linalg.norm(uv * intrinsics[:2], axis=1)
    cm = 100 * np.linalg.norm(residuals(poses, points), axis=1)
    return {
        "pairs": len(np.unique(points[:, :2], axis=0)),
        "matches": len(points),
        "median_cm": float(np.median(cm)),
        "p95_cm": float(np.percentile(cm, 95)),
        "median_px": float(np.median(px)),
        "p95_px": float(np.percentile(px, 95)),
    }


def refine(
    capture: Capture,
    output: Path,
    voxel: float,
    ablation: bool,
    sparse_only: bool,
) -> None:
    """Fit poses and write metrics and a new scan into an existing output directory.

    Voxel spacing is in metres. Ablation also saves intermediate poses and
    scores the local and loop-closure stages separately.
    """
    poses = validate(capture)
    intrinsics = capture.views[0].intrinsics
    depths = [capture.depth(v) for v in capture.views]
    print(f"Extracting XFeat and RootSIFT from {len(poses)} frames", flush=True)
    features = list(extract(capture, depths))
    edges = candidates(poses)
    print(f"Verifying {len(edges)} candidate pairs", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        matches = pool.map(
            lambda edge: match_pair(edge[0], edge[1], features, poses), edges
        )
        accepted = [m for m in matches if m is not None]
    if not accepted:
        raise ValueError("No verified RGB-D matches")
    train, test = split(np.vstack(accepted))
    # Release the per-frame descriptors before constructing the dense system.
    features.clear()
    accepted.clear()
    train_edges = np.unique(train[:, :2], axis=0)
    stages: dict[str, dict[str, AlignmentMetrics | None]] = {}
    report = {
        "frames": len(poses),
        "candidates": len(edges),
        "fit_pairs": len(train_edges),
        "long_range_fit_pairs": int(
            np.sum(train_edges[:, 1] - train_edges[:, 0] >= 20)
        ),
        "matched_frames": len(np.unique(train_edges)),
        "voxel_m": voxel,
        "dense": not sparse_only,
        "stages": stages,
    }

    def record(name: str, result: Poses) -> None:
        """Score one stage against the same fitting and held-out correspondences."""
        if ablation:
            np.save(output / f"{name}.npy", result, allow_pickle=False)
        stages[name] = {
            "fit": measure(result, train, intrinsics),
            "held_out": measure(result, test, intrinsics),
            "held_out_long_range": measure(
                result, test[test[:, 1] - test[:, 0] >= 20], intrinsics
            ),
        }
        print(name, stages[name]["held_out_long_range"], flush=True)

    record("original", poses)
    focal = intrinsics[0]
    if ablation:
        nearby = train[train[:, 1] - train[:, 0] < 20]
        if len(nearby):
            record("local_only", solve(poses, nearby, focal, 11))
        record("loops", solve(poses, train, focal, 5))
        if not sparse_only:
            record("loops_rgbd", solve(poses, train, focal, 11))

    if sparse_only:
        result = solve(poses, train, focal, 11)
    else:
        gray = np.stack(
            [
                cv2.GaussianBlur(
                    np.asarray(capture.color(v).convert("L")), (7, 7), 1.6
                )[::2, ::2]
                for v in capture.views
            ],
            dtype=np.uint8,
        )
        depth = np.stack(
            [cv2.medianBlur(d, 5)[::2, ::2] for d in depths], dtype=np.float32
        )
        dense = Dense(gray, depth, intrinsics, train)
        result = solve(poses, train, focal, 19, dense)
    if not np.isfinite(result).all():
        raise ValueError("Refinement diverged")
    record("refined", result)
    baseline = stages["original"]["held_out"]
    final = stages["refined"]["held_out"]
    if (
        baseline
        and final
        and (
            final["median_cm"] > baseline["median_cm"]
            or final["median_px"] > baseline["median_px"]
        )
    ):
        print(
            "Warning: held-out alignment regressed. Inspect summary.json before using this scan."
        )
    if not report["long_range_fit_pairs"]:
        print("Warning: no verified long-range constraints for loop closure.")
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Integrating RGB-D frames", flush=True)
    mesh = integrate(capture, result, depths, voxel)
    save(capture, result, mesh, output / "refined.pscan")
    print(output / "refined.pscan")


def main() -> None:
    """Parse refinement options and create a fresh output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for refined.pscan and summary.json",
    )
    parser.add_argument("--voxel-cm", type=int, choices=(2, 4, 6, 8), default=8)
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Also measure local-only and sparse-only solutions",
    )
    parser.add_argument(
        "--sparse-only",
        action="store_true",
        help="Skip dense alignment of depth and brightness",
    )
    args = parser.parse_args()
    cv2.setNumThreads(2)
    try:
        with ZipFile(args.scan) as archive:
            capture = Capture(archive)
            args.output.mkdir(parents=True, exist_ok=False)
            refine(
                capture,
                args.output,
                args.voxel_cm / 100,
                args.ablation,
                args.sparse_only,
            )
    except (OSError, ValueError, KeyError, RuntimeError, BadZipFile) as exc:
        parser.exit(1, f"Refinement failed: {exc}\n")


if __name__ == "__main__":
    main()
