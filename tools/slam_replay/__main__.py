"""Replay a recorded RGB-D sequence with Stella ORB and neural recovery."""

import argparse
import csv
import json
import math
import os
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict
from zipfile import BadZipFile

import numpy as np
import yaml
from numpy.typing import NDArray

from .build import DEFAULT_CACHE, download, native_library
from .inputs import Sequence, open_sequence
from .native import NeuralMatcher, Tracker

Occlusion = tuple[float, float]
StellaConfig = dict[str, Any]  # Preserve additional user-defined YAML sections.


class Recovery(TypedDict):
    """Time of recovery, duration of tracking loss and method used."""

    timestamp: float
    lost_ms: float
    via: str


class Summary(TypedDict):
    """Statistics for one tracker mode and occlusion profile."""

    frames: int
    tracked_frames: int
    lost_frames: int
    occluded_frames: int
    median_frame_ms: float
    p95_frame_ms: float
    ate_rmse_m: float | None
    neural_attempts: int
    submitted_priors: int
    recoveries: list[Recovery]


_MODELS = Path(__file__).resolve().parents[2] / "android/app/src/main/assets/slam"
_VOCAB = "https://raw.githubusercontent.com/stella-cv/FBoW_orb_vocab/708407ae4cd59219b996eda7ed1f4562c7ae106a/orb_vocab.fbow"
_DEMO_NAME = "rgbd_dataset_freiburg1_xyz"
_DEMO_URL = "https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/" + _DEMO_NAME + ".tgz"
_DEMO_OCCLUSIONS = [(6.0, 6.35), (12.0, 12.65), (18.0, 18.70), (24.0, 24.65)]


@dataclass(frozen=True)
class Sample:
    """One replay frame with time in seconds and an optional row-major 4×4 pose."""

    timestamp: float
    occluded: bool
    state: str
    frame_ms: float
    pose: tuple[float, ...] | None
    matches: int
    inliers: int
    prior: bool
    inference_ms: float
    recovered_ms: float | None


def demo_sequence(cache: Path) -> Path:
    """Extract the TUM fr1/xyz demo once and return the cached dataset directory."""
    dataset = cache / _DEMO_NAME
    if not dataset.is_dir():
        archive = download(_DEMO_URL, cache / (_DEMO_NAME + ".tgz"))
        with TemporaryDirectory(dir=cache) as temporary, tarfile.open(archive, "r:gz") as source:
            source.extractall(temporary, filter="data")
            (Path(temporary) / _DEMO_NAME).rename(dataset)
    return dataset


def replay_config(sequence: Sequence, custom: StellaConfig, neural: bool) -> StellaConfig:
    """Merge sequence calibration and user overrides into a grayscale RGB-D Stella configuration."""
    for section in ("Camera", "Tracking", "Preprocessing", "Feature", "Mapping"):
        if section in custom and not isinstance(custom[section], dict):
            raise ValueError(f"Expected a mapping in Stella's {section} section")
    camera: StellaConfig = dict(sequence.camera) | {"setup": "RGBD", "model": "perspective", "depth_threshold": 6.0}
    camera.update(custom.get("Camera", {}))
    camera["color_order"] = "Gray"
    camera.setdefault("focal_x_baseline", camera["fx"] * 0.05)
    if camera["setup"] != "RGBD" or camera["model"] != "perspective":
        raise ValueError("The replay needs a perspective RGBD Stella camera")
    tracking = {
        "margin_local_map_projection": 10.0,
        "reloc_distance_threshold": 0.6 if neural else 0.2,
        "reloc_angle_threshold": 0.65 if neural else 0.45,
    }
    preprocessing = {"min_size": 500, "depthmap_factor": sequence.depth_factor}
    feature = {
        "name": "default ORB feature extraction setting", "scale_factor": 1.2,
        "num_levels": 6, "ini_fast_threshold": 20, "min_fast_threshold": 7,
    }
    mapping = {"baseline_dist_thr": 0.05, "redundant_obs_ratio_thr": 0.9}
    return custom | {
        "Camera": camera,
        "Tracking": tracking | custom.get("Tracking", {}),
        "Preprocessing": preprocessing | custom.get("Preprocessing", {}),
        "Feature": feature | custom.get("Feature", {}),
        "Mapping": mapping | custom.get("Mapping", {}),
    }


def run_sequence(
    sequence: Sequence,
    config: Path,
    library: Path,
    vocab: Path,
    matcher: NeuralMatcher | None,
    occlusions: list[Occlusion],
    output: Path,
    realtime: bool,
) -> list[Sample]:
    """Write a per-frame CSV and return samples for the run summary.

    Occlusion windows are inclusive and measured in seconds from the sequence
    origin. Both grayscale and depth are blanked during these windows.
    """
    settings = yaml.safe_load(config.read_text())["Camera"]
    shape = settings["rows"], settings["cols"]
    samples = []
    with Tracker(library, vocab, config, matcher) as tracker, output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "timestamp", "seconds", "occluded", "state", "frame_ms", "matches", "inliers",
            "neural_ms", "submitted_prior", "recovered_ms", "pose_valid",
            *(f"pose_{r}{c}" for r in range(4) for c in range(4)),
        ])
        start = time.monotonic()
        for i, timestamp in enumerate(sequence.timestamps):
            seconds = timestamp - sequence.origin
            gray, depth = sequence.load(i)
            if gray.shape != shape or depth.shape != shape:
                raise ValueError(f"Frame {i} has shape {gray.shape}, expected {shape} from the Stella config")
            occluded = any(begin <= seconds <= end for begin, end in occlusions)
            if occluded:
                gray = np.zeros_like(gray)
                depth = np.zeros_like(depth)
            delay = start + seconds - time.monotonic()
            if realtime and delay > 0:
                time.sleep(delay)
            started = time.monotonic()
            frame = tracker.feed(gray, depth, timestamp)
            pose = tuple(frame.pose[1:]) if frame.pose[0] == 1.0 else None
            sample = Sample(
                timestamp, occluded, frame.state.decode(), (time.monotonic() - started) * 1000, pose,
                frame.matches, frame.inliers, bool(frame.submitted_prior), frame.inference_ms,
                frame.recovered_ms if frame.recovered_ms >= 0 else None,
            )
            samples.append(sample)
            writer.writerow([
                timestamp, seconds, occluded, sample.state, sample.frame_ms,
                sample.matches if sample.matches >= 0 else None,
                sample.inliers if sample.matches >= 0 else None,
                sample.inference_ms if sample.matches >= 0 else None,
                sample.prior, sample.recovered_ms, pose is not None, *(pose or [None] * 16),
            ])
    return samples


def trajectory_error(
    samples: list[Sample], common: set[float], truth: NDArray[np.float64],
) -> float | None:
    """Compute rigidly aligned translation RMSE in metres at shared timestamps.

    At least three tracked samples must fall within the ground-truth interval.
    """
    selected = [
        (s.timestamp, s.pose)
        for s in samples
        if s.pose is not None and s.timestamp in common and truth[0, 0] <= s.timestamp <= truth[-1, 0]
    ]
    if len(selected) < 3:
        return None
    times = [timestamp for timestamp, _ in selected]
    estimate = np.array([[pose[i] for i in (3, 7, 11)] for _, pose in selected])
    target = np.column_stack([np.interp(times, truth[:, 0], truth[:, i]) for i in (1, 2, 3)])
    estimate -= estimate.mean(axis=0)
    target -= target.mean(axis=0)
    u, _, vt = np.linalg.svd(estimate.T @ target)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return float(np.sqrt(np.mean(np.sum((estimate @ rotation - target) ** 2, axis=1))))


def summarize(
    samples: list[Sample], common: set[float], truth: NDArray[np.float64] | None,
) -> Summary:
    """Summarize tracking and recovery, excluding startup from timing when possible."""
    attempts = [s for s in samples if s.matches >= 0]
    elapsed = [s.frame_ms for s in (samples[1:] or samples)]
    return {
        "frames": len(samples),
        "tracked_frames": sum(s.state == "tracking" and s.pose is not None for s in samples),
        "lost_frames": sum(s.state == "lost" for s in samples),
        "occluded_frames": sum(s.occluded for s in samples),
        "median_frame_ms": float(np.median(elapsed)),
        "p95_frame_ms": float(np.quantile(elapsed, 0.95)),
        "ate_rmse_m": trajectory_error(samples, common, truth) if truth is not None else None,
        "neural_attempts": len(attempts),
        "submitted_priors": sum(s.prior for s in attempts),
        "recoveries": [
            {"timestamp": s.timestamp, "lost_ms": s.recovered_ms, "via": "neural" if s.prior else "orb"}
            for s in samples if s.recovered_ms is not None
        ],
    }


def occlusion(value: str) -> Occlusion:
    """Parse a finite START:END interval in seconds relative to the replay origin."""
    try:
        begin, end = map(float, value.split(":"))
        if math.isfinite(begin) and math.isfinite(end) and 0 <= begin < end:
            return begin, end
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use START:END in seconds, with 0 <= START < END")


def main() -> None:
    """Run the selected tracker modes and compare poses at common tracked timestamps."""
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("dataset", type=Path, nargs="?", help="TUM RGB-D directory or .pscan package")
    data.add_argument("--demo", action="store_true", help="Download and replay TUM fr1/xyz")
    parser.add_argument("--output", type=Path, required=True, help="New directory for CSVs and summary.json")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--vocab", type=Path, help="Use an existing ORB FBoW vocabulary")
    parser.add_argument("--config", type=Path, help="Stella YAML camera or tuning overrides")
    parser.add_argument("--mode", choices=("both", "orb", "neural"), default="both")
    parser.add_argument("--occlusion", type=occlusion, action="append", metavar="START:END",
                        help="Also test with this blackout window in seconds (repeatable)")
    parser.add_argument("--min-frame-interval", type=float, default=0.083,
                        help="Minimum spacing between selected TUM frames in seconds")
    parser.add_argument("--keyframe-fps", type=float, default=10.0, help="Replay rate for .pscan keyframes")
    parser.add_argument("--unpaced", action="store_true",
                        help="Replay at full speed. Recovery cooldown still uses wall time")
    args = parser.parse_args()
    if not math.isfinite(args.min_frame_interval) or args.min_frame_interval < 0:
        parser.error("--min-frame-interval must be finite and nonnegative")
    if not math.isfinite(args.keyframe_fps) or args.keyframe_fps <= 0:
        parser.error("--keyframe-fps must be finite and positive")

    cache = args.cache_dir.expanduser().resolve()
    library = native_library(cache)
    if not library.is_file():
        parser.error(f"Missing desktop library {library}. Run python -m tools.slam_replay.build first.")
    for key, value in {"OMP_NUM_THREADS": "4", "OMP_WAIT_POLICY": "PASSIVE",
                       "OMP_DYNAMIC": "FALSE", "KMP_BLOCKTIME": "0"}.items():
        os.environ.setdefault(key, value)
    try:
        dataset = demo_sequence(cache) if args.demo else args.dataset.expanduser().resolve()
        vocab = args.vocab.expanduser().resolve() if args.vocab else download(_VOCAB, cache / "orb_vocab.fbow")
        if not vocab.is_file():
            raise FileNotFoundError(vocab)
        custom = yaml.safe_load(args.config.expanduser().read_text()) if args.config else {}
        if not isinstance(custom, dict):
            raise ValueError("The Stella YAML configuration must be a mapping")
        blackouts = args.occlusion or (_DEMO_OCCLUSIONS if args.demo else [])
        profiles: list[tuple[str, list[Occlusion]]] = [("clean", [])] + ([("occlusion", blackouts)] if blackouts else [])
        modes = ("orb", "neural") if args.mode == "both" else (args.mode,)
        output = args.output.expanduser().resolve()
        with open_sequence(dataset, args.min_frame_interval, args.keyframe_fps) as sequence:
            for begin, end in blackouts:
                if not any(begin <= t - sequence.origin <= end for t in sequence.timestamps):
                    raise ValueError(f"Occlusion {begin}:{end} does not cover any selected frame")
            output.mkdir(parents=True, exist_ok=False)
            summaries: dict[str, Summary] = {}
            report = {"dataset": str(dataset), "realtime": not args.unpaced, "occlusions_s": blackouts, "runs": summaries}
            for profile, windows in profiles:
                runs = {}
                for mode in modes:
                    name = f"{mode}-{profile}"
                    print(f"Running {name} on {len(sequence.timestamps)} RGB-D frames", flush=True)
                    config = output / (name + ".yaml")
                    config.write_text(yaml.safe_dump(replay_config(sequence, custom, mode == "neural")))
                    matcher = NeuralMatcher(_MODELS) if mode == "neural" else None
                    runs[mode] = run_sequence(
                        sequence, config, library, vocab, matcher, windows, output / (name + ".csv"),
                        realtime=not args.unpaced,
                    )
                common = set.intersection(*(
                    {s.timestamp for s in samples if s.state == "tracking" and s.pose is not None}
                    for samples in runs.values()
                ))
                for mode, samples in runs.items():
                    name = f"{mode}-{profile}"
                    metrics = summarize(samples, common, sequence.ground_truth)
                    summaries[name] = metrics
                    print(f"{name}: tracked {metrics['tracked_frames']}/{metrics['frames']}, "
                          f"lost {metrics['lost_frames']}, {len(metrics['recoveries'])} recoveries", flush=True)
            (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    except (OSError, ValueError, RuntimeError, BadZipFile, tarfile.TarError, yaml.YAMLError) as error:
        parser.exit(1, f"Replay failed: {error}\n")
    print(output / "summary.json")


if __name__ == "__main__":
    main()
