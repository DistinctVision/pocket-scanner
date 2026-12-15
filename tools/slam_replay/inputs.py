"""Read aligned TUM RGB-D sequences and Pocket Scanner .pscan keyframes."""

from bisect import bisect_left
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast
from zipfile import ZipFile

import cv2
import numpy as np
from numpy.typing import NDArray

from tools.splat_training.capture import Capture

FrameImages = tuple[NDArray[np.uint8], NDArray[np.uint16]]


class Camera(TypedDict):
    """Perspective camera calibration in pixels with radial and tangential distortion."""

    name: str
    fps: float
    cols: int
    rows: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    p1: float
    p2: float
    k3: float


FR1_CAMERA: Camera = {
    "name": "TUM fr1", "fps": 30.0, "cols": 640, "rows": 480,
    "fx": 517.3, "fy": 516.5, "cx": 318.6, "cy": 255.3,
    "k1": 0.2624, "k2": -0.9531, "p1": -0.0054, "p2": 0.0026, "k3": 1.1633,
}


@dataclass(frozen=True)
class Sequence:
    """Replay timestamps in seconds and a lazy grayscale/Z16 frame loader.

    Divide raw depth by depth_factor to get metres. Optional ground truth
    contains rows of time in seconds and XYZ position in metres.
    """

    timestamps: list[float]
    origin: float
    load: Callable[[int], FrameImages]
    camera: Camera
    depth_factor: float
    ground_truth: NDArray[np.float64] | None = None


def read_timestamped_files(path: Path) -> list[tuple[float, str]]:
    """Read a TUM index and reject missing, nonfinite or unordered timestamps."""
    entries = []
    for line in path.read_text().splitlines():
        line = line.partition("#")[0].strip()
        if line:
            time, name = line.split(maxsplit=1)
            entries.append((float(time), name))
    if not entries:
        raise ValueError(f"No frames in {path}")
    times = np.asarray([t for t, _ in entries])
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError(f"Timestamps in {path} must be finite and increasing")
    return entries


def tum_sequence(root: Path, min_interval: float) -> Sequence:
    """Pair RGB frames with distinct depth frames within 20 ms, spacing RGB by min_interval seconds."""
    rgb = read_timestamped_files(root / "rgb.txt")
    depth = read_timestamped_files(root / "depth.txt")
    depth_times = [time for time, _ in depth]
    paired = []
    last_time, last_depth = float("-inf"), -1
    for time, color in rgb:
        if time - last_time < min_interval:
            continue
        index = bisect_left(depth_times, time)
        nearest = min(range(max(0, index - 1), min(len(depth), index + 1)),
                      key=lambda candidate: abs(time - depth_times[candidate]))
        if nearest <= last_depth or abs(time - depth_times[nearest]) > 0.02:
            continue
        paired.append((time, root / color, root / depth[nearest][1]))
        last_time, last_depth = time, nearest
    if not paired:
        raise ValueError("No RGB/depth pairs within 20 ms")

    def load(index: int) -> FrameImages:
        """Decode the selected grayscale and 16-bit depth images and check alignment."""
        _, color_path, depth_path = paired[index]
        color = cv2.imread(str(color_path), cv2.IMREAD_GRAYSCALE)
        raw_depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if color is None or raw_depth is None or raw_depth.dtype != np.uint16 or raw_depth.shape != color.shape:
            raise ValueError(f"Expected aligned 8-bit RGB and 16-bit depth at {color_path}")
        return cast(FrameImages, (color, raw_depth))

    ground = root / "groundtruth.txt"
    truth = np.loadtxt(ground, usecols=(0, 1, 2, 3), ndmin=2) if ground.is_file() else None
    if truth is not None and (len(truth) < 2 or not np.isfinite(truth).all() or np.any(np.diff(truth[:, 0]) <= 0)):
        raise ValueError(f"Expected finite ground truth with increasing timestamps in {ground}")
    return Sequence([pair[0] for pair in paired], rgb[0][0], load, FR1_CAMERA.copy(), 5000.0, truth)


@contextmanager
def open_sequence(
    path: Path, min_interval: float, keyframe_fps: float,
) -> Iterator[Sequence]:
    """Open a TUM directory or keep a .pscan archive alive for lazy frame reads.

    TUM uses recorded timestamps. Pocket Scanner keyframes are replayed at
    keyframe_fps in increasing frame ID order.
    """
    if path.is_dir():
        yield tum_sequence(path, min_interval)
        return
    if path.suffix.lower() != ".pscan":
        raise ValueError("Use a TUM RGB-D directory or a .pscan package")
    with ZipFile(path) as archive:
        capture = Capture(archive)
        fx, fy, cx, cy = capture.views[0].intrinsics
        if any(view.intrinsics != (fx, fy, cx, cy) for view in capture.views):
            raise ValueError("Expected fixed intrinsics throughout the .pscan package")

        def load(index: int) -> FrameImages:
            """Read one keyframe while its containing archive is open."""
            view = capture.views[index]
            return np.asarray(capture.color(view).convert("L")), capture.raw_depth(view)

        camera = Camera(name="Pocket Scanner", fps=keyframe_fps, cols=capture.width, rows=capture.height,
                      fx=fx, fy=fy, cx=cx, cy=cy, k1=0.0, k2=0.0, p1=0.0, p2=0.0, k3=0.0)
        yield Sequence([i / keyframe_fps for i in range(len(capture.views))], 0.0,
                       load, camera, float(capture.depth_scale))
