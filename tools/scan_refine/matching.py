"""Find co-visible frames and verify RGB-D feature matches in metric space."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tools.slam_replay.native import NeuralMatcher


@dataclass
class Features:
    xyz: np.ndarray
    descriptors: np.ndarray


def unproject(uv, z, intrinsics):
    fx, fy, cx, cy = intrinsics
    return np.column_stack(((uv - (cx, cy)) / (fx, fy), np.ones(len(z)))) * z[:, None]


def lift(uv, descriptors, depth, intrinsics):
    h, w = depth.shape
    x, y = np.rint(uv).astype(int).T
    dx, dy = np.mgrid[-2:3, -2:3].reshape(2, -1)
    patches = depth[
        np.clip(y[:, None] + dy, 0, h - 1), np.clip(x[:, None] + dx, 0, w - 1)
    ]
    low, z, high = np.percentile(patches, [20, 50, 80], axis=1)
    good = (z > 0.2) & (z < 6) & (high - low < 0.025 + 0.012 * z * z)
    return Features(unproject(uv[good], z[good], intrinsics), descriptors[good])


def extract(capture, depths):
    models = Path(__file__).resolve().parents[2] / "android/app/src/main/assets/slam"
    net = NeuralMatcher(models)
    sift = cv2.SIFT_create(nfeatures=650, contrastThreshold=0.015)
    for view, depth in zip(capture.views, depths):
        gray = np.asarray(capture.color(view).convert("L"))
        xy, features = net.features(
            cv2.resize(gray, (384, 288), interpolation=cv2.INTER_AREA)
        )
        uv = (xy[0] + 0.5) * np.array(
            [view.width / 384, view.height / 288], np.float32
        ) - 0.5
        points, desc = sift.detectAndCompute(gray, None)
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


def candidates(poses):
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
        selected = []
        for j in score[i].argsort():
            if score[i, j] > 1.05 or len(selected) >= 12:
                break
            if (
                abs(i - j) <= 5
                or cosine[i, j] < -0.3
                or any(abs(j - k) < 5 for k in selected)
            ):
                continue
            selected.append(j)
            pairs.add((min(i, int(j)), max(i, int(j))))
    return sorted(pairs)


def mutual(left, right, ratio):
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


def rigid(x, y):
    # Proper rotations only. Depth fixes scale.
    a, b = x.mean(-2, keepdims=True), y.mean(-2, keepdims=True)
    u, _, vt = np.linalg.svd((x - a).swapaxes(-1, -2) @ (y - b))
    u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
    r = u @ vt
    return r, b - a @ r


def verify(x, y, minimum, seed):
    """Three-point RANSAC followed by a consensus refit. Reject narrow baselines within a frame."""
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

    def error(r, t):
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


def match_pair(i, j, features, poses):
    rows = []
    for left, right, ratio in zip(features[i], features[j], (0.9, 0.83)):
        a, b = mutual(left.descriptors, right.descriptors, ratio)
        rows.append(np.column_stack((left.xyz[a], right.xyz[b])))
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
