"""Projective RGB-D refinement on verified frame pairs."""

import cv2
import numpy as np
from numpy.typing import NDArray

from tools.splat_training.capture import Intrinsics

from .arrays import Indices, Matches, Poses
from .matching import unproject
from .solver import Equations, action, transform


def sample(
    maps: NDArray[np.uint8 | np.float32],
    i: Indices,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Bilinearly sample one map per point. All four neighboring pixels must exist."""
    a = x.astype(int)
    b = y.astype(int)
    dx, dy = x - a, y - b
    return (1 - dy) * ((1 - dx) * maps[i, b, a] + dx * maps[i, b, a + 1]) + dy * (
        (1 - dx) * maps[i, b + 1, a] + dx * maps[i, b + 1, a + 1]
    )


class Dense:
    """Projective depth and brightness constraints on verified frame pairs."""

    def __init__(
        self,
        gray: NDArray[np.uint8],
        depth: NDArray[np.float32],
        intrinsics: Intrinsics,
        pairs: Matches,
    ) -> None:
        """Cache half-resolution image stacks and scale the full-resolution intrinsics."""
        self.depth = depth
        self.gray = gray
        self.k = np.array(intrinsics) / 2
        self.edges = np.unique(pairs[:, :2].astype(int), axis=0)
        self.gx, self.gy = [
            np.stack([cv2.Sobel(img, cv2.CV_32F, a, b, scale=0.125) for img in gray])
            for a, b in [(1, 0), (0, 1)]
        ]

    def add(self, eq: Equations, poses: Poses, step: int) -> None:
        """Accumulate sampled constraints, reversing projection direction on odd steps."""
        i, j = self.edges.T
        if step % 2:
            i, j = j, i
        h, w = self.depth.shape[1:]
        fx, fy, cx, cy = self.k
        # Resample pixels between iterations, alternating the projection direction.
        rng = np.random.default_rng(step)
        x, y = rng.integers([4, 4], [w - 4, h - 4], size=(len(i) * 240, 2)).T
        i, j = np.repeat(i, 240), np.repeat(j, 240)
        z = self.depth[i, y, x]
        p = transform(poses, i, unproject(np.column_stack((x, y)), z, self.k))
        q = transform(np.linalg.inv(poses), j, p)
        a, b, d = q.T
        u = fx * a / np.maximum(d, 0.1) + cx
        v = fy * b / np.maximum(d, 0.1) + cy
        keep = (
            (z > 0.2)
            & (z < 6)
            & (d > 0.2)
            & (u > 4)
            & (v > 4)
            & (u < w - 5)
            & (v < h - 5)
        )
        i, j, x, y, p, q, u, v = (r[keep] for r in (i, j, x, y, p, q, u, v))
        col, row = np.rint(u).astype(int), np.rint(v).astype(int)
        zz = self.depth[j, row, col]
        dz = q[:, 2] - zz
        keep = (zz > 0.2) & (zz < 6) & (np.abs(dz) < (0.12 if step < 3 else 0.075))
        i, j, x, y, p, q, u, v, col, row, zz, dz = (
            r[keep] for r in (i, j, x, y, p, q, u, v, col, row, zz, dz)
        )
        if not len(i):
            return
        offsets = np.array([[3, 0], [-3, 0], [0, 3], [0, -3]])
        uv = np.column_stack((col, row))[:, None, :] + offsets
        ds = self.depth[j[:, None], uv[:, :, 1], uv[:, :, 0]]
        neighbors = unproject(uv.reshape(-1, 2), ds.ravel(), self.k).reshape(-1, 4, 3)
        normal = np.cross(
            neighbors[:, 0] - neighbors[:, 1], neighbors[:, 2] - neighbors[:, 3]
        )
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        r = poses[j, :3, :3]
        jac = r.swapaxes(1, 2) @ action(p)
        diff = (normal * (q * dz[:, None] / q[:, 2:])).sum(1)
        valid = np.ptp(ds, axis=1) < 0.06 * zz
        sigma = 0.009 + 0.003 * zz**2
        weight = 2.0 * valid / (sigma**2 + diff**2)
        eq.add(i, j, normal[:, None, :] @ jac, weight[:, None, None], diff[:, None])
        brightness = sample(self.gray, j, u, v) - self.gray[i, y, x]
        gx = fx * sample(self.gx, j, u, v)
        gy = fy * sample(self.gy, j, u, v)
        gradient = (
            np.column_stack((gx, gy, -(gx * q[:, 0] + gy * q[:, 1]) / q[:, 2]))
            / q[:, 2:]
        )
        color_weight = 4.0 / (10**2 + brightness**2)
        eq.add(
            i,
            j,
            gradient[:, None, :] @ jac,
            color_weight[:, None, None],
            brightness[:, None],
        )
