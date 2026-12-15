"""Global RGB-D alignment. Poses map camera coordinates into world coordinates."""

from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .arrays import Indices, Matches, Poses


def transform(
    poses: NDArray[np.floating[Any]],
    indices: Indices,
    points: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply one indexed rigid transform to each row of an N×3 point array."""
    return (
        np.einsum("nij,nj->ni", poses[indices, :3, :3], points) + poses[indices, :3, 3]
    )


def residuals(poses: Poses, pairs: Matches) -> NDArray[np.float64]:
    """Return world-space XYZ differences in metres for each matched point pair."""
    i, j = pairs[:, :2].T.astype(int)
    return transform(poses, i, pairs[:, 2:5]) - transform(poses, j, pairs[:, 5:])


def action(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Jacobian of a point with respect to a left SE(3) increment."""
    a, b, c = x.T
    out = np.zeros((len(x), 3, 6))
    out[:, 0, 0] = out[:, 1, 1] = out[:, 2, 2] = 1
    out[:, 0, 4], out[:, 0, 5] = c, -b
    out[:, 1, 3], out[:, 1, 5] = -c, a
    out[:, 2, 3], out[:, 2, 4] = b, -a
    return out


class Equations:
    """Sparse normal equations with six unknowns per camera for one solver step."""

    def __init__(self, n: int) -> None:
        """Allocate an empty system for n poses."""
        self.n = n
        self.h = sparse.csr_matrix((6 * n, 6 * n))
        self.g = np.zeros((n, 6))

    def add(
        self,
        i: Indices,
        j: Indices,
        jac: NDArray[np.float64],
        weight: NDArray[np.float64],
        error: NDArray[np.float64],
    ) -> None:
        """Accumulate blocks for residuals with opposite Jacobians on the two cameras."""
        indices = i * self.n + j
        unique, groups = np.unique(indices, return_inverse=True)
        a, b = unique // self.n, unique % self.n
        weighted = jac.swapaxes(1, 2) @ weight
        grad = (weighted @ error[:, :, None])[:, :, 0]
        block = weighted @ jac
        summed = np.stack(
            [np.bincount(groups, weights=col) for col in block.reshape(-1, 36).T], 1
        )
        summed = summed.reshape(-1, 6, 6)
        for k in range(6):
            self.g[:, k] += np.bincount(i, grad[:, k], minlength=self.n) - np.bincount(
                j, grad[:, k], minlength=self.n
            )
        rows = (np.r_[a, b, a, b][:, None] * 6 + np.arange(6)).repeat(6, 1)
        cols = np.tile(np.r_[a, b, b, a][:, None] * 6 + np.arange(6), (1, 6))
        values = np.concatenate((summed, summed, -summed, -summed))
        self.h += sparse.coo_matrix(
            (values.ravel(), (rows.ravel(), cols.ravel())), shape=self.h.shape
        ).tocsr()

    def update(self, poses: Poses) -> None:
        """Solve the damped system and update all but the first pose in place."""
        # Tikhonov damping also handles unconstrained directions.
        h = self.h[6:, 6:]
        dx = spsolve(
            h + sparse.diags(0.00001 * h.diagonal() + 1.0), -self.g[1:].ravel()
        ).reshape(-1, 6)
        delta = Rotation.from_rotvec(dx[:, 3:]).as_matrix()
        poses[1:, :3, :] = delta @ poses[1:, :3, :]
        poses[1:, :3, 3] += dx[:, :3]


def covariance(
    poses: Poses,
    idx: Indices,
    xyz: NDArray[np.float64],
    focal: float,
) -> NDArray[np.float64]:
    """Propagate pixel and axial depth noise through inverse projection."""
    z = xyz[:, 2]
    jac = poses[idx, :3, :3].copy()
    jac[:, :, :2] *= (2.0 * z / focal)[:, None, None]
    jac[:, :, 2] = (transform(poses, idx, xyz) - poses[idx, :3, 3]) * (
        0.005 / z + 0.005 * z
    )[:, None]
    return jac @ jac.swapaxes(1, 2)


class DenseConstraints(Protocol):
    """Optional source of additional residuals for the global solver."""

    def add(self, eq: Equations, poses: Poses, step: int) -> None:
        """Accumulate residuals in place for a zero-based dense iteration."""
        ...


def solve(
    poses: Poses,
    pairs: Matches,
    focal: float,
    iterations: int = 12,
    dense: DenseConstraints | None = None,
) -> Poses:
    """Refine a copy of the poses with the first camera fixed.

    The focal length is in pixels. After eight sparse iterations, optional
    dense constraints contribute depth and brightness residuals.
    """
    result = poses.copy()
    i, j = pairs[:, :2].T.astype(int)
    x, y = pairs[:, 2:5], pairs[:, 5:]
    # A weak prior on consecutive relative transforms carries unobserved frames
    # along with their neighbors without pinning a whole pass to its old location.
    a = np.repeat(np.arange(len(poses) - 1), 4)
    bases = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    centers = np.repeat(poses[:-1, :3, 3], 4, axis=0) + np.tile(
        bases, (len(poses) - 1, 1)
    )
    inv = np.linalg.inv(poses)
    first, second = transform(inv, a, centers), transform(inv, a + 1, centers)
    for step in range(iterations):
        eq = Equations(len(poses))
        p, q = transform(result, i, x), transform(result, j, y)
        diff = p - q
        if step < 5:
            scale = (0.3, 0.2, 0.12, 0.08, 0.05)[step]
            w = 1 / (0.025**2 * (1 + (diff**2).sum(1) / scale**2))
            weight = w[:, None, None] * np.eye(3)
        else:
            # One latent 3D landmark per pair. Its two linearized RGB-D observations
            # reduce to a difference weighted by the inverse of their summed covariance.
            weight = np.linalg.inv(
                covariance(result, i, x, focal) + covariance(result, j, y, focal)
            )
            d2 = np.einsum("ni,nij,nj->n", diff, weight, diff)
            weight /= 1 + d2[:, None, None] / 12.0
        eq.add(i, j, action((p + q) / 2), weight, diff)
        l, r = transform(result, a, first), transform(result, a + 1, second)
        eq.add(a, a + 1, action((l + r) / 2), np.eye(3) / 0.025**2, l - r)
        if dense is not None and step >= 8:
            dense.add(eq, result, step - 8)
        eq.update(result)
    return result
