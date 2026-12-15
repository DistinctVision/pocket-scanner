"""Re-integrate the RGB-D views and write an independent Pocket Scanner package."""

import json
from collections.abc import Sequence
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from skimage.measure import marching_cubes

from tools.splat_training.capture import Capture

from .arrays import DepthMap, Poses
from .matching import unproject


def ply(
    vertices: NDArray[np.float64],
    colors: NDArray[np.float64],
    faces: NDArray[np.int32],
    voxel: float,
) -> bytes:
    """Encode XYZ vertices in metres, RGB in [0, 255] and triangles as binary PLY."""
    header = f"""ply
format binary_little_endian 1.0
comment voxel {voxel:.6f}
element vertex {len(vertices)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
element face {len(faces)}
property list uchar int vertex_indices
end_header
"""
    v = np.empty(len(vertices), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    v["xyz"] = vertices
    v["rgb"] = np.clip(np.rint(colors), 0, 255)
    f = np.empty(len(faces), dtype=[("size", "u1"), ("indices", "<i4", 3)])
    f["size"] = 3
    f["indices"] = faces
    return header.encode() + v.tobytes() + f.tobytes()


def integrate(
    capture: Capture,
    poses: Poses,
    depths: Sequence[DepthMap],
    voxel: float,
) -> bytes:
    """Project nearby voxel centers, accumulating signed distances and surface colors."""
    y, x = np.mgrid[0 : capture.height : 6, 0 : capture.width : 6]
    sample_batches = []
    for v, z, p in zip(capture.views, depths, poses):
        d = z[y, x]
        good = (d > 0.2) & (d < 6)
        xyz = unproject(np.column_stack((x[good], y[good])), d[good], v.intrinsics)
        sample_batches.append(
            np.rint((xyz @ p[:3, :3].T + p[:3, 3]) / voxel).astype(np.int32)
        )
    samples = np.vstack(sample_batches)
    del sample_batches
    if not len(samples):
        raise ValueError("No valid depth samples")
    origin = samples.min(0) - 2
    shape = samples.max(0) - origin + 3
    if np.prod(shape, dtype=float) > 25_000_000:
        raise ValueError("Volume too large, increase voxel size")
    occupied = np.zeros(shape, bool)
    occupied[tuple((samples - origin).T)] = True
    grid = np.array(np.nonzero(ndimage.maximum_filter(occupied, 3))).T
    world = ((grid + origin) * voxel).astype(np.float32)
    sdf = np.zeros(len(grid), np.float32)
    weight = np.zeros_like(sdf)
    rgb = np.zeros((len(grid), 3), np.float32)
    for v, depth, pose in zip(capture.views, depths, poses.astype(np.float32)):
        fx, fy, cx, cy = v.intrinsics
        a, b, d = ((world - pose[:3, 3]) @ pose[:3, :3]).T
        u = np.rint(fx * a / np.maximum(d, 0.1) + cx).astype(int)
        row = np.rint(fy * b / np.maximum(d, 0.1) + cy).astype(int)
        idx = np.flatnonzero(
            (d > 0.2)
            & (d < 6)
            & (u >= 0)
            & (u < v.width)
            & (row >= 0)
            & (row < v.height)
        )
        z = depth[row[idx], u[idx]]
        delta = z - d[idx]
        keep = (z > 0.2) & (z < 6) & (np.abs(delta) < 2 * voxel)
        idx = idx[keep]
        value = delta[keep] / (2 * voxel)
        w = (1 - 0.7 * np.abs(value)) / np.maximum(1, z[keep])
        sdf[idx] += w * value
        weight[idx] += w
        rgb[idx] += np.asarray(capture.color(v))[row[idx], u[idx]] * w[:, None]
    field = np.zeros(shape, np.float32)
    field[tuple(grid.T)] = sdf / np.maximum(weight, 0.00001)
    known = np.zeros(shape, bool)
    known[tuple(grid.T)] = weight > 0
    cells = ndimage.minimum_filter(known, 2, mode="constant")
    vertices, faces, _, _ = marching_cubes(
        field, level=0, mask=cells, allow_degenerate=False
    )
    color = np.zeros((len(vertices), 3))
    for k in range(3):
        field[tuple(grid.T)] = rgb[:, k] / np.maximum(weight, 0.00001)
        color[:, k] = ndimage.map_coordinates(field, vertices.T, order=1)
    return ply((vertices + origin) * voxel, color, faces, voxel)


def save(capture: Capture, poses: Poses, mesh: bytes, output: Path) -> None:
    """Create a new .pscan with refined poses, replacement PLY and original frame bytes."""
    manifest = json.loads(capture.archive.read("manifest.json"))
    by_id = {v.id: p for v, p in zip(capture.views, poses)}
    for frame in manifest["frames"]:
        frame["pose"] = by_id[frame["id"]].ravel().tolist()
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, allow_nan=False))
        for v in capture.views:
            for path in (v.color, v.depth):
                archive.writestr(path, capture.archive.read(path))
        archive.writestr("mesh.ply", mesh)
