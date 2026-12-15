"""Deterministic geometry tests without a GPU, network or private recordings."""

import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from tools.splat_training.capture import Capture

from .__main__ import measure, split, validate
from .dense import Dense
from .fusion import integrate, save
from .matching import candidates, mutual, verify
from .solver import action, residuals, solve


class GeometryTest(unittest.TestCase):
    """Synthetic correspondence and pose checks with known camera motion."""

    def test_jacobian(self) -> None:
        """Compare the analytical SE(3) action to a small finite displacement."""
        point = np.array([[0.2, -0.1, 2.0]])
        delta = np.array([0.01, -0.02, 0.04, 0.03, 0.08, -0.06])
        eps = 1e-6
        moved = Rotation.from_rotvec(eps * delta[3:]).apply(point) + eps * delta[:3]
        np.testing.assert_allclose(
            (moved - point) / eps, action(point) @ delta, atol=1e-7
        )

    def test_mutual_matches_reject_duplicates(self) -> None:
        """Reject ambiguous duplicate descriptors while retaining unique pairs."""
        x = np.eye(3)
        a, b = mutual(x, x[[1, 2, 2, 0]], 0.9)
        np.testing.assert_array_equal(a, [0, 1])
        np.testing.assert_array_equal(b, [3, 0])

    def test_ransac(self) -> None:
        """Check the exact inlier mask and reject scale changes and collinear samples."""
        rng = np.random.default_rng(42)
        points = rng.uniform(-0.6, 0.6, (60, 3)) + [0, 0, 2]
        other = Rotation.from_rotvec([0.1, 0.2, -0.2]).apply(points) + [0.1, 0, 0.2]
        other[40:] += 1
        verified = verify(points, other, 12, 42)
        np.testing.assert_array_equal(verified, np.arange(60) < 40)
        self.assertIsNone(verify(points, points * 2, 12, 42))
        line = np.zeros_like(points)
        line[:, 0] = np.arange(len(points))
        self.assertIsNone(verify(line, line, 12, 42))

    def test_loops_and_holdout(self) -> None:
        """Keep long-range neighbors and ensure held-out edges never enter the fit set."""
        poses = np.tile(np.eye(4), (36, 1, 1))
        poses[1:-1, :3, :3] = Rotation.from_rotvec([0, np.pi, 0]).as_matrix()
        edges = candidates(poses)
        self.assertIn((0, 35), edges)
        pairs = np.repeat(np.asarray(edges), 3, axis=0)
        train, test = split(pairs)
        self.assertGreater(len(test), 0)
        self.assertFalse(set(map(tuple, train)) & set(map(tuple, test)))

    def test_drift_recovery_with_outliers(self) -> None:
        """Recover coincident cameras despite bad matches while keeping the first pose fixed."""
        poses = np.tile(np.eye(4), (4, 1, 1))
        poses[:, 0, 3] = [0, 0.08, 0.15, 0.25]
        poses[-1, :3, :3] = Rotation.from_rotvec([0, 0.04, 0.025]).as_matrix()
        rng = np.random.default_rng(4)
        xyz = rng.uniform(-0.4, 0.4, (40, 3)) + [0, 0, 1.8]
        pairs = np.vstack(
            [
                np.column_stack((np.tile([i, j], (40, 1)), xyz, xyz))
                for i, j in [(0, 1), (1, 2), (2, 3), (0, 3)]
            ]
        )
        pairs[-5:, 5] += 0.4
        gray = np.zeros((4, 240, 320), np.uint8)
        depth = np.full((4, 240, 320), 1.8, dtype=np.float32)
        intrinsics = (600, 600, 320, 240)
        result = solve(poses, pairs, 600, 12, Dense(gray, depth, intrinsics, pairs))
        np.testing.assert_array_equal(result[0], poses[0])
        self.assertLess(
            np.median(np.linalg.norm(residuals(result, pairs), axis=1)), 0.005
        )
        metrics = measure(result, pairs, intrinsics)
        assert metrics is not None
        self.assertLess(metrics["median_px"], 0.2)
        np.testing.assert_allclose(np.linalg.det(result[:, :3, :3]), 1.0, atol=1e-8)


class PackageTest(unittest.TestCase):
    """Round-trip a synthetic scan through mesh integration and packaging."""

    def test_reintegrate_and_reopen(self) -> None:
        """Verify surface depth, color, updated poses and byte-exact input frames."""
        package = BytesIO()
        color = BytesIO()
        Image.new("RGB", (64, 64), (10, 60, 220)).save(color, "PNG")
        depth = np.full((64, 64), 1010, dtype="<u2").tobytes()
        frames = []
        with ZipFile(package, "w") as archive:
            for i in range(3):
                color_path, depth_path = f"frames/{i}.png", f"frames/{i}.z16"
                frame = {
                    "width": 64,
                    "height": 64,
                    "id": i,
                    "pose": np.eye(4).ravel().tolist(),
                    "fx": 50,
                    "fy": 50,
                    "cx": 32,
                    "cy": 32,
                    "color": color_path,
                    "depth": depth_path,
                }
                frames.append(frame)
                archive.writestr(color_path, color.getvalue())
                archive.writestr(depth_path, depth)
            archive.writestr(
                "manifest.json",
                json.dumps(
                    {
                        "frames": frames,
                        "version": 1,
                        "format": "pocket-scan",
                        "depthScale": 1000,
                    }
                ),
            )
        with TemporaryDirectory() as root, ZipFile(package) as archive:
            c = Capture(archive)
            poses = validate(c)
            poses[1, 0, 3] = 0.04
            mesh = integrate(c, poses, [c.depth(v) for v in c.views], 0.08)
            dest = Path(root) / "result.pscan"
            save(c, poses, mesh, dest)
            with self.assertRaises(FileExistsError):
                save(c, poses, mesh, dest)
            with ZipFile(dest) as out:
                after = Capture(out)
                seed, voxel = after.seed(10000)
                self.assertAlmostEqual(voxel, 0.08)
                self.assertAlmostEqual(after.views[1].pose[0, 3], 0.04)
                np.testing.assert_allclose(seed[:, 2], 1.01, atol=0.002)
                np.testing.assert_allclose(
                    seed[:, 6:] * 255,
                    np.tile([10, 60, 220], (len(seed), 1)),
                    atol=0.001,
                )
                for v in after.views:
                    self.assertEqual(out.read(v.color), color.getvalue())
                    self.assertEqual(out.read(v.depth), depth)
