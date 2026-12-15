"""CPU checks for geometry, prompting and attention tiling without model downloads."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper
from PIL import Image

from tools.splat_training.capture import View

from .frames import comparison, fit, meters, restore, select_mask, write_input, z16
from .prepare import split_attention


class FrameTests(unittest.TestCase):
    def setUp(self) -> None:
        self.view = View(12, 8, 4, np.eye(4, dtype=np.float32), (500, 700, 4, 2), "rgb", "z")

    def test_padding_and_metric_scale(self) -> None:
        self.assertEqual(fit(8, 4, 4), (0, 1, 4, 2))
        self.assertEqual(fit(4, 8, 6), (1, 0, 3, 6))
        depth = np.full((4, 4), 99, np.float32)
        depth[1:3] = 2
        sky = np.zeros_like(depth)
        sky[:, 0] = 1
        z = meters(depth, sky, self.view)
        self.assertEqual(z.shape, (4, 8))
        np.testing.assert_array_equal(z[:, :2], 0)
        np.testing.assert_array_equal(z[:, 2:], 2)
        np.testing.assert_array_equal(restore(depth, self.view), 2)

    def test_invalid_depth_is_zero(self) -> None:
        values = np.array([0, -1, 1.234, 66, np.nan, np.inf], np.float32)
        self.assertEqual(z16(values, 1000).tobytes(), bytes.fromhex("0000 0000 d204 0000 0000 0000"))

    def test_comparison_does_not_fit_depth(self) -> None:
        ref = np.array([0, 2, 3, 7], np.float32)
        pred = np.array([1, 1, 0, 2], np.float32)
        stats = comparison(pred, ref)
        self.assertEqual(stats["reference_pixels"], 2)
        self.assertEqual(stats["overlap_pixels"], 1)
        self.assertEqual(stats["median_abs_cm"], 100)
        self.assertEqual(stats["median_ratio"], 0.5)
        self.assertNotIn("abs_rel", comparison(pred * 0, ref))

    def test_prompt_coordinates_and_rgb(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input"
            im = Image.new("RGB", (8, 4), (255, 0, 0))
            write_input(path, im, "sam3", (2, 3))
            data = np.fromfile(path, "<f4")
            np.testing.assert_array_equal(data[:-2].reshape(3, -1)[:, 0], [1, -1, -1])
            np.testing.assert_array_equal(data[-2:], [252, 756])
            with self.assertRaises(ValueError):
                write_input(path, im, "sam3", (8, 3))
            write_input(path, im, "metric", None)
            rgb = np.fromfile(path, "<f4").reshape(3, 504, 504)[:, 0, 0]
            np.testing.assert_allclose(
                rgb, [(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225], rtol=1e-6
            )

    def test_mask_selection_and_absence(self) -> None:
        masks = np.zeros((3, 2, 2), np.float32)
        masks[1, :, :] = [-1, 1]
        scores = np.array([0.1, 0.9, 0.3], np.float32)
        mask = select_mask(masks, scores, 2, self.view)
        self.assertTrue(mask[:, 4:].all())
        self.assertFalse(mask[:, :4].any())
        self.assertFalse(select_mask(masks, scores, -1, self.view).any())

    def test_tiling_preserves_attention(self) -> None:
        rng = np.random.default_rng(42)
        values = {
            k: rng.normal(size=s).astype(np.float32)
            for k, s in {"q": (1, 2, 36, 4), "k": (1, 2, 4, 36), "v": (1, 2, 36, 4)}.items()
        }
        inputs = [
            helper.make_tensor_value_info(k, onnx.TensorProto.FLOAT, a.shape) for k, a in values.items()
        ]
        ops, outputs = [], []
        for i in (7, 15, 23, 31):
            name = f"/vision_encoder/backbone/layers.{i}/attention/MatMul"
            dots, weights, out = f"d{i}", f"w{i}", f"o{i}"
            ops.extend(
                [
                    helper.make_node("MatMul", ["q", "k"], [dots], name=name),
                    helper.make_node("Softmax", [dots], [weights], axis=-1),
                    helper.make_node("MatMul", [weights, "v"], [out]),
                ]
            )
            outputs.append(helper.make_tensor_value_info(out, onnx.TensorProto.FLOAT, values["q"].shape))
        model = helper.make_model(
            helper.make_graph(ops, "attention", inputs, outputs),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )

        def run() -> list[np.ndarray]:
            return ort.InferenceSession(
                model.SerializeToString(), providers=["CPUExecutionProvider"]
            ).run(None, values)

        expected = run()
        split_attention(model)
        np.testing.assert_allclose(run(), expected, atol=1e-5)
