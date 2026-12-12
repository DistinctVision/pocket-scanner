"""Use the shared Stella tracker and run the Android ONNX models on the CPU."""

import ctypes as ct
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


_BYTE_PTR = ct.POINTER(ct.c_uint8)
_DEPTH_PTR = ct.POINTER(ct.c_uint16)
_FLOAT_PTR = ct.POINTER(ct.c_float)
_MATCHER = ct.CFUNCTYPE(
    ct.c_int, _BYTE_PTR, _BYTE_PTR, ct.c_int, ct.c_int, ct.c_double, _FLOAT_PTR, ct.c_int,
)


class Frame(ct.Structure):
    _fields_ = [
        ("state", ct.c_char_p),
        ("pose", ct.c_float * 17),
        ("matches", ct.c_int),
        ("inliers", ct.c_int),
        ("submitted_prior", ct.c_int),
        ("inference_ms", ct.c_double),
        ("recovered_ms", ct.c_double),
    ]


class NeuralMatcher:
    def __init__(self, models: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        self.extractor = ort.InferenceSession(str(models / "xfeat.onnx"), options, providers=providers)
        self.matcher = ort.InferenceSession(str(models / "lighterglue.onnx"), options, providers=providers)
        self.reference_time = None
        self.reference = None
        self.error = None

    def features(self, image):
        tensor = image[None, None].astype(np.float32) / np.float32(255)
        points, descriptors, scores = self.extractor.run(
            ["keypoints", "descriptors", "scores"], {"image": tensor},
        )
        valid = scores[0] > 0
        return points[:, valid], descriptors[:, valid]

    def match(self, reference, current, width, height, timestamp, output, capacity):
        try:
            if self.reference_time != timestamp:
                self.reference = self.features(np.ctypeslib.as_array(reference, (height, width)))
                self.reference_time = timestamp
            points0, descriptors0 = self.reference
            points1, descriptors1 = self.features(np.ctypeslib.as_array(current, (height, width)))
            if points0.shape[1] < 20 or points1.shape[1] < 20:
                return 0
            matches, = self.matcher.run(["matches"], {
                "keypoints0": points0, "keypoints1": points1,
                "descriptors0": descriptors0, "descriptors1": descriptors1,
            })
            if matches.shape != (1, points0.shape[1]):
                raise ValueError(f"Unexpected LighterGlue output shape {matches.shape}")
            indices = matches[0]
            valid = (indices >= 0) & (indices < points1.shape[1])
            count = int(valid.sum())
            if count > capacity:
                raise ValueError(f"LighterGlue returned {count} pairs, maximum is {capacity}")
            pairs = np.ctypeslib.as_array(output, (capacity * 4,)).reshape(capacity, 4)
            pairs[:count, :2] = points0[0, valid]
            pairs[:count, 2:] = points1[0, indices[valid]]
            return count
        except BaseException as error:
            # ctypes callbacks cannot propagate exceptions across the C ABI.
            self.error = error
            return -1


class Tracker:
    def __init__(self, library: Path, vocab: Path, config: Path, matcher: NeuralMatcher | None):
        self.library = ct.CDLL(os.fspath(library))
        self.library.pocket_replay_start.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_size_t]
        self.library.pocket_replay_start.restype = ct.c_void_p
        self.library.pocket_replay_feed.argtypes = [
            ct.c_void_p, _BYTE_PTR, _DEPTH_PTR, ct.c_int, ct.c_int, ct.c_double,
            _MATCHER, ct.POINTER(Frame), ct.c_char_p, ct.c_size_t,
        ]
        self.library.pocket_replay_feed.restype = ct.c_int
        self.library.pocket_replay_stop.argtypes = [ct.c_void_p]
        self.library.pocket_replay_stop.restype = None
        self.matcher = matcher
        self.callback = _MATCHER(matcher.match) if matcher is not None else _MATCHER()
        self.error = ct.create_string_buffer(1024)
        self.handle = self.library.pocket_replay_start(
            os.fsencode(vocab), os.fsencode(config), self.error, len(self.error),
        )
        if not self.handle:
            raise RuntimeError(self.error.value.decode(errors="replace") or "Stella failed to start")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.library.pocket_replay_stop(self.handle)
        self.handle = None

    def feed(self, gray: np.ndarray, depth: np.ndarray, timestamp: float) -> Frame:
        if not self.handle:
            raise RuntimeError("The tracker has been closed")
        if gray.ndim != 2 or not gray.size or depth.shape != gray.shape:
            raise ValueError("Grayscale and depth must be nonempty aligned 2D arrays")
        gray = np.ascontiguousarray(gray, dtype=np.uint8)
        depth = np.ascontiguousarray(depth, dtype=np.uint16)
        height, width = gray.shape
        frame = Frame()
        status = self.library.pocket_replay_feed(
            self.handle, gray.ctypes.data_as(_BYTE_PTR), depth.ctypes.data_as(_DEPTH_PTR),
            width, height, timestamp, self.callback, ct.byref(frame), self.error, len(self.error),
        )
        if self.matcher is not None and self.matcher.error is not None:
            raise self.matcher.error
        if status != 0:
            raise RuntimeError(self.error.value.decode(errors="replace") or "Stella failed to track the frame")
        return frame
