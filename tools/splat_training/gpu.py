"""SlangPy dispatch and tile rasterization using the Android shader sources."""

import re
import sys
from collections.abc import Mapping
from math import prod
from pathlib import Path
from typing import TypeVar

import numpy as np
import slangpy as spy
from numpy.typing import NDArray

from .capture import View

Scalar = TypeVar("Scalar", bound=np.generic)
PushConstants = Mapping[str, int | float | spy.float4]

SHADERS = Path(__file__).resolve().parents[2] / "android/app/src/main/cpp/vk/shaders"
TILE = 16
SCAN = 128
REDUCE = 8192
GRID_SHAPE = (12, 8, 16, 16)
GRID_CELL = prod(GRID_SHAPE)
BUFFER_USAGE = (
    spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
    | spy.BufferUsage.copy_source | spy.BufferUsage.copy_destination
)
ENTRIES = {
    "splat_project": ("project",),
    "splat_tile": ("countTiles",),
    "splat_scan": ("scanBlock",),
    "splat_scan_add": ("scanAdd",),
    "splat_keys": ("writeKeys",),
    "splat_sort": ("radixHist",),
    "splat_scatter": ("radixScatter",),
    "splat_ranges": ("markRanges",),
    "splat_blend": ("blendRgb", "blendRgbEd"),
    "splat_blend_back": ("blendBackwardRgb", "blendBackwardRgbEd"),
    "splat_depth": ("depthLossWide",),
    "splat_params": ("paramGrad",),
    "splat_adam": ("adamGauss",),
    "splat_adam_grid": ("adamGrid",),
    "bilagrid": ("sliceGrid", "gridTv"),
    "ssim": ("ssimForwardRows", "ssimForwardColumns", "ssimBackwardRows", "ssimBackwardColumns", "reduceLossWide"),
}


def ceil_div(n: int, block: int) -> int:
    """Count workgroups including a partial final block."""
    return (n + block - 1) // block


def read_buffer(
    buffer: spy.Buffer, dtype: type[Scalar], shape: tuple[int, ...],
) -> NDArray[Scalar]:
    """Read the active prefix of a GPU buffer as an array of the requested dtype and shape."""
    size = prod(shape)
    return buffer.to_numpy().view(dtype).reshape(-1)[:size].reshape(shape)


class Gpu:
    """Compile Android Slang kernels and record dispatches for Metal or Vulkan."""

    def __init__(self, backend: str, shader_dir: Path = SHADERS) -> None:
        """Select the device and adapt Vulkan bindings for SlangPy reflection."""
        if backend == "auto":
            backend = "metal" if sys.platform == "darwin" else "vulkan"
        self.backend = backend
        self.device = spy.Device(
            type=getattr(spy.DeviceType, backend),
            enable_hot_reload=False,
            compiler_options={
                "matrix_layout": spy.SlangMatrixLayout.row_major,
                "include_paths": [str(shader_dir)],
            },
        )
        self.kernels: dict[str, spy.ComputeKernel] = {}
        for file, entries in ENTRIES.items():
            path = shader_dir / f"{file}.slang"
            source = path.read_text()
            # Use SlangPy's reflected bindings on both backends. Only the
            # Vulkan descriptor and push-constant declarations are adapted.
            source = re.sub(r"\[\[vk::binding\(\d+, 0\)\]\]\s*", "", source)
            source, fields = re.subn(
                r"\[\[vk::push_constant\]\]\s*(\w+) pc;", r"ConstantBuffer<\1> pc;", source,
            )
            if fields != 1:
                raise ValueError(f"{path.name} must declare a single push block named pc")
            module = self.device.load_module_from_source(file, source, path)
            for entry in entries:
                program = self.device.link_program([module], [module.entry_point(entry)])
                self.kernels[entry] = self.device.create_compute_kernel(program)

    def buffer(
        self, size: int, label: str, data: NDArray[np.generic] | None = None,
    ) -> spy.Buffer:
        """Allocate size bytes of shader-accessible storage with optional initial data."""
        return self.device.create_buffer(size=size, label=label, data=data, usage=BUFFER_USAGE)

    def encoder(self) -> spy.CommandEncoder:
        """Start recording a batch of GPU commands."""
        return self.device.create_command_encoder()

    def submit(self, command: spy.CommandEncoder) -> None:
        """Finish the encoder and enqueue its commands on the device."""
        self.device.submit_command_buffer(command.finish())

    def dispatch(
        self,
        command: spy.CommandEncoder,
        entry: str,
        threads: int | tuple[int, int, int],
        pc: PushConstants,
        **buffers: spy.Buffer,
    ) -> None:
        """Record a kernel launch using thread counts and named shader bindings."""
        if isinstance(threads, int):
            threads = (threads, 1, 1)
        self.kernels[entry].dispatch(
            thread_count=threads, vars={"pc": pc, **buffers}, command_encoder=command,
        )


class Rasterizer:
    """Own resolution-dependent buffers and the latest tile-sorted render for backpropagation."""

    def __init__(self, gpu: Gpu, width: int, height: int) -> None:
        """Allocate per-pixel and per-tile storage at the requested resolution."""
        self.gpu = gpu
        self.width = width
        self.height = height
        self.tiles_x = ceil_div(width, TILE)
        self.tiles_y = ceil_div(height, TILE)
        self.tiles = self.tiles_x * self.tiles_y
        self.pixels = width * height
        self.frame = {"width": width, "height": height}
        self.tile = self.frame | {"tilesX": self.tiles_x, "tilesY": self.tiles_y}

        self.image = gpu.buffer(self.pixels * 12, "RGB render")
        self.blend = gpu.buffer(self.pixels * 12, "Per-pixel transmittance, end, expected depth")
        self.ranges = gpu.buffer(self.tiles * 8, "Tile ranges")
        self.tail = gpu.buffer(8, "Last tile offset and count")
        self.totals = gpu.buffer(16 * 4, "Radix digit totals")
        self.zero_bases = gpu.buffer(16 * 4, "Zero offsets for a full histogram scan", np.zeros(16, dtype=np.int32))
        self.scan_sums: dict[int, tuple[spy.Buffer, spy.Buffer]] = {}
        self.pair_capacity = 0
        self.pair_count = 0

    def allocate_population(self, count: int) -> None:
        """Reserve projection and tile-count buffers for count Gaussians."""
        self.splats = self.gpu.buffer(count * 48, "Projected splats")
        self.counts = self.gpu.buffer(count * 4, "Tiles per splat")
        self.offsets = self.gpu.buffer(count * 4, "Exclusive tile offsets")

    def camera(self, view: View, count: int) -> dict[str, int | spy.float4]:
        """Pack pose rows and intrinsics scaled to the current render resolution."""
        fx, fy, cx, cy = view.intrinsics
        scale_x, scale_y = self.width / view.width, self.height / view.height
        return self.frame | {
            "count": count,
            "row0": spy.float4(*view.pose[0]),
            "row1": spy.float4(*view.pose[1]),
            "row2": spy.float4(*view.pose[2]),
            "intr": spy.float4(fx * scale_x, fy * scale_y, cx * scale_x, cy * scale_y),
        }

    def scan(
        self, command: spy.CommandEncoder, src: spy.Buffer, dst: spy.Buffer, count: int, level: int = 0,
    ) -> None:
        """Hierarchical exclusive scan with the app's block and add kernels."""
        groups = ceil_div(count, SCAN)
        scratch = self.scan_sums.get(level)
        if scratch is None or scratch[0].size < groups * 4:
            scratch = (
                self.gpu.buffer(groups * 4, f"Scan sums {level}"),
                self.gpu.buffer(groups * 4, f"Scanned sums {level}"),
            )
            self.scan_sums[level] = scratch
        sums, prefixes = scratch
        self.gpu.dispatch(
            command, "scanBlock", count,
            {"n": count, "inBase": 0, "outBase": 0, "sumBase": 0},
            input=src, output=dst, sums=sums,
        )
        if groups > 1:
            self.scan(command, sums, prefixes, groups, level=level + 1)
            self.gpu.dispatch(
                command, "scanAdd", count, {"n": count, "dataBase": 0, "prefixBase": 0},
                data=dst, prefix=prefixes,
            )

    def allocate_pairs(self, count: int) -> None:
        """Grow radix-sort storage to fit the visible tile and splat pairs."""
        if count <= self.pair_capacity:
            return
        blocks = ceil_div(count, SCAN)
        self.key_a = self.gpu.buffer(count * 8, "Tile/depth keys A")
        self.key_b = self.gpu.buffer(count * 8, "Tile/depth keys B")
        self.id_a = self.gpu.buffer(count * 4, "Splat IDs A")
        self.id_b = self.gpu.buffer(count * 4, "Splat IDs B")
        self.hist = self.gpu.buffer(blocks * 16 * 4, "Radix histogram")
        self.hist_ex = self.gpu.buffer(blocks * 16 * 4, "Scanned radix histogram")
        self.pair_capacity = count

    def sort_pairs(self, count: int) -> tuple[spy.Buffer, spy.Buffer]:
        """Return the active key and ID buffers after stable sorting by tile and depth."""
        gpu = self.gpu
        keys, keys_out = self.key_a, self.key_b
        ids, ids_out = self.id_a, self.id_b
        blocks = ceil_div(count, SCAN)
        # Higher tile digits are all zero, so their stable passes are identities.
        bits = 32 + (self.tiles - 1).bit_length()
        command = gpu.encoder()
        for shift in range(0, bits, 4):
            pc = {"n": count, "blocks": blocks, "shift": shift}
            command.clear_buffer(self.totals)
            gpu.dispatch(command, "radixHist", count, pc, keys=keys, hist=self.hist, digitTotals=self.totals)
            # The digit-major histogram scan includes the offset of each digit.
            self.scan(command, self.hist, self.hist_ex, blocks * 16)
            gpu.dispatch(
                command, "radixScatter", count, pc, keysIn=keys, idsIn=ids, keysOut=keys_out,
                idsOut=ids_out, histEx=self.hist_ex, digitBase=self.zero_bases,
            )
            keys, keys_out = keys_out, keys
            ids, ids_out = ids_out, ids
        gpu.submit(command)
        return keys, ids

    def render(
        self, gauss: spy.Buffer, count: int, camera: PushConstants, with_depth: bool,
    ) -> None:
        """Project and blend the active Gaussians into RGB and optional expected depth."""
        gpu = self.gpu
        command = gpu.encoder()
        gpu.dispatch(command, "project", count, camera, gaussians=gauss, splats=self.splats)
        tile = self.tile | {"count": count}
        gpu.dispatch(command, "countTiles", count, tile, splats=self.splats, counts=self.counts)
        self.scan(command, self.counts, self.offsets, count)
        command.copy_buffer(self.tail, 0, self.offsets, (count - 1) * 4, 4)
        command.copy_buffer(self.tail, 4, self.counts, (count - 1) * 4, 4)
        gpu.submit(command)
        offset, last = map(int, read_buffer(self.tail, np.int32, (2,)))
        self.pair_count = offset + last
        if offset < 0 or last < 0 or self.pair_count > 2_000_000_000:
            raise RuntimeError("Tile pair count exceeds the rasterizer limit")
        if self.pair_count == 0:
            command = gpu.encoder()
            command.clear_buffer(self.image)
            command.clear_buffer(self.blend)
            gpu.submit(command)
            return
        self.allocate_pairs(self.pair_count)
        command = gpu.encoder()
        gpu.dispatch(
            command, "writeKeys", count, tile,
            splats=self.splats, offsets=self.offsets, keys=self.key_a, ids=self.id_a,
        )
        gpu.submit(command)
        keys, self.ids = self.sort_pairs(self.pair_count)
        command = gpu.encoder()
        command.clear_buffer(self.ranges)
        gpu.dispatch(
            command, "markRanges", self.pair_count, {"n": self.pair_count, "tiles": self.tiles},
            keys=keys, ranges=self.ranges,
        )
        gpu.dispatch(
            command, "blendRgbEd" if with_depth else "blendRgb",
            (self.tiles_x * 128, self.tiles_y, 1), self.tile,
            splats=self.splats, ranges=self.ranges, ids=self.ids, image=self.image, pixels=self.blend,
        )
        gpu.submit(command)

    def backward(
        self,
        command: spy.CommandEncoder,
        accum: spy.Buffer,
        image_grad: spy.Buffer,
        depth_grad: spy.Buffer,
        depth_weight: float,
        with_depth: bool,
    ) -> None:
        """Record gradient accumulation using the tile order from the last render."""
        if self.pair_count == 0:
            return
        buffers = {
            "splats": self.splats, "ranges": self.ranges, "ids": self.ids,
            "imageGrad": image_grad, "accum": accum, "pixels": self.blend,
        }
        if with_depth:
            buffers["depthGrad"] = depth_grad
        self.gpu.dispatch(
            command, "blendBackwardRgbEd" if with_depth else "blendBackwardRgb",
            (self.tiles_x * 128, self.tiles_y, 1), self.tile | {"depthWeight": depth_weight},
            **buffers,
        )
