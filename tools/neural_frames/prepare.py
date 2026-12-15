"""Prepare the pinned ONNX exports for memory-constrained Android CPU inference."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from onnx.helper import make_node


def split_attention(model: onnx.ModelProto) -> None:
    """Tile only the query axis. Every query still sees all 5184 keys and values."""
    nodes = model.graph.node
    for layer in (31, 23, 15, 7):
        name = f"/vision_encoder/backbone/layers.{layer}/attention/MatMul"
        index = next(i for i, n in enumerate(nodes) if n.name == name)
        qk, softmax, product = nodes[index : index + 3]
        if (
            softmax.op_type != "Softmax"
            or softmax.attribute[0].i != -1
            or product.op_type != "MatMul"
            or product.input[0] != softmax.output[0]
            or softmax.input[0] != qk.output[0]
        ):
            raise ValueError(f"Unexpected SAM3 graph near {name}")
        tiles = [f"tile_{layer}_{i}" for i in range(18)]
        ops = [make_node("Split", [qk.input[0]], tiles, axis=-2, num_outputs=len(tiles))]
        for tile in tiles:
            ops.extend(
                [
                    make_node("MatMul", [tile, qk.input[1]], [tile + "_dots"]),
                    make_node("Softmax", [tile + "_dots"], [tile + "_weights"], axis=-1),
                    make_node("MatMul", [tile + "_weights", product.input[1]], [tile + "_out"]),
                ]
            )
        ops.append(make_node("Concat", [t + "_out" for t in tiles], product.output, axis=-2))
        del nodes[index : index + 3]
        for op in reversed(ops):
            nodes.insert(index, op)


SOURCES = {
    "small": (
        "josazar/da3-small-onnx",
        "44dff770dd15a68e80dc411312f08c8db800fc4b",
        {
            "DA3-SMALL-392.onnx": "91dcbf4ee137897c64816c45d828f9a24dd61b8c6a25c71bc5f1f6e2c8a876bf",
        },
    ),
    "metric": (
        "Heliosoph/da3metric-large-onnx",
        "159aa982e543db46b672e196d3658f1d39a258b6",
        {
            "model.onnx": "ba0fd3c613901450c60f29ca7be63512ff06d0b8cd1601a60f4918726ea1a9cb",
        },
    ),
    "sam3": (
        "onnx-community/sam3-tracker-ONNX",
        "429305c8a5b3de597243d919a07e4e6bdcd00ef7",
        {
            "onnx/vision_encoder_q4.onnx": "b80cb1cb6ab80efe646ad49ffa11d398af76e8912eb966971932ef2d8e7fe11b",
            "onnx/vision_encoder_q4.onnx_data": "be632cacb4a82ef8be28285e49821b9dd7f96e3231cb90df631890f367110555",
            "onnx/prompt_encoder_mask_decoder.onnx": "4f9ac85291d634ae36a21ce940e3c09671cc05b6511966e5d3d96988b12b95f8",
            "onnx/prompt_encoder_mask_decoder.onnx_data": "2d870726d484cb496760fd139c21f115cf1b945c6b69583489faa2ac79f1d2ae",
        },
    ),
}


def prepare(directory: Path, model: str) -> None:
    """Verify source files and transform the large graphs in a temporary directory."""
    directory.mkdir(exist_ok=True, parents=True)
    repo, revision, files = SOURCES[model]
    with TemporaryDirectory(dir=directory) as tmp:
        for name, digest in files.items():
            dest = directory / Path(name).name
            source = dest
            if not dest.exists():
                source = Path(tmp) / dest.name
                url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
                subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", source, url], check=True)
            with source.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"SHA256 mismatch for {name}")
            if source != dest:
                source.rename(dest)
        if model == "sam3":
            graph = onnx.load(directory / "vision_encoder_q4.onnx", load_external_data=False)
            split_attention(graph)
            onnx.save(graph, directory / "sam3.onnx")
        if model == "metric":
            # Keeping weights external lets ORT map them without loading a 1.3 GB protobuf.
            graph = onnx.load(directory / "model.onnx")
            onnx.save(
                graph,
                Path(tmp) / "metric.onnx",
                save_as_external_data=True,
                location="metric.onnx_data",
                size_threshold=4096,
            )
            for name in ("metric.onnx_data", "metric.onnx"):
                (Path(tmp) / name).replace(directory / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=SOURCES)
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/pocket-scanner/neural-frames"
    )
    args = parser.parse_args()
    for model in args.models:
        prepare(args.cache, model)
