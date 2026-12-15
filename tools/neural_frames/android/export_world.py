"""Export the YOLO-World-Seg M LVIS checkpoint with a fixed, offline CLIP vocabulary.

Inference-only implementation of the dual VL-PAN architecture from AILab-CVC/YOLO-World.
GPL-3.0. See src/main/assets/YOLO-LICENSE.txt. No MMDetection or CUDA ops required.
"""

import argparse
import hashlib
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import Tensor

BASE = Path(__file__).parent
MODEL = "https://huggingface.co/wondervictor/YOLO-World/resolve/4340b03f4f59f46279a6581bbb818e0f77765d4d/yolo_world_seg_m_dual_vlpan_2e-4_80e_8gpus_allmodules_finetune_lvis-ca465825.pth"
TOKENIZER = "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/tokenizer.json"


def obtain(path: Path, url: str, digest: str) -> Path:
    if not path.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "2", url, "-o", path], check=True)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected file: {path}")
    return path


class World(torch.nn.Module):
    """Single-image export. Image dimensions divide evenly by the 3x3 pooling grid."""

    def __init__(self, weights: dict[str, Tensor], ids: Tensor):
        super().__init__()
        self.w = weights
        self.text = self.encode(ids)

    def linear(self, x: Tensor, name: str) -> Tensor:
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def norm(self, x: Tensor, name: str) -> Tensor:
        scale = self.w[name + ".weight"]
        return F.layer_norm(x, (int(scale.shape[0]),), scale, self.w[name + ".bias"])

    def encode(self, ids: Tensor) -> Tensor:
        """Evaluate the checkpoint's CLIP text tower once, before tracing."""
        p = "backbone.text_model.model.text_model."
        x = self.w[p + "embeddings.token_embedding.weight"][ids]
        x = x + self.w[p + "embeddings.position_embedding.weight"][: ids.size(1)]
        for index in range(12):
            layer = p + f"encoder.layers.{index}."
            a = self.norm(x, layer + "layer_norm1")
            q, k, v = [
                self.linear(a, layer + "self_attn." + key + "_proj")
                .view(len(ids), -1, 8, 64)
                .transpose(1, 2)
                for key in "qkv"
            ]
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.linear(out.transpose(1, 2).reshape_as(x), layer + "self_attn.out_proj")
            a = self.linear(self.norm(x, layer + "layer_norm2"), layer + "mlp.fc1")
            x = x + self.linear(a * torch.sigmoid(1.702 * a), layer + "mlp.fc2")
        eos = self.norm(x, p + "final_layer_norm")[torch.arange(len(ids)), ids.argmax(-1)]
        return F.normalize(self.linear(eos, "backbone.text_model.model.text_projection"))

    def conv(self, x: Tensor, name: str, step: int = 1, activate: bool = True) -> Tensor:
        kernel = self.w[name + ".conv.weight"]
        x = F.conv2d(x, kernel, stride=step, padding=int(kernel.shape[-1]) // 2)
        bn = name + ".bn."
        x = F.batch_norm(
            x,
            self.w[bn + "running_mean"],
            self.w[bn + "running_var"],
            self.w[bn + "weight"],
            self.w[bn + "bias"],
            eps=0.001,
        )
        return F.silu(x) if activate else x

    def csp(self, x: Tensor, name: str, count: int, text: Tensor | None = None) -> Tensor:
        parts = list(self.conv(x, name + ".main_conv").chunk(2, dim=1))
        for i in range(count):
            key = name + f".blocks.{i}."
            a = self.conv(self.conv(parts[-1], key + "conv1"), key + "conv2")
            parts.append(a + parts[-1] if text is None else a)
        if text is not None:
            prefix = name + ".attn_block."
            bias = self.w[prefix + "bias"]
            heads = int(bias.shape[0])
            feat = parts[-1]
            guide = self.linear(text, prefix + "guide_fc").view(-1, heads, 32).permute(1, 2, 0)
            logits = feat.view(heads, 32, -1).transpose(1, 2) @ guide
            gate = (logits.amax(-1) / 32**0.5 + bias[:, None]).sigmoid()
            proj = self.conv(feat, prefix + "project_conv", activate=False)
            parts.append((proj.view(heads, 32, -1) * gate[:, None]).view_as(feat))
        return self.conv(torch.cat(parts, dim=1), name + ".final_conv")

    def enhanced(self, layers: list[Tensor]) -> Tensor:
        prefix = "neck.text_enhancer."
        pooled = []
        for i, x in enumerate(layers):
            key = prefix + f"projections.{i}.conv."
            a = F.conv2d(x, self.w[key + "weight"], self.w[key + "bias"])
            pooled.append(F.adaptive_max_pool2d(a, 3).view(256, 9))
        image = torch.cat(pooled, 1).T

        def project(x: Tensor, key: str) -> Tensor:
            a = self.norm(x, prefix + key + ".0")
            return self.linear(a, prefix + key + ".1").view(-1, 8, 32).transpose(0, 1)

        q, k, v = project(self.text, "query"), project(image, "key"), project(image, "value")
        mixing = (q @ k.transpose(1, 2) / 32**0.5).softmax(-1)
        return self.text + self.linear(
            (mixing @ v).transpose(0, 1).reshape(-1, 256), prefix + "proj"
        )

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor]:
        p = "backbone.image_model."
        x = self.conv(image, p + "stem", 2)
        features = []
        for i, count in enumerate([2, 4, 4, 2], 1):
            layer = p + f"stage{i}."
            x = self.csp(self.conv(x, layer + "0", 2), layer + "1", count)
            features.append(x)
        pool = [self.conv(x, p + "stage4.2.conv1")]
        for _ in range(3):
            pool.append(F.max_pool2d(pool[-1], 5, stride=1, padding=2))
        inner = [self.conv(torch.cat(pool, 1), p + "stage4.2.conv2")]
        for i, skip in enumerate([features[2], features[1]]):
            x = torch.cat([F.interpolate(inner[0], scale_factor=2), skip], 1)
            inner.insert(0, self.csp(x, f"neck.top_down_layers.{i}", 2, self.text))
        text = self.enhanced(inner)
        levels = [inner[0]]
        for i in range(2):
            x = self.conv(levels[-1], f"neck.downsample_layers.{i}", 2)
            levels.append(
                self.csp(torch.cat([x, inner[i + 1]], 1), f"neck.bottom_up_layers.{i}", 2, text)
            )
        head = "bbox_head.head_module."
        proto = head + "proto_pred."
        masks = F.interpolate(self.conv(levels[0], proto + "conv1"), scale_factor=2)
        masks = self.conv(self.conv(masks, proto + "conv2"), proto + "conv3")
        predictions = []
        for i, x in enumerate(levels):

            def predict(kind: str, i: int = i, x: Tensor = x) -> Tensor:
                key = head + f"{kind}_preds.{i}."
                a = self.conv(self.conv(x, key + "0"), key + "1")
                return F.conv2d(a, self.w[key + "2.weight"], self.w[key + "2.bias"]).flatten(2)[0].T

            contrast = head + f"cls_contrasts.{i}."
            logits = F.normalize(predict("cls")) @ self.text.T
            score, category = (
                logits * self.w[contrast + "logit_scale"].exp() + self.w[contrast + "bias"]
            ).max(1)
            offsets = predict("reg").reshape(-1, 4, 16).softmax(-1) @ torch.arange(
                16, dtype=torch.float32
            )
            size = 72 >> i
            y, xpos = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
            center = torch.stack([xpos, y], dim=-1).reshape(-1, 2) + 0.5
            boxes = torch.cat([center - offsets[:, :2], center + offsets[:, 2:]], 1) * (8 << i)
            predictions.append(
                torch.cat(
                    [boxes, score.sigmoid()[:, None], category.float()[:, None], predict("seg")], 1
                )
            )
        return torch.cat(predictions, 0), masks


@torch.no_grad()
def export(cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    checkpoint = obtain(
        cache / "seg.pth", MODEL, "ca4658259667fdb0192d9f6728950c8d172ae941f2fb5540aac872ecc4836455"
    )
    tokenizer = obtain(
        cache / "tokenizer.json",
        TOKENIZER,
        "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    )
    tokens = Tokenizer.from_file(str(tokenizer))
    tokens.enable_padding()
    labels = (BASE / "labels.txt").read_text().splitlines()
    ids = torch.tensor([a.ids for a in tokens.encode_batch(labels)])
    model = World(
        torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"], ids
    ).eval()
    torch.onnx.export(
        model,
        torch.zeros(1, 3, 576, 576),
        cache / "world.onnx",
        opset_version=17,
        input_names=["image"],
        output_names=["predictions", "prototypes"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/pocket-scanner/neural-frames/yolo"
    )
    export(parser.parse_args().cache)
