"""Export the XFeat and LighterGlue models used by Android tracking."""

import argparse
from pathlib import Path
import sys

import onnx
import torch
import torch.nn.functional as F
from torch import nn


WIDTH, HEIGHT = 384, 288
TOP_K = 256


class SparseXFeat(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("bounds", torch.tensor([WIDTH - 1, HEIGHT - 1]))
        # Sample reliability at every candidate after the same grid transform
        # used by XFeat's sparse interpolator.
        y, x = torch.meshgrid(torch.arange(HEIGHT), torch.arange(WIDTH), indexing="ij")
        self.register_buffer("pixels", 2 * torch.stack((x, y), dim=-1)[None] / self.bounds - 1)

    def forward(self, image):
        descriptors, logits, reliability = self.backbone(image)
        heat = logits.softmax(dim=1)[:, :64]
        heat = heat.reshape(1, 8, 8, HEIGHT // 8, WIDTH // 8)
        heat = heat.permute(0, 3, 1, 4, 2).reshape(1, 1, HEIGHT, WIDTH)
        maxima = (heat == F.max_pool2d(heat, 5, stride=1, padding=2)) & (heat > 0.05)
        reliability = F.grid_sample(reliability, self.pixels, align_corners=False)
        ranked = torch.where(maxima, heat * reliability, -1.0).flatten(1)
        scores, indices = ranked.topk(TOP_K, dim=1)
        points = torch.stack((indices % WIDTH, indices // WIDTH), dim=-1).float()
        grid = (2 * points / self.bounds - 1).unsqueeze(2)
        descriptors = F.grid_sample(F.normalize(descriptors, dim=1), grid,
                                    mode="bicubic", align_corners=False)
        return points, F.normalize(descriptors.squeeze(-1).transpose(1, 2), dim=-1), scores


class MatchXFeat(nn.Module):
    def __init__(self, matcher):
        super().__init__()
        self.matcher = matcher
        self.register_buffer("center", torch.tensor([WIDTH / 2, HEIGHT / 2]))

    def forward(self, points0, points1, descriptors0, descriptors1):
        encoding0 = self.matcher.posenc((points0 - self.center) / (WIDTH / 2))
        encoding1 = self.matcher.posenc((points1 - self.center) / (WIDTH / 2))
        desc0 = self.matcher.input_proj(descriptors0)
        desc1 = self.matcher.input_proj(descriptors1)
        for layer in self.matcher.transformers:
            desc0, desc1 = layer(desc0, desc1, encoding0, encoding1)

        # LightGlue's filter ignores the unmatched row and column of the log
        # assignment, so export only the scores for actual feature pairs.
        assignment = self.matcher.log_assignment[-1]
        scale = assignment.dim ** 0.25
        projected0 = assignment.final_proj(desc0) / scale
        projected1 = assignment.final_proj(desc1) / scale
        similarity = projected0 @ projected1.transpose(1, 2)
        confidence0 = F.logsigmoid(assignment.matchability(desc0))
        confidence1 = F.logsigmoid(assignment.matchability(desc1)).transpose(1, 2)
        scores = similarity.log_softmax(2) + similarity.log_softmax(1) + confidence0 + confidence1
        values, best0 = scores.max(2)
        best1 = scores.argmax(1)
        indices = torch.arange(points0.shape[1], device=points0.device)[None]
        mutual = best1.gather(1, best0) == indices
        return torch.where(mutual & (values.exp() > 0.1), best0, -1)


def export(model, inputs, path, input_names, output_names, dynamic_shapes=None):
    dynamic = dynamic_shapes is not None
    torch.onnx.export(
        model.eval(), inputs, path, input_names=input_names, output_names=output_names,
        dynamic_shapes=dynamic_shapes, opset_version=18 if dynamic else 17,
        dynamo=dynamic, external_data=False,
    )
    onnx.checker.check_model(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="Checkout of verlab/accelerated_features")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    from modules.lighterglue import LighterGlue
    from modules.model import XFeatModel

    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    backbone = XFeatModel()
    backbone.load_state_dict(torch.load(args.upstream / "weights/xfeat.pt", map_location="cpu"))
    export(SparseXFeat(backbone), (torch.zeros(1, 1, HEIGHT, WIDTH),),
           args.output / "xfeat.onnx", ["image"], ["keypoints", "descriptors", "scores"])

    matcher = LighterGlue(str(args.upstream / "weights/xfeat-lighterglue.pt")).net.cpu()
    for layer in matcher.transformers:
        # Use explicit attention math for dynamic lengths in the ONNX export.
        layer.self_attn.inner_attn.has_sdp = False
    n0 = torch.export.Dim("N0", min=20, max=TOP_K)
    n1 = torch.export.Dim("N1", min=20, max=TOP_K)
    export(
        MatchXFeat(matcher), (torch.zeros(1, 24, 2), torch.zeros(1, 28, 2),
                             torch.zeros(1, 24, 64), torch.zeros(1, 28, 64)),
        args.output / "lighterglue.onnx",
        ["keypoints0", "keypoints1", "descriptors0", "descriptors1"], ["matches"],
        ({1: n0}, {1: n1}, {1: n0}, {1: n1}),
    )


if __name__ == "__main__":
    main()
