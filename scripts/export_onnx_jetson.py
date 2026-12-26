#!/usr/bin/env python3
"""Export ConfRad4D Stage-1 detector (forward_tensors) to static opset-17 ONNX on CPU & verify parity."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import build_model


class Stage1ONNXWrapper(nn.Module):
    """Fixed-output tuple wrapper around ConfRad4DDetector.forward_tensors for static ONNX/TensorRT."""

    def __init__(self, detector: nn.Module, out_keys: list[str]) -> None:
        super().__init__()
        self.detector = detector
        self.out_keys = out_keys

    def forward(
        self,
        pillar_points: torch.Tensor,
        pillar_coords: torch.Tensor,
        pillar_num_pts: torch.Tensor,
        image: torch.Tensor,
        image_01: torch.Tensor,
        radar2image: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        out = self.detector.forward_tensors(
            pillar_points=pillar_points,
            pillar_coords=pillar_coords,
            pillar_num_pts=pillar_num_pts,
            image=image,
            image_01=image_01,
            radar2image=radar2image,
        )
        return tuple(out[k] for k in self.out_keys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out-onnx", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=16)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    arch = ckpt["arch"]
    dcfg = cfg["data"]
    # Disable pretrained download attempts during clean export
    cfg["model"]["camera_encoder"]["pretrained"] = False

    model = build_model(cfg, arch=arch).cpu().eval()
    model.load_state_dict(ckpt["model_state"])
    # Ensure auxiliary training-only segmentation head is not exported
    if hasattr(model, "camera_branch") and model.camera_branch is not None:
        model.camera_branch.use_aux_2d_seg = False

    max_p = int(dcfg["max_pillars"])
    max_pts = int(dcfg["max_points_per_pillar"])
    in_ch = int(dcfg.get("in_point_ch", 7))
    img_h, img_w = int(dcfg["image_size"][0]), int(dcfg["image_size"][1])
    pc_range = dcfg["point_cloud_range"]
    voxel_sz = dcfg["voxel_size"]
    gx = int(round((pc_range[3] - pc_range[0]) / voxel_sz[0]))
    gy = int(round((pc_range[4] - pc_range[1]) / voxel_sz[1]))

    torch.manual_seed(20261215)
    pillar_points = torch.randn(1, max_p, max_pts, in_ch, dtype=torch.float32)
    pillar_coords = torch.stack(
        [
            torch.randint(0, gy, (1, max_p)),
            torch.randint(0, gx, (1, max_p)),
        ],
        dim=-1,
    ).to(torch.int64)
    pillar_num_pts = torch.randint(1, max_pts + 1, (1, max_p), dtype=torch.float32)
    image = torch.randn(1, 3, img_h, img_w, dtype=torch.float32)
    image_01 = torch.rand(1, 3, img_h, img_w, dtype=torch.float32)
    radar2image = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    radar2image[0, 0, 0] = 800.0
    radar2image[0, 1, 1] = 800.0
    radar2image[0, 0, 2] = img_w / 2.0
    radar2image[0, 1, 2] = img_h / 2.0

    with torch.no_grad():
        sample_out = model.forward_tensors(pillar_points, pillar_coords, pillar_num_pts, image, image_01, radar2image)
    out_keys = sorted(k for k, v in sample_out.items() if isinstance(v, torch.Tensor))
    print(f"[EXPORT] arch={arch} | img=({img_h},{img_w}) | pillars={max_p}x{max_pts} | out_keys={out_keys}")

    wrapper = Stage1ONNXWrapper(model, out_keys).eval()
    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    in_names = ["pillar_points", "pillar_coords", "pillar_num_pts", "image", "image_01", "radar2image"]
    torch.onnx.export(
        wrapper,
        (pillar_points, pillar_coords, pillar_num_pts, image, image_01, radar2image),
        str(args.out_onnx),
        input_names=in_names,
        output_names=out_keys,
        opset_version=args.opset,
        do_constant_folding=True,
    )
    mb = args.out_onnx.stat().st_size / (1024 * 1024)
    print(f"[SAVED] {args.out_onnx} ({mb:.2f} MB)")

    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.out_onnx), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        out_keys,
        {
            "pillar_points": pillar_points.numpy(),
            "pillar_coords": pillar_coords.numpy(),
            "pillar_num_pts": pillar_num_pts.numpy(),
            "image": image.numpy(),
            "image_01": image_01.numpy(),
            "radar2image": radar2image.numpy(),
        },
    )
    for k, ref_t, got in zip(out_keys, [sample_out[k] for k in out_keys], ort_out):
        diff = float(np.max(np.abs(ref_t.numpy() - got)))
        print(f"  parity {k:14s}: shape={tuple(got.shape)} max|Δ|={diff:.3e}")


if __name__ == "__main__":
    main()
