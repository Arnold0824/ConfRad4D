"""Static-shape TensorRT-friendly ONNX Exporter & Numerical Parity Verifier (0-GPU capable).

Verifies:
1. Full ConfRad4D graph exports cleanly to ONNX opset 17 with strictly static shapes (no spconv / dynamic loops).
2. onnx.checker passes cleanly.
3. onnxruntime CPU inference matches PyTorch FP32 outputs with max_abs_diff < 1e-4.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from src.models.confrad4d import ConfRad4DDetector


class _ONNXExportWrapper(nn.Module):
    def __init__(self, detector: ConfRad4DDetector) -> None:
        super().__init__()
        self.detector = detector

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
        return (
            out["hm_logits"],
            out["reg_xy"],
            out["reg_z"],
            out["reg_dim"],
            out["reg_rot"],
            out["iou_logits"],
            out["log_sigma"],
            out["g_r"],
            out["g_c"],
        )


def export_and_verify_onnx(
    detector: ConfRad4DDetector,
    out_path: str | Path,
    max_pillars: int | None = None,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Export detector to static ONNX and assert numerical parity against PyTorch FP32 on CPU."""
    detector_cpu = detector.eval().cpu()
    wrapper = _ONNXExportWrapper(detector_cpu).eval()

    p_max = int(max_pillars or detector.cfg["data"]["max_pillars"])
    n_pts = int(detector.cfg["data"]["max_points_per_pillar"])
    h_img, w_img = detector.img_hw

    rng = np.random.default_rng(20261215)
    pts = torch.from_numpy(rng.normal(0, 1, size=(1, p_max, n_pts, 5)).astype(np.float32))
    pts[..., 0] = pts[..., 0].abs() * 20.0 + 5.0
    pts[..., 3] = pts[..., 3].abs()
    coords = torch.zeros((1, p_max, 2), dtype=torch.int32)
    coords[0, :64, 0] = torch.arange(64, dtype=torch.int32) % detector.grid_y
    coords[0, :64, 1] = torch.arange(64, dtype=torch.int32) % detector.grid_x
    num_pts = torch.zeros((1, p_max), dtype=torch.int32)
    num_pts[0, :64] = 8
    img_01 = torch.from_numpy(rng.uniform(0.0, 1.0, size=(1, 3, h_img, w_img)).astype(np.float32))
    img = (img_01 - 0.5) / 0.25
    r2i = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    r2i[0, 0, 0] = 500.0
    r2i[0, 1, 1] = 500.0
    r2i[0, 0, 2] = w_img / 2.0
    r2i[0, 1, 2] = h_img / 2.0

    inputs = (pts, coords, num_pts, img, img_01, r2i)
    in_names = ["pillar_points", "pillar_coords", "pillar_num_pts", "image", "image_01", "radar2image"]
    out_names = ["hm_logits", "reg_xy", "reg_z", "reg_dim", "reg_rot", "iou_logits", "log_sigma", "g_r", "g_c"]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        pt_outs = wrapper(*inputs)
        torch.onnx.export(
            wrapper,
            inputs,
            str(out_path),
            input_names=in_names,
            output_names=out_names,
            opset_version=17,
            do_constant_folding=True,
        )

    model_onnx = onnx.load(str(out_path))
    onnx.checker.check_model(model_onnx)

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_inputs = {name: t.numpy() for name, t in zip(in_names, inputs)}
    ort_outs = sess.run(out_names, ort_inputs)

    diffs = {}
    max_diff_all = 0.0
    for name, pt_t, ort_a in zip(out_names, pt_outs, ort_outs):
        d = float(np.max(np.abs(pt_t.numpy() - ort_a)))
        diffs[name] = d
        max_diff_all = max(max_diff_all, d)

    assert max_diff_all < atol, f"ONNX parity failed: max_abs_diff={max_diff_all:.6e} >= {atol}"
    return {
        "onnx_path": str(out_path),
        "onnx_size_mb": round(out_path.stat().st_size / 1e6, 2),
        "opset": 17,
        "max_abs_diff": max_diff_all,
        "per_output_diff": diffs,
        "parity_pass": True,
    }
