"""Module 3: Heteroscedastic 3D Metrology CenterHead + PointPillars AnchorHead,
Unified ConfRad4D Multi-Task Loss, and Fast Rotated BEV NMS Decoder.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.pruge import ConvBNAct


class SEBEVNeck(nn.Module):
    """Shared lightweight SE-FPN 2D BEV neck (100% TensorRT native)."""

    def __init__(self, ch: int = 128, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(ch, ch, k=3, s=1, p=1)
        self.drop = nn.Dropout2d(drop_prob) if drop_prob > 0.0 else nn.Identity()
        self.conv2 = ConvBNAct(ch, ch, k=3, s=1, p=1)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, ch // 4, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch // 4, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv2(self.drop(self.conv1(x)))
        return x + h * self.se(h)


class HeteroscedasticCenterHead(nn.Module):
    """Anchor-free CenterPoint-style 3D detection & GUM metrology uncertainty head.

    Outputs:
      - hm_logits: [B, num_classes, H_b, W_b]
      - reg_xy:    [B, 2, H_b, W_b]  sub-cell offset (dx, dy) in [0, 1]
      - reg_z:     [B, 1, H_b, W_b]  box center z (meters)
      - reg_dim:   [B, 3, H_b, W_b]  (log l, log w, log h)
      - reg_rot:   [B, 2, H_b, W_b]  (sin th, cos th)
      - iou_pred:  [B, 1, H_b, W_b]  IoU-aware confidence logit
      - log_sigma: [B, 4, H_b, W_b]  clamped (log_sx, log_sy, log_sz, log_sth)
    """

    def __init__(
        self,
        in_ch: int = 128,
        num_classes: int = 2,
        predict_log_sigma: bool = True,
        log_sigma_clamp: tuple[float, float] = (-4.0, 2.5),
        detach_sigma_branch: bool = False,
        xy_overshoot: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.predict_log_sigma = predict_log_sigma
        self.log_sigma_min, self.log_sigma_max = float(log_sigma_clamp[0]), float(log_sigma_clamp[1])
        self.detach_sigma_branch = detach_sigma_branch
        self.xy_overshoot = float(xy_overshoot)

        self.shared = ConvBNAct(in_ch, in_ch, k=3, s=1, p=1)
        self.hm = nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, num_classes, 1))
        # Standard focal-loss prior bias (-2.19 -> p=0.1) for stable early convergence
        nn.init.constant_(self.hm[-1].bias, -2.19)

        self.reg_xy = nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 2, 1))
        self.reg_z = nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 1, 1))
        self.reg_dim = nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 3, 1))
        self.reg_rot = nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 2, 1))
        self.iou_head = nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 1, 1))

        if predict_log_sigma:
            self.sigma_head = nn.Sequential(
                ConvBNAct(in_ch, 64, 3, 1, 1),
                nn.Conv2d(64, 4, 1),
            )
            # Initialize log_sigma around log(0.35m) ~ -1.05
            nn.init.constant_(self.sigma_head[-1].bias, -1.05)
        else:
            self.sigma_head = None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.shared(x)
        reg_xy_sig = torch.sigmoid(self.reg_xy(feat))
        if self.xy_overshoot > 0.0:
            reg_xy_out = (1.0 + 2.0 * self.xy_overshoot) * reg_xy_sig - self.xy_overshoot
        else:
            reg_xy_out = reg_xy_sig
        out = {
            "hm_logits": self.hm(feat),
            "reg_xy": reg_xy_out,
            "reg_z": self.reg_z(feat),
            "reg_dim": self.reg_dim(feat).clamp(-2.5, 3.5),
            "reg_rot": self.reg_rot(feat),
            "iou_logits": self.iou_head(feat),
        }
        if self.sigma_head is not None:
            s_in = feat.detach() if self.detach_sigma_branch else feat
            out["log_sigma"] = self.sigma_head(s_in).clamp(self.log_sigma_min, self.log_sigma_max)
        else:
            out["log_sigma"] = feat.new_full((feat.shape[0], 4, feat.shape[2], feat.shape[3]), -1.0)
        return out


class SeparateCenterHead(nn.Module):
    """Per-class independent CenterPoint + GUM Metrology head (eliminates Car/Ped/Cyc gradient conflict).

    Outputs pure 4D NCHW tensors (100% TensorRT-native):
      - hm_logits:  [B, C, H_b, W_b]
      - reg_xy:     [B, C*2, H_b, W_b]
      - reg_z:      [B, C*1, H_b, W_b]
      - reg_dim:    [B, C*3, H_b, W_b]
      - reg_rot:    [B, C*2, H_b, W_b]
      - iou_logits: [B, C*1, H_b, W_b]
      - log_sigma:  [B, C*4, H_b, W_b]
    """

    def __init__(
        self,
        in_ch: int = 128,
        num_classes: int = 3,
        predict_log_sigma: bool = True,
        log_sigma_clamp: tuple[float, float] = (-4.0, 2.5),
        detach_sigma_branch: bool = False,
        xy_overshoot: float = 0.0,
        class_dim_priors: list[tuple[float, float, float]] | None = None,
        class_z_priors: list[float] | None = None,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.predict_log_sigma = bool(predict_log_sigma)
        self.log_sigma_min, self.log_sigma_max = float(log_sigma_clamp[0]), float(log_sigma_clamp[1])
        self.detach_sigma_branch = bool(detach_sigma_branch)
        self.xy_overshoot = float(xy_overshoot)
        self.is_separate_head = True
        self.head_drop = nn.Dropout2d(float(head_dropout)) if float(head_dropout) > 0.0 else nn.Identity()

        self.branches = nn.ModuleList()
        for c in range(self.num_classes):
            br = nn.ModuleDict(
                {
                    "shared": ConvBNAct(in_ch, in_ch, k=3, s=1, p=1),
                    "hm": nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 1, 1)),
                    "reg_xy": nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 2, 1)),
                    "reg_z": nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 1, 1)),
                    "reg_dim": nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 3, 1)),
                    "reg_rot": nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 2, 1)),
                    "iou": nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 1, 1)),
                }
            )
            nn.init.constant_(br["hm"][-1].bias, -2.19)
            if class_dim_priors is not None and c < len(class_dim_priors):
                lp, wp, hp = class_dim_priors[c]
                with torch.no_grad():
                    br["reg_dim"][-1].bias.copy_(
                        torch.tensor([math.log(max(lp, 0.2)), math.log(max(wp, 0.2)), math.log(max(hp, 0.2))])
                    )
            if class_z_priors is not None and c < len(class_z_priors):
                nn.init.constant_(br["reg_z"][-1].bias, float(class_z_priors[c]))
            if self.predict_log_sigma:
                br["sigma"] = nn.Sequential(ConvBNAct(in_ch, 64, 3, 1, 1), nn.Conv2d(64, 4, 1))
                nn.init.constant_(br["sigma"][-1].bias, -1.05)
            self.branches.append(br)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        hms, xys, zs, dims, rots, ious, sigs = [], [], [], [], [], [], []
        for br in self.branches:
            feat = self.head_drop(br["shared"](x))
            hms.append(br["hm"](feat))
            xy_sig = torch.sigmoid(br["reg_xy"](feat))
            if self.xy_overshoot > 0.0:
                xy_sig = (1.0 + 2.0 * self.xy_overshoot) * xy_sig - self.xy_overshoot
            xys.append(xy_sig)
            zs.append(br["reg_z"](feat))
            dims.append(br["reg_dim"](feat).clamp(-2.5, 3.5))
            rots.append(br["reg_rot"](feat))
            ious.append(br["iou"](feat))
            if self.predict_log_sigma:
                s_in = feat.detach() if self.detach_sigma_branch else feat
                sigs.append(br["sigma"](s_in).clamp(self.log_sigma_min, self.log_sigma_max))
            else:
                sigs.append(feat.new_full((feat.shape[0], 4, feat.shape[2], feat.shape[3]), -1.0))
        return {
            "hm_logits": torch.cat(hms, dim=1),
            "reg_xy": torch.cat(xys, dim=1),
            "reg_z": torch.cat(zs, dim=1),
            "reg_dim": torch.cat(dims, dim=1),
            "reg_rot": torch.cat(rots, dim=1),
            "iou_logits": torch.cat(ious, dim=1),
            "log_sigma": torch.cat(sigs, dim=1),
        }


class PointPillarsAnchorHead(nn.Module):
    """Lightweight anchor-style head (2 yaw orientations per class) outputting the same dict interface as CenterHead."""

    def __init__(self, in_ch: int = 128, num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.conv = ConvBNAct(in_ch, in_ch, k=3, s=1, p=1)
        self.cls_conv = nn.Conv2d(in_ch, num_classes, 1)
        nn.init.constant_(self.cls_conv.bias, -2.19)
        self.box_conv = nn.Conv2d(in_ch, 8, 1)  # xy, z, log_lwh, sin, cos
        self.iou_conv = nn.Conv2d(in_ch, 1, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.conv(x)
        box = self.box_conv(h)
        return {
            "hm_logits": self.cls_conv(h),
            "reg_xy": torch.sigmoid(box[:, 0:2]),
            "reg_z": box[:, 2:3],
            "reg_dim": box[:, 3:6].clamp(-2.5, 3.5),
            "reg_rot": box[:, 6:8],
            "iou_logits": self.iou_conv(h),
            "log_sigma": h.new_full((h.shape[0], 4, h.shape[2], h.shape[3]), -1.0),
        }


def _draw_gaussian_2d(heatmap: np.ndarray, cx: int, cy: int, radius: int) -> None:
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    ys = np.arange(-radius, radius + 1, dtype=np.float32)[:, None]
    g = np.exp(-(xs * xs + ys * ys) / max(2.0 * sigma * sigma, 1e-6))

    h, w = heatmap.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)
    if left + right <= 0 or top + bottom <= 0:
        return
    sub_hm = heatmap[cy - top : cy + bottom, cx - left : cx + right]
    sub_g = g[radius - top : radius + bottom, radius - left : radius + right]
    np.maximum(sub_hm, sub_g, out=sub_hm)


def _gaussian_radius_centerpoint(det_size: tuple[float, float], min_overlap: float = 0.7) -> int:
    height, width = det_size
    a1 = 1.0
    b1 = height + width
    c1 = width * height * (1.0 - min_overlap) / (1.0 + min_overlap)
    sq1 = math.sqrt(max(b1 * b1 - 4.0 * a1 * c1, 0.0))
    r1 = (b1 + sq1) / 2.0

    a2 = 4.0
    b2 = 2.0 * (height + width)
    c2 = (1.0 - min_overlap) * width * height
    sq2 = math.sqrt(max(b2 * b2 - 4.0 * a2 * c2, 0.0))
    r2 = (b2 + sq2) / 2.0

    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (height + width)
    c3 = (min_overlap - 1.0) * width * height
    sq3 = math.sqrt(max(b3 * b3 - 4.0 * a3 * c3, 0.0))
    r3 = (b3 + sq3) / (2.0 * max(a3, 1e-6))
    return max(1, int(min(r1, r2, r3)))


def build_center_targets(
    gt_boxes_list: list[torch.Tensor],
    gt_labels_list: list[torch.Tensor],
    num_classes: int,
    bev_hw: tuple[int, int],
    pc_range: tuple[float, ...],
    device: torch.device,
    use_tight_radius: bool = False,
    hm_min_overlap: float = 0.7,
    hm_max_radius: int = 6,
) -> dict[str, torch.Tensor]:
    """Generate CenterNet Gaussian heatmaps and positive sparse targets on BEV grid."""
    bsz = len(gt_boxes_list)
    hb, wb = bev_hw
    x_min, y_min, _, x_max, y_max, _ = pc_range
    cell_x = (x_max - x_min) / wb
    cell_y = (y_max - y_min) / hb

    hm_np = np.zeros((bsz, num_classes, hb, wb), dtype=np.float32)
    pos_b, pos_c, pos_y, pos_x = [], [], [], []
    tgt_xy, tgt_z, tgt_dim, tgt_rot, tgt_center_m = [], [], [], [], []

    for b in range(bsz):
        boxes = gt_boxes_list[b].detach().cpu().numpy()
        labels = gt_labels_list[b].detach().cpu().numpy()
        for m in range(boxes.shape[0]):
            cid = int(labels[m])
            if cid < 0 or cid >= num_classes:
                continue
            x, y, z, l, w, h, th = boxes[m]
            fx = (x - x_min) / cell_x
            fy = (y - y_min) / cell_y
            ix = int(math.floor(fx))
            iy = int(math.floor(fy))
            if ix < 0 or ix >= wb or iy < 0 or iy >= hb:
                continue
            if use_tight_radius:
                rad = _gaussian_radius_centerpoint(
                    (max(l / cell_x, 1.0), max(w / cell_y, 1.0)),
                    min_overlap=float(hm_min_overlap),
                )
                # Keep tight r=1 ONLY for compact VRUs (Pedestrian, l < 1.2m); keep r>=2 for longer targets (Cyclist/Car)
                if l >= 1.2:
                    rad = max(rad, 2)
            else:
                rad = max(2, int(round(min(l / cell_x, w / cell_y) * 0.5)))
            _draw_gaussian_2d(hm_np[b, cid], ix, iy, min(rad, int(hm_max_radius)))
            pos_b.append(b)
            pos_c.append(cid)
            pos_y.append(iy)
            pos_x.append(ix)
            tgt_xy.append([fx - ix, fy - iy])
            tgt_z.append([z])
            tgt_dim.append([math.log(max(l, 0.2)), math.log(max(w, 0.2)), math.log(max(h, 0.2))])
            tgt_rot.append([math.sin(th), math.cos(th)])
            tgt_center_m.append([x, y, z, th])

    return {
        "heatmap": torch.from_numpy(hm_np).to(device),
        "pos_b": torch.tensor(pos_b, dtype=torch.long, device=device),
        "pos_c": torch.tensor(pos_c, dtype=torch.long, device=device),
        "pos_y": torch.tensor(pos_y, dtype=torch.long, device=device),
        "pos_x": torch.tensor(pos_x, dtype=torch.long, device=device),
        "tgt_xy": torch.tensor(tgt_xy, dtype=torch.float32, device=device).reshape(-1, 2),
        "tgt_z": torch.tensor(tgt_z, dtype=torch.float32, device=device).reshape(-1, 1),
        "tgt_dim": torch.tensor(tgt_dim, dtype=torch.float32, device=device).reshape(-1, 3),
        "tgt_rot": torch.tensor(tgt_rot, dtype=torch.float32, device=device).reshape(-1, 2),
        "tgt_center_m": torch.tensor(tgt_center_m, dtype=torch.float32, device=device).reshape(-1, 4),
        "cell_xy": torch.tensor([cell_x, cell_y], dtype=torch.float32, device=device),
    }


def modified_focal_loss(hm_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = torch.sigmoid(hm_logits).clamp(1e-4, 1.0 - 1e-4)
    pos_mask = target.eq(1.0).float()
    neg_mask = target.lt(1.0).float()
    neg_weights = torch.pow(1.0 - target, 4.0)

    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, 2.0) * pos_mask
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, 2.0) * neg_weights * neg_mask
    num_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def compute_confrad4d_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, Any],
    pc_range: tuple[float, ...],
    num_classes: int,
    loss_weights: dict[str, float],
    use_het_loss: bool = True,
    use_camera_losses: bool = True,
) -> dict[str, torch.Tensor]:
    """Unified multi-task loss: Focal + Box L1 + Axis-IoU + Laplace Heteroscedastic NLL + Radar Depth + Gate Reg."""
    hm_logits = outputs["hm_logits"]
    hb, wb = hm_logits.shape[2], hm_logits.shape[3]
    device = hm_logits.device

    use_tight_radius = bool(loss_weights.get("use_tight_radius", False))
    hm_min_overlap = float(loss_weights.get("hm_min_overlap", 0.7))
    hm_max_radius = int(loss_weights.get("hm_max_radius", 6))
    targets = build_center_targets(
        batch["gt_boxes"],
        batch["gt_labels"],
        num_classes,
        (hb, wb),
        pc_range,
        device,
        use_tight_radius=use_tight_radius,
        hm_min_overlap=hm_min_overlap,
        hm_max_radius=hm_max_radius,
    )
    loss_hm = modified_focal_loss(hm_logits.float(), targets["heatmap"].float())

    bsz = hm_logits.shape[0]
    is_sep = (outputs["reg_z"].shape[1] == num_classes) and (num_classes > 1)
    n_pos = targets["pos_b"].numel()
    zero = hm_logits.new_tensor(0.0, dtype=torch.float32)

    if n_pos > 0:
        pb, pc, py, px = targets["pos_b"], targets["pos_c"], targets["pos_y"], targets["pos_x"]
        if is_sep:
            pred_xy = outputs["reg_xy"].view(bsz, num_classes, 2, hb, wb)[pb, pc, :, py, px].float()
            pred_z = outputs["reg_z"].view(bsz, num_classes, 1, hb, wb)[pb, pc, :, py, px].float()
            pred_dim = outputs["reg_dim"].view(bsz, num_classes, 3, hb, wb)[pb, pc, :, py, px].float()
            pred_rot = outputs["reg_rot"].view(bsz, num_classes, 2, hb, wb)[pb, pc, :, py, px].float()
            pred_iou_logit = outputs["iou_logits"].view(bsz, num_classes, hb, wb)[pb, pc, py, px].float()
            pred_log_sigma = outputs["log_sigma"].view(bsz, num_classes, 4, hb, wb)[pb, pc, :, py, px].float()
        else:
            pred_xy = outputs["reg_xy"][pb, :, py, px].float()
            pred_z = outputs["reg_z"][pb, :, py, px].float()
            pred_dim = outputs["reg_dim"][pb, :, py, px].float()
            pred_rot = outputs["reg_rot"][pb, :, py, px].float()
            pred_iou_logit = outputs["iou_logits"][pb, 0, py, px].float()
            pred_log_sigma = outputs["log_sigma"][pb, :, py, px].float()

        z_boost = float(loss_weights.get("z_boost", 1.0))
        dim_boost = float(loss_weights.get("dim_boost", 1.0))
        loss_reg = (
            F.l1_loss(pred_xy, targets["tgt_xy"])
            + z_boost * F.l1_loss(pred_z, targets["tgt_z"])
            + dim_boost * F.l1_loss(pred_dim, targets["tgt_dim"])
            + F.l1_loss(pred_rot, targets["tgt_rot"])
        )

        # Differentiable 3D axis-aligned IoU proxy & IoU-awareness supervision
        cell_x, cell_y = targets["cell_xy"][0], targets["cell_xy"][1]
        err_x = (pred_xy[:, 0] - targets["tgt_xy"][:, 0]) * cell_x
        err_y = (pred_xy[:, 1] - targets["tgt_xy"][:, 1]) * cell_y
        err_z = pred_z[:, 0] - targets["tgt_z"][:, 0]

        pl, pw, ph = pred_dim[:, 0].exp(), pred_dim[:, 1].exp(), pred_dim[:, 2].exp()
        tl, tw, th_dim = targets["tgt_dim"][:, 0].exp(), targets["tgt_dim"][:, 1].exp(), targets["tgt_dim"][:, 2].exp()

        ix = (torch.minimum(pl, tl) - err_x.abs()).clamp(min=0.0)
        iy = (torch.minimum(pw, tw) - err_y.abs()).clamp(min=0.0)
        iz = (torch.minimum(ph, th_dim) - err_z.abs()).clamp(min=0.0)
        inter = ix * iy * iz
        union = (pl * pw * ph + tl * tw * th_dim - inter).clamp(min=1e-4)
        iou_3d_proxy = (inter / union).clamp(0.0, 1.0)
        loss_iou = (1.0 - iou_3d_proxy).mean() + F.binary_cross_entropy_with_logits(
            pred_iou_logit, iou_3d_proxy.detach()
        )

        # Laplace Heteroscedastic NLL in physical units (meters / radians)
        # Note: When detach_sigma_branch=True, ALSO detach phys_errs so 1/sigma NEVER perturbs box/yaw regression!
        if use_het_loss:
            pred_th = torch.atan2(pred_rot[:, 0], pred_rot[:, 1] + 1e-6)
            tgt_th = targets["tgt_center_m"][:, 3]
            err_th = torch.atan2(torch.sin(pred_th - tgt_th), torch.cos(pred_th - tgt_th))
            phys_errs = torch.stack([err_x.abs(), err_y.abs(), err_z.abs(), err_th.abs()], dim=-1)
            if self_detach_errs := bool(loss_weights.get("detach_het_errors", True)):
                phys_errs = phys_errs.detach()
            sigma = torch.exp(pred_log_sigma).clamp(min=0.05, max=12.0)
            loss_het = (phys_errs / (sigma + 1e-4) + torch.log(sigma + 1e-4)).mean()
        else:
            loss_het = zero
    else:
        loss_reg = zero
        loss_iou = zero
        loss_het = zero

    # Radar-anchored sparse visual depth loss (zero LiDAR!)
    # Supports both scalar SmoothL1 and categorical D-bin Softmax Cross-Entropy (eliminates foreground/wall depth blur!)
    if use_camera_losses and "pred_depth" in outputs:
        pred_d = outputs["pred_depth"].float()
        tgt_d = batch["depth_map"].to(device=device, dtype=torch.float32)
        d_mask = batch["depth_mask"].to(device=device, dtype=torch.float32)
        if pred_d.shape[2:] != tgt_d.shape[2:]:
            pred_d = F.interpolate(pred_d, size=tgt_d.shape[2:], mode="bilinear", align_corners=False)
        n_valid = d_mask.sum().clamp(min=1.0)
        loss_depth_l1 = (F.smooth_l1_loss(pred_d, tgt_d, reduction="none") * d_mask).sum() / n_valid
        if "depth_logits" in outputs and outputs["depth_logits"] is not None:
            d_logits = outputs["depth_logits"].float()
            d_bins = d_logits.shape[1]
            if d_logits.shape[2:] != tgt_d.shape[2:]:
                d_logits = F.interpolate(d_logits, size=tgt_d.shape[2:], mode="bilinear", align_corners=False)
            d_max = float(pc_range[3])
            tgt_bin = ((tgt_d[:, 0] - 2.0) / max(d_max - 2.0, 1.0) * (d_bins - 1)).round().clamp(0, d_bins - 1).long()
            ce_map = F.cross_entropy(d_logits, tgt_bin, reduction="none")
            loss_depth_ce = (ce_map * d_mask[:, 0]).sum() / n_valid
            loss_depth = 0.5 * loss_depth_l1 + 1.5 * loss_depth_ce
        else:
            loss_depth = loss_depth_l1
    else:
        loss_depth = zero

    # Gentle symmetric gate regularization: pull g_c down on degraded frames, preserve camera share on clean frames
    if use_camera_losses and "g_c" in outputs:
        cam_deg = batch["cam_degraded"].to(device=device, dtype=torch.float32)  # [B] in [0, 1]
        mean_gc_per_img = outputs["g_c"].float().mean(dim=(1, 2, 3))  # [B]
        deg_mask = (cam_deg > 0).float()
        if deg_mask.sum() > 0:
            target_gc_cap = (1.0 - cam_deg).clamp(min=0.05)
            excess = F.relu(mean_gc_per_img - target_gc_cap)
            loss_gate_deg = (excess * deg_mask).sum() / deg_mask.sum().clamp(min=1.0)
        else:
            loss_gate_deg = zero
        # Mild anti-collapse floor on clean frames only (prevents global bias suppressing camera on Normal/day)
        clean_mask = (cam_deg <= 0.0).float()
        clean_floor = float(loss_weights.get("gate_clean_floor", 0.35))
        if clean_mask.sum() > 0 and clean_floor > 0.0:
            clean_under = F.relu(clean_floor - mean_gc_per_img)
            loss_gate_clean = (clean_under * clean_mask).sum() / clean_mask.sum().clamp(min=1.0)
        else:
            loss_gate_clean = zero
        loss_gate = loss_gate_deg + 0.5 * loss_gate_clean
    else:
        loss_gate = zero

        # Training-only 2D foreground semantic mask supervision (zero LiDAR, zero inference overhead)
    if use_camera_losses and "aux_fg_logits" in outputs and outputs["aux_fg_logits"] is not None and "aux_fg_mask" in batch:
        fg_logits = outputs["aux_fg_logits"].float()
        fg_tgt = batch["aux_fg_mask"].to(device=device, dtype=torch.float32)
        if fg_logits.shape[2:] != fg_tgt.shape[2:]:
            fg_tgt = F.interpolate(fg_tgt, size=fg_logits.shape[2:], mode="nearest")
        clean_fg = (batch["cam_degraded"].to(device=device, dtype=torch.float32) < 0.5).float()
        n_clean_fg = clean_fg.sum().clamp(min=1.0)
        if clean_fg.sum() > 0:
            bce = F.binary_cross_entropy_with_logits(fg_logits, fg_tgt, reduction="none")
            pt = torch.exp(-bce)
            focal_per = (((1.0 - pt) ** 2.0) * bce).mean(dim=(1, 2, 3)) * 4.0
            focal = (focal_per * clean_fg).sum() / n_clean_fg
            probs = torch.sigmoid(fg_logits)
            inter_d = (probs * fg_tgt).sum(dim=(2, 3))
            union_d = probs.sum(dim=(2, 3)) + fg_tgt.sum(dim=(2, 3))
            has_pos = (fg_tgt.sum(dim=(2, 3)) > 0.5).float() * clean_fg.unsqueeze(1)
            dice = (1.0 - (2.0 * inter_d + 1.0) / (union_d + 1.0)) * has_pos
            loss_aux_2d = focal + dice.sum() / has_pos.sum().clamp(min=1.0)
        else:
            loss_aux_2d = zero
    else:
        loss_aux_2d = zero

    total = (
        loss_hm
        + loss_weights.get("lambda_reg", 2.0) * loss_reg
        + loss_weights.get("lambda_iou", 1.0) * loss_iou
        + loss_weights.get("lambda_het_laplace", 0.25) * loss_het
        + loss_weights.get("lambda_depth_rad", 0.20) * loss_depth
        + loss_weights.get("lambda_gate_reg", 0.10) * loss_gate
        + loss_weights.get("lambda_aux_2d", 0.50) * loss_aux_2d
    )
    return {
        "loss": total,
        "loss_hm": loss_hm.detach(),
        "loss_reg": loss_reg.detach(),
        "loss_iou": loss_iou.detach(),
        "loss_het": loss_het.detach(),
        "loss_depth": loss_depth.detach(),
        "loss_gate": loss_gate.detach(),
        "loss_aux_2d": loss_aux_2d.detach(),
    }


def _bev_box_iou_approx(b1: np.ndarray, b2: np.ndarray) -> float:
    """Fast axis-aligned-over-rotated-envelope BEV IoU for NMS (exact Shapely IoU is used in evaluation)."""
    dx = abs(b1[0] - b2[0])
    dy = abs(b1[1] - b2[1])
    r1x = 0.5 * (abs(b1[3] * math.cos(b1[6])) + abs(b1[4] * math.sin(b1[6])))
    r1y = 0.5 * (abs(b1[3] * math.sin(b1[6])) + abs(b1[4] * math.cos(b1[6])))
    r2x = 0.5 * (abs(b2[3] * math.cos(b2[6])) + abs(b2[4] * math.sin(b2[6])))
    r2y = 0.5 * (abs(b2[3] * math.sin(b2[6])) + abs(b2[4] * math.cos(b2[6])))
    ix = max(0.0, min(b1[0] + r1x, b2[0] + r2x) - max(b1[0] - r1x, b2[0] - r2x))
    iy = max(0.0, min(b1[1] + r1y, b2[1] + r2y) - max(b1[1] - r1y, b2[1] - r2y))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    union = max(4.0 * r1x * r1y + 4.0 * r2x * r2y - inter, 1e-6)
    return inter / union


def _bev_box_iou_rotated(b1: np.ndarray, b2: np.ndarray) -> float:
    """Fast exact rotated BEV IoU via Shapely after axis-aligned envelope reject (eliminates 45-deg over-suppression)."""
    if _bev_box_iou_approx(b1, b2) <= 0.0:
        return 0.0
    from shapely.geometry import Polygon

    def _poly(b: np.ndarray) -> Polygon:
        cx, cy, _, l, w, _, th = [float(v) for v in b]
        c, s = math.cos(th), math.sin(th)
        hl, hw = 0.5 * l, 0.5 * w
        pts = [(cx + c * dx - s * dy, cy + s * dx + c * dy) for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))]
        return Polygon(pts)

    p1, p2 = _poly(b1), _poly(b2)
    inter = p1.intersection(p2).area
    if inter <= 0.0:
        return 0.0
    union = max(p1.area + p2.area - inter, 1e-6)
    return float(inter / union)


@torch.no_grad()
def decode_center_predictions(
    outputs: dict[str, torch.Tensor],
    pc_range: tuple[float, ...],
    score_thresh: float = 0.05,
    topk: int = 150,
    nms_iou_thresh: float = 0.40,
    iou_score_alpha: float = 0.40,
    per_class_nms: dict[int, float] | None = None,
    use_rotated_nms: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Decode batched head outputs (both shared and SeparateCenterHead) into per-frame 3D boxes."""
    hm = torch.sigmoid(outputs["hm_logits"].float())
    # 3x3 local peak max-pooling
    hm_max = F.max_pool2d(hm, kernel_size=3, stride=1, padding=1)
    hm_peaks = hm * (hm == hm_max).float()

    iou_conf = torch.sigmoid(outputs["iou_logits"].float())  # [B, 1 or C, H, W]
    # Blend heatmap & IoU awareness score (standard CenterPoint / AFDetV2)
    a = float(iou_score_alpha)
    scores_map = torch.pow(hm_peaks, 1.0 - a) * torch.pow(iou_conf, a)

    bsz, num_cls, hb, wb = scores_map.shape
    is_sep = (outputs["reg_z"].shape[1] == num_cls) and (num_cls > 1)
    x_min, y_min, _, x_max, y_max, _ = pc_range
    cell_x = (x_max - x_min) / wb
    cell_y = (y_max - y_min) / hb

    reg_xy = outputs["reg_xy"].float()
    reg_z = outputs["reg_z"].float()
    reg_dim = outputs["reg_dim"].float().exp()
    reg_rot = outputs["reg_rot"].float()
    sigmas = outputs["log_sigma"].float().exp()
    iou_fn = _bev_box_iou_rotated if use_rotated_nms else _bev_box_iou_approx

    results = []
    for b in range(bsz):
        flat = scores_map[b].view(-1)
        k = min(topk, flat.numel())
        top_scores, top_inds = torch.topk(flat, k)
        keep_mask = top_scores >= score_thresh
        top_scores = top_scores[keep_mask]
        top_inds = top_inds[keep_mask]

        if top_scores.numel() == 0:
            results.append(
                {
                    "boxes": np.zeros((0, 7), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                    "labels": np.zeros((0,), dtype=np.int64),
                    "sigmas": np.zeros((0, 4), dtype=np.float32),
                }
            )
            continue

        cls_t = top_inds // (hb * wb)
        cls_ids = cls_t.cpu().numpy()
        rem = top_inds % (hb * wb)
        iy = rem // wb
        ix = rem % wb

        if is_sep:
            dx = reg_xy.view(bsz, num_cls, 2, hb, wb)[b, cls_t, 0, iy, ix]
            dy = reg_xy.view(bsz, num_cls, 2, hb, wb)[b, cls_t, 1, iy, ix]
            cz = reg_z.view(bsz, num_cls, 1, hb, wb)[b, cls_t, 0, iy, ix]
            l = reg_dim.view(bsz, num_cls, 3, hb, wb)[b, cls_t, 0, iy, ix]
            w = reg_dim.view(bsz, num_cls, 3, hb, wb)[b, cls_t, 1, iy, ix]
            h = reg_dim.view(bsz, num_cls, 3, hb, wb)[b, cls_t, 2, iy, ix]
            s_rot = reg_rot.view(bsz, num_cls, 2, hb, wb)[b, cls_t, 0, iy, ix]
            c_rot = reg_rot.view(bsz, num_cls, 2, hb, wb)[b, cls_t, 1, iy, ix]
            sig_np = sigmas.view(bsz, num_cls, 4, hb, wb)[b, cls_t, :, iy, ix].cpu().numpy().astype(np.float32)
        else:
            dx = reg_xy[b, 0, iy, ix]
            dy = reg_xy[b, 1, iy, ix]
            cz = reg_z[b, 0, iy, ix]
            l = reg_dim[b, 0, iy, ix]
            w = reg_dim[b, 1, iy, ix]
            h = reg_dim[b, 2, iy, ix]
            s_rot = reg_rot[b, 0, iy, ix]
            c_rot = reg_rot[b, 1, iy, ix]
            sig_np = sigmas[b, :, iy, ix].transpose(0, 1).cpu().numpy().astype(np.float32)
        cx = x_min + (ix.float() + dx) * cell_x
        cy = y_min + (iy.float() + dy) * cell_y
        th = torch.atan2(s_rot, c_rot + 1e-6)
        boxes_np = torch.stack([cx, cy, cz, l, w, h, th], dim=-1).cpu().numpy().astype(np.float32)
        sc_np = top_scores.cpu().numpy().astype(np.float32)

        # Class-aware greedy BEV NMS
        kept = []
        for idx in range(len(sc_np)):
            ci = int(cls_ids[idx])
            thr = float(per_class_nms[ci]) if (per_class_nms is not None and ci in per_class_nms) else nms_iou_thresh
            suppressed = False
            for j in kept:
                if cls_ids[idx] == cls_ids[j] and iou_fn(boxes_np[idx], boxes_np[j]) > thr:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(idx)

        results.append(
            {
                "boxes": boxes_np[kept],
                "scores": sc_np[kept],
                "labels": cls_ids[kept].astype(np.int64),
                "sigmas": sig_np[kept],
            }
        )
    return results
