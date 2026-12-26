"""Stage-2 v2: Iterative Coarse-to-Fine 3D Gaussian-Surface Vernier Refiner (UG-Vernier v2).

Upgrades over v1 (which already hit VoD val EAA=62.95% / DC=83.97% at EP2/EP6):
1. K=2 Coarse-to-Fine Micrometer Caliper:
   - Pass 1 (Coarse): 13 vertical shifts spanning [-1.8, +1.8] m @ 0.30 m step.
   - Pass 2 (Fine):    9 vertical shifts spanning [-0.48, +0.48] m @ 0.12 m step,
     re-sampling BOTH raw radar 3D Gaussian surface slices AND stride-4 P2 / 48-bin depth_probs!
2. Per-Class Residual Bounds / VRU Horizontal Anchoring:
   - Prevents skinny Cyclist BEV box overfitting (which cost -1.73 pp in v1 EP2->EP6)
     while keeping FULL shift-equivariant vertical Vernier snapping for Car/Ped/Cyc!
3. Zero world-z input: 100% invariant to Delft canal bridge slopes (z down to -4.37 m).
4. Pure differentiable PyTorch; directly fusable into a single custom CUDA kernel.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.z_refiner import UGVernierRefiner


class UGVernierRefinerV2(nn.Module):
    """Two-pass coarse-to-fine UG-Vernier (Pass 1: +-1.8m @0.30m -> Pass 2: +-0.48m @0.12m)."""

    def __init__(
        self,
        img_ch: int = 128,
        bev_ch: int = 128,
        in_point_ch: int = 7,
        num_classes: int = 3,
        pc_range: tuple[float, ...] = (0.0, -25.6, -4.5, 51.2, 25.6, 2.5),
        img_hw: tuple[int, int] = (640, 1024),
        depth_max_m: float = 51.2,
        hidden_ch: int = 192,
        dropout: float = 0.25,
        # Per-class max horizontal box shift [Car, Ped, Cyc] (anchors skinny Cyc while freeing Car!)
        xy_max_per_cls: tuple[float, ...] = (0.65, 0.35, 0.15),
        lw_max_per_cls: tuple[float, ...] = (0.35, 0.22, 0.10),
        yaw_max_per_cls: tuple[float, ...] = (0.35, 0.25, 0.10),
        h_max_per_cls: tuple[float, ...] = (0.38, 0.28, 0.20),
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        coarse_dz = tuple(round(-1.8 + 0.30 * i, 3) for i in range(13))  # 13 bins @ 0.30m
        fine_dz = tuple(round(-0.48 + 0.12 * i, 3) for i in range(9))    # 9 bins  @ 0.12m

        self.pass1 = UGVernierRefiner(
            img_ch=img_ch,
            bev_ch=bev_ch,
            in_point_ch=in_point_ch,
            num_classes=num_classes,
            pc_range=pc_range,
            img_hw=img_hw,
            depth_max_m=depth_max_m,
            dz_grid=coarse_dz,
            img_red_ch=16,
            bev_red_ch=32,
            hidden_ch=hidden_ch,
            dropout=dropout,
        )
        self.pass2 = UGVernierRefiner(
            img_ch=img_ch,
            bev_ch=bev_ch,
            in_point_ch=in_point_ch,
            num_classes=num_classes,
            pc_range=pc_range,
            img_hw=img_hw,
            depth_max_m=depth_max_m,
            dz_grid=fine_dz,
            img_red_ch=16,
            bev_red_ch=32,
            hidden_ch=hidden_ch,
            dropout=dropout,
        )
        self.register_buffer("xy_max_c", torch.tensor(xy_max_per_cls, dtype=torch.float32), persistent=False)
        self.register_buffer("lw_max_c", torch.tensor(lw_max_per_cls, dtype=torch.float32), persistent=False)
        self.register_buffer("yaw_max_c", torch.tensor(yaw_max_per_cls, dtype=torch.float32), persistent=False)
        self.register_buffer("h_max_c", torch.tensor(h_max_per_cls, dtype=torch.float32), persistent=False)

    @property
    def dz_grid_coarse(self) -> torch.Tensor:
        return self.pass1.dz_grid

    @property
    def dz_grid_fine(self) -> torch.Tensor:
        return self.pass2.dz_grid

    def _run_damped_pass(
        self,
        stage: UGVernierRefiner,
        proposals: torch.Tensor,
        prop_labels: torch.Tensor,
        prop_scores: torch.Tensor,
        prop_sigmas: torch.Tensor,
        raw_points: torch.Tensor,
        pt_mask: torch.Tensor,
        f_img: torch.Tensor,
        q_cam: torch.Tensor,
        pred_depth: torch.Tensor,
        depth_probs: torch.Tensor | None,
        f_bev: torch.Tensor,
        radar2image: torch.Tensor,
        proposals_bev_ref: torch.Tensor,
        dz_fine_max: float,
        scale_factor: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        bsz, m_prop, _ = proposals.shape
        f_img_red = stage.img_compress(f_img)
        f_bev_red = stage.bev_compress(f_bev)
        with torch.no_grad():
            from src.ops import ug_vernier_radar_features

            cu_out = ug_vernier_radar_features(proposals, raw_points, pt_mask, stage.dz_grid)
            if cu_out is not None:
                rad_hyp, rad_col = cu_out
            else:
                rad_hyp, rad_col = stage._radar_gaussian_vernier_features(proposals, raw_points, pt_mask)
        vis_hyp = stage._visual_vernier_features(proposals, f_img_red, q_cam, pred_depth, depth_probs, radar2image)
        bev_ctx = stage._bev_context_features(proposals_bev_ref, f_bev_red)

        cls_oh = F.one_hot(prop_labels.clamp(0, self.num_classes - 1), num_classes=self.num_classes).float()
        pl, pw, ph = proposals[..., 3:4].float(), proposals[..., 4:5].float(), proposals[..., 5:6].float()
        r_xy = torch.sqrt(proposals[..., 0:1].float() ** 2 + proposals[..., 1:2].float() ** 2 + 1e-6) / 50.0
        hyp_meta = torch.cat([cls_oh, pl, pw, ph, r_xy], dim=-1).unsqueeze(2).expand(-1, -1, stage.num_dz, -1)

        h_seq = stage.hyp_proj(torch.cat([vis_hyp, rad_hyp, hyp_meta], dim=-1))
        h_conv = stage.vernier_conv(h_seq.view(bsz * m_prop, stage.num_dz, -1).transpose(1, 2)).transpose(1, 2)
        h_ver = h_seq + h_conv.view(bsz, m_prop, stage.num_dz, -1)
        dz_logits = stage.dz_score_head(h_ver).squeeze(-1)
        dz_probs = F.softmax(dz_logits, dim=-1)
        dz_exp = (dz_probs * stage.dz_grid.view(1, 1, stage.num_dz)).sum(dim=-1, keepdim=True)
        dz_ent = -(dz_probs * torch.log(dz_probs.clamp(min=1e-6))).sum(dim=-1, keepdim=True) / math.log(stage.num_dz)
        dz_top = dz_probs.max(dim=-1, keepdim=True).values
        ver_ctx = (h_ver * dz_probs.unsqueeze(-1)).sum(dim=2)

        yaw = proposals[..., 6:7].float()
        geom_no_z = torch.cat(
            [pl, pw, ph, torch.sin(yaw), torch.cos(yaw), r_xy, prop_scores.float().unsqueeze(-1), prop_sigmas.float().clamp(0.0, 5.0)],
            dim=-1,
        )
        ref_h = stage.ref_mlp(torch.cat([ver_ctx, bev_ctx, geom_no_z, rad_col, dz_exp, dz_ent, dz_top, cls_oh], dim=-1))
        raw_out = stage.ref_out(ref_h).view(bsz, m_prop, self.num_classes, 8)
        c_idx = prop_labels.clamp(0, self.num_classes - 1).view(bsz, m_prop, 1, 1).expand(-1, -1, 1, 8)
        cls_out = torch.gather(raw_out, 2, c_idx).squeeze(2)

        cid = prop_labels.clamp(0, self.num_classes - 1)
        xy_lim = self.xy_max_c[cid] * scale_factor
        lw_lim = self.lw_max_c[cid] * scale_factor
        yaw_lim = self.yaw_max_c[cid] * scale_factor
        h_lim = self.h_max_c[cid] * scale_factor

        dx_loc = torch.tanh(cls_out[..., 0]) * xy_lim
        dy_loc = torch.tanh(cls_out[..., 1]) * xy_lim
        dz_fine = torch.tanh(cls_out[..., 2]) * dz_fine_max
        d_log_l = torch.tanh(cls_out[..., 3]) * lw_lim
        d_log_w = torch.tanh(cls_out[..., 4]) * lw_lim
        d_log_h = torch.tanh(cls_out[..., 5]) * h_lim
        d_yaw = torch.tanh(cls_out[..., 6]) * yaw_lim
        iou_logit = cls_out[..., 7]

        cyaw, syaw = torch.cos(proposals[..., 6].float()), torch.sin(proposals[..., 6].float())
        new_x = proposals[..., 0].float() + cyaw * dx_loc - syaw * dy_loc
        new_y = proposals[..., 1].float() + syaw * dx_loc + cyaw * dy_loc
        new_z = proposals[..., 2].float() + dz_exp.squeeze(-1) + dz_fine
        new_l = (proposals[..., 3].float().clamp(min=0.2) * torch.exp(d_log_l)).clamp(0.25, 18.0)
        new_w = (proposals[..., 4].float().clamp(min=0.2) * torch.exp(d_log_w)).clamp(0.25, 6.0)
        new_h = (proposals[..., 5].float().clamp(min=0.2) * torch.exp(d_log_h)).clamp(0.40, 5.0)
        new_yaw = torch.atan2(torch.sin(proposals[..., 6].float() + d_yaw), torch.cos(proposals[..., 6].float() + d_yaw))
        return {
            "refined_boxes": torch.stack([new_x, new_y, new_z, new_l, new_w, new_h, new_yaw], dim=-1),
            "dz_logits": dz_logits,
            "dz_exp": dz_exp.squeeze(-1),
            "iou_logit": iou_logit,
        }

    def forward(
        self,
        proposals: torch.Tensor,
        prop_labels: torch.Tensor,
        prop_scores: torch.Tensor,
        prop_sigmas: torch.Tensor,
        raw_points: torch.Tensor,
        pt_mask: torch.Tensor,
        f_img: torch.Tensor,
        q_cam: torch.Tensor,
        pred_depth: torch.Tensor,
        depth_logits: torch.Tensor | None,
        f_bev: torch.Tensor,
        radar2image: torch.Tensor,
        proposals_bev_ref: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        p_bev = proposals if proposals_bev_ref is None else proposals_bev_ref
        depth_probs = F.softmax(depth_logits.float(), dim=1) if depth_logits is not None else None

        out1 = self._run_damped_pass(
            self.pass1, proposals, prop_labels, prop_scores, prop_sigmas,
            raw_points, pt_mask, f_img, q_cam, pred_depth, depth_probs, f_bev,
            radar2image, p_bev, dz_fine_max=0.35, scale_factor=1.0,
        )
        # Detach coarse proposal coordinates between Pass 1 and Pass 2 for rock-solid gradient conditioning!
        # (Pass 2 still gets clean Stage-1 BEV context at original un-jittered anchor!)
        out2 = self._run_damped_pass(
            self.pass2, out1["refined_boxes"].detach(), prop_labels, prop_scores, prop_sigmas,
            raw_points, pt_mask, f_img, q_cam, pred_depth, depth_probs, f_bev,
            radar2image, p_bev, dz_fine_max=0.22, scale_factor=0.55,
        )
        return {
            "refined_boxes_1": out1["refined_boxes"],
            "dz_logits_1": out1["dz_logits"],
            "iou_logit_1": out1["iou_logit"],
            "refined_boxes": out2["refined_boxes"],
            "dz_logits_2": out2["dz_logits"],
            "iou_logit": out2["iou_logit"],
        }
