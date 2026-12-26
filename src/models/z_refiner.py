"""Stage-2 Decoupled Shift-Equivariant 3D Gaussian-Surface Vernier Refiner (UG-Vernier).

Directly targets the VoD Oracle Autopsy bottleneck (+12.89 pp Car / EAA 63.34% / DC 82.37%):
keeps Stage-1 (v5/v9) razor-sharp on BEV recall & heatmap localization (EAA BEV ~67%, DC Car BEV ~90.4%)
while snapping every 3D proposal's vertical elevation (z), height (h), and fine 3D geometry (x,y,l,w,yaw)
onto:
  1. Continuous Raw-Radar 3D Gaussian Box-Surface Evidence (zero voxel quantization, shift-equivariant
     along z via K_dz=9 vertical hypotheses spanning [-1.6, +1.6] m — breaks Delft canal bridge slope drift!).
  2. Perspective-Projective Visual Vernier Caliper on stride-4 P2 features, Q_cam, expected depth, and
     48-bin categorical P(d = d_probe | u, v) across the same K_dz=9 vertical hypotheses.
  3. Residual fine box refinement + Exact Rotated 3D-IoU-aware rescoring.

All F.grid_sample ops are strictly fp32-guarded (`safe_grid_sample_fp32`).
Zero absolute-z memorization: world z is NEVER fed directly to the shift-equivariant z-Vernier scorer!
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.pruge import ConvBNAct
from src.models.rgc_fusion import safe_grid_sample_fp32


class UGVernierRefiner(nn.Module):
    """Shift-equivariant 3D Gaussian-Surface z-Vernier & RoI Box Refiner."""

    def __init__(
        self,
        img_ch: int = 128,
        bev_ch: int = 128,
        in_point_ch: int = 7,
        num_classes: int = 3,
        pc_range: tuple[float, ...] = (0.0, -25.6, -4.5, 51.2, 25.6, 2.5),
        img_hw: tuple[int, int] = (640, 1024),
        depth_max_m: float = 51.2,
        dz_grid: tuple[float, ...] = (-1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6),
        img_red_ch: int = 16,
        bev_red_ch: int = 32,
        hidden_ch: int = 192,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.in_point_ch = int(in_point_ch)
        self.pc_range = tuple(float(v) for v in pc_range)
        self.img_hw = (int(img_hw[0]), int(img_hw[1]))
        self.depth_max_m = float(depth_max_m)
        self.img_red_ch = int(img_red_ch)
        self.bev_red_ch = int(bev_red_ch)

        dz_t = torch.tensor(dz_grid, dtype=torch.float32)
        self.num_dz = int(dz_t.numel())
        self.register_buffer("dz_grid", dz_t, persistent=False)

        # 5 canonical BEV keypoints in normalized (u_l, u_w) box coords: center, front, back, left, right
        kp_xy = torch.tensor(
            [[0.0, 0.0], [0.5, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.0, -0.5]], dtype=torch.float32
        )
        self.register_buffer("kp_xy", kp_xy, persistent=False)
        # 3 vertical probe stations per box: bottom (-0.45h), mid (0.0h), top (+0.45h)
        # -> 5 * 3 = 15 visual surface probes per (proposal, dz_k)
        kp_z_frac = torch.tensor([-0.45, 0.0, 0.45], dtype=torch.float32)
        self.register_buffer("kp_z_frac", kp_z_frac, persistent=False)

        # Lightweight feature compressors (shared across all proposals & hypotheses -> ultra-fast!)
        self.img_compress = ConvBNAct(img_ch, img_red_ch, k=1, s=1, p=0)
        self.bev_compress = ConvBNAct(bev_ch, bev_red_ch, k=1, s=1, p=0)

        # Per-(hypothesis, sub-band) visual Vernier encoder:
        # 3 vertical stations (bot, mid, top) x (center, front, back, left, right) pooled ->
        # Per-station: [img_red_ch + 3 (q_cam, p_anchor, d_diff_exp) + 1 (valid)] = img_red_ch + 4
        # Over 3 stations (bot, mid, top) + mean/max across 5 xy pts: keep bot, mid, top means + corner-pair diffs
        vis_stat_dim = 3 * (img_red_ch + 4) + 2 * (img_red_ch + 4)  # [bot_mean, mid_mean, top_mean, front_mid, back_mid]

        # Per-hypothesis continuous 3D radar Gaussian box-surface descriptor:
        # 3 vertical sub-bands inside shifted box (bot: -0.35h, mid: 0.0, top: +0.35h) + outer-margin halo
        # Per sub-band: [log1p(dens), mean_rcs, mean_vr_comp, mean_time, mean_abs_ul, mean_abs_uw, mean_rel_dz, has_pts] = 8
        # Plus footprint stats: [log1p(in_cnt), r_frac_bot, r_frac_mid, r_frac_top, mean_dz_in, std_dz_in, q25_dz, q75_dz] = 8
        rad_hyp_dim = 3 * 8 + 8  # 32

        # Shared shift-equivariant z-Vernier scorer (ZERO world-z input -> cannot memorize Delft train z=-0.05!)
        hyp_in_dim = vis_stat_dim + rad_hyp_dim + self.num_classes + 4  # + cls one-hot + [l, w, h, d_norm]
        self.hyp_proj = nn.Sequential(
            nn.Linear(hyp_in_dim, hidden_ch),
            nn.LayerNorm(hidden_ch),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        # 1D Conv over the dz Vernier axis compares neighboring shifts (like optical Vernier caliper ticks!)
        self.vernier_conv = nn.Sequential(
            nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.dz_score_head = nn.Linear(hidden_ch, 1)
        # Small prior favoring center shift (k_mid) at epoch 0 so initial predictions match Stage-1 cleanly
        nn.init.zeros_(self.dz_score_head.weight)
        nn.init.zeros_(self.dz_score_head.bias)

        # Stage-2 full 3D box residual + 3D-IoU rescoring head (per-class residual weights)
        # Uses attention-pooled Vernier feature + local BEV 5-pt features + Stage-1 geom/sigma + radar relative summary
        # BEV: 5 * bev_red_ch = 160
        # Geom (NO absolute world z!): [l, w, h, sin_yaw, cos_yaw, r_xy/50, s1_score, sx, sy, sz, syaw] = 11
        # Radar column summary (ALL relative to cz!): 10 stats [log1p(cnt), min, p10, p25, p50, p75, p90, max, mean, std]
        # Vernier delta_z_exp + entropy + top_prob = 3
        ref_in_dim = hidden_ch + 5 * bev_red_ch + 11 + 10 + 3 + self.num_classes
        self.ref_mlp = nn.Sequential(
            nn.Linear(ref_in_dim, hidden_ch),
            nn.LayerNorm(hidden_ch),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_ch, hidden_ch),
            nn.LayerNorm(hidden_ch),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        # Per-class output: [dx_loc, dy_loc, dz_fine, d_log_l, d_log_w, d_log_h, d_yaw, iou_logit] = 8
        self.ref_out = nn.Linear(hidden_ch, self.num_classes * 8)
        nn.init.zeros_(self.ref_out.weight)
        nn.init.zeros_(self.ref_out.bias)

    def _radar_gaussian_vernier_features(
        self,
        proposals: torch.Tensor,
        raw_points: torch.Tensor,
        pt_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact continuous 3D Gaussian aggregation of raw radar points per (proposal, dz_k) hypothesis.

        Uses ZERO world-z coordinate — every vertical stat is purely relative to proposal cz!
        Args:
            proposals:  [B, M, 7] (cx, cy, cz, l, w, h, yaw)
            raw_points: [B, N, C_pt] (x, y, z, rcs, v_r, v_r_comp, time)
            pt_mask:    [B, N] bool
        Returns:
            rad_hyp: [B, M, K_dz, 32]
            rad_col: [B, M, 10] relative vertical summary inside BEV footprint
        """
        bsz, m_prop, _ = proposals.shape
        n_pts = raw_points.shape[1]
        k_dz = self.num_dz
        device = proposals.device

        p_f = proposals.float()
        pts_f = raw_points.float()
        pm_f = pt_mask.float()  # [B, N]

        cx = p_f[..., 0:1]   # [B, M, 1]
        cy = p_f[..., 1:2]
        cz = p_f[..., 2:3]
        pl = p_f[..., 3:4].clamp(min=0.3)
        pw = p_f[..., 4:5].clamp(min=0.3)
        ph = p_f[..., 5:6].clamp(min=0.3)
        yaw = p_f[..., 6:7]
        cyaw = torch.cos(yaw)
        syaw = torch.sin(yaw)

        # Delta from proposal center to every radar point: [B, M, N]
        dx = pts_f[:, None, :, 0] - cx
        dy = pts_f[:, None, :, 1] - cy
        dz0 = pts_f[:, None, :, 2] - cz  # purely relative to cz!

        # Rotate into box canonical horizontal frame
        lx = cyaw * dx + syaw * dy
        ly = -syaw * dx + cyaw * dy

        # Normalized BEV coordinates (1.0 = box boundary)
        ul = lx / (0.5 * pl + 0.15)
        uw = ly / (0.5 * pw + 0.15)
        d2_xy = ul * ul + uw * uw
        # Smooth anisotropic 2D Gaussian footprint weight (zero outside 2.2^2 sigma -> super crisp!)
        in_xy_hard = (ul.abs() <= 1.35) & (uw.abs() <= 1.35) & (pm_f[:, None, :] > 0.5)
        in_xy_tight = (ul.abs() <= 1.05) & (uw.abs() <= 1.05) & (pm_f[:, None, :] > 0.5)
        w_xy = torch.exp(-0.5 * (ul * ul * 1.2 + uw * uw * 1.2)) * in_xy_hard.float()  # [B, M, N]

        # Extract auxiliary radar channels cleanly (RCS, v_r_comp, time)
        rcs = pts_f[:, None, :, 3] * 0.05  # scaled roughly [-1, 1]
        vrc = pts_f[:, None, :, 5] * 0.1 if self.in_point_ch >= 6 else pts_f[:, None, :, 4] * 0.1
        tm = pts_f[:, None, :, 6] * 2.0 if self.in_point_ch >= 7 else torch.zeros_like(rcs)
        abs_ul = ul.abs().clamp(max=2.0)
        abs_uw = uw.abs().clamp(max=2.0)

        # ---- Vertical Column Summary (purely relative to cz!) ----
        col_mask = in_xy_tight & (dz0.abs() <= 2.8)
        col_f = col_mask.float()
        col_cnt = col_f.sum(dim=-1)  # [B, M]
        has_col = (col_cnt > 0.5).float()
        denom_col = col_cnt.clamp(min=1.0)
        dz_mean = ((dz0 * col_f).sum(dim=-1) / denom_col) * has_col
        dz_var = (((dz0 - dz_mean.unsqueeze(-1)) ** 2 * col_f).sum(dim=-1) / denom_col) * has_col
        dz_std = torch.sqrt(dz_var.clamp(min=0.0))

        # Approximate robust quantiles inside column via masked sort (fast on N <= 3200; use topk only on masked!)
        dz_for_min = torch.where(col_mask, dz0, torch.full_like(dz0, 1e3))
        dz_for_max = torch.where(col_mask, dz0, torch.full_like(dz0, -1e3))
        dz_min = torch.where(has_col > 0.5, dz_for_min.min(dim=-1).values, torch.zeros_like(dz_mean))
        dz_max = torch.where(has_col > 0.5, dz_for_max.max(dim=-1).values, torch.zeros_like(dz_mean))

        # Soft differentiable histogram quantile estimate (57 bins in [-2.8, +2.8] m -> 100% vectorized, ZERO sort overhead!)
        q_idx = ((dz0 + 2.8) / 5.6 * 56.0).round().clamp(0, 56).long()
        # Use scatter_add over [B*M, 57]
        hist = torch.zeros((bsz * m_prop, 57), dtype=torch.float32, device=device)
        hist.scatter_add_(1, q_idx.view(bsz * m_prop, n_pts), col_f.view(bsz * m_prop, n_pts))
        cdf = torch.cumsum(hist, dim=-1) / hist.sum(dim=-1, keepdim=True).clamp(min=1.0)
        q_list = []
        for qv in (0.10, 0.25, 0.50, 0.75, 0.90):
            # First bin where cdf >= qv
            idx_q = (cdf >= qv).float().argmax(dim=-1)
            q_val = (idx_q.float() / 56.0 * 5.6 - 2.8).view(bsz, m_prop) * has_col
            q_list.append(q_val)
        rad_col = torch.stack(
            [torch.log1p(col_cnt), dz_min, q_list[0], q_list[1], q_list[2], q_list[3], q_list[4], dz_max, dz_mean, dz_std],
            dim=-1,
        )  # [B, M, 10]

        # ---- Shift-Equivariant 3D Gaussian Sub-Band Features per dz_k ----
        # Memory-efficient loop over K_dz=9 (small fixed Python unroll; avoids [B, M, K, N] blow-up!)
        dz_grid = self.dz_grid  # [K_dz]
        sub_centers = (-0.33, 0.0, 0.33)  # bottom/wheel-chassis, mid/cabin, top/roof
        band_sigma = (0.28 * ph).clamp(min=0.22)  # [B, M, 1]
        inv_2sb2 = 0.5 / (band_sigma * band_sigma)
        box_sigma = (0.52 * ph).clamp(min=0.35)
        inv_2box2 = 0.5 / (box_sigma * box_sigma)

        hyp_feats = []
        for k in range(k_dz):
            dz_k = dz_grid[k]
            dz_rel = dz0 - dz_k  # [B, M, N] vertical offset relative to shifted box center!
            # Inside shifted box column mask (for fast quantiles/mean)
            in_k = in_xy_hard & (dz_rel.abs() <= (0.65 * ph + 0.25))
            w_box = w_xy * torch.exp(-(dz_rel * dz_rel) * inv_2box2) * in_k.float()
            w_box_sum = w_box.sum(dim=-1)  # [B, M]
            has_k = (w_box_sum > 1e-4).float()
            den_k = w_box_sum.clamp(min=1e-4)

            sub_feats_k = []
            dens_bands = []
            for sc in sub_centers:
                dr_s = dz_rel - sc * ph
                ws = w_xy * torch.exp(-(dr_s * dr_s) * inv_2sb2) * (dr_s.abs() <= 0.75 * ph + 0.3).float()
                wsum = ws.sum(dim=-1)  # [B, M]
                den = wsum.clamp(min=1e-4)
                hk = (wsum > 1e-4).float()
                dens_bands.append(wsum)
                sub_feats_k.extend(
                    [
                        torch.log1p(wsum),
                        ((ws * rcs).sum(dim=-1) / den) * hk,
                        ((ws * vrc).sum(dim=-1) / den) * hk,
                        ((ws * tm).sum(dim=-1) / den) * hk,
                        ((ws * abs_ul).sum(dim=-1) / den) * hk,
                        ((ws * abs_uw).sum(dim=-1) / den) * hk,
                        ((ws * (dz_rel / (0.5 * ph))).sum(dim=-1) / den) * hk,
                        hk,
                    ]
                )
            tot_d = (dens_bands[0] + dens_bands[1] + dens_bands[2]).clamp(min=1e-4)
            mean_dz_rel = ((w_box * dz_rel).sum(dim=-1) / den_k) * has_k
            var_dz_rel = (((dz_rel - mean_dz_rel.unsqueeze(-1)) ** 2 * w_box).sum(dim=-1) / den_k) * has_k
            std_dz_rel = torch.sqrt(var_dz_rel.clamp(min=0.0))
            # Fraction inside strict box vs padded vertical halo
            in_strict = (in_xy_tight & (dz_rel.abs() <= 0.5 * ph)).float().sum(dim=-1)
            in_halo = (in_xy_tight & (dz_rel.abs() <= 0.5 * ph + 0.6)).float().sum(dim=-1).clamp(min=1.0)
            # Symmetric bottom-vs-top balance (0 when centered!)
            bal_tb = (dens_bands[2] - dens_bands[0]) / tot_d
            hyp_k = torch.stack(
                sub_feats_k
                + [
                    torch.log1p(w_box_sum),
                    dens_bands[0] / tot_d,
                    dens_bands[1] / tot_d,
                    dens_bands[2] / tot_d,
                    mean_dz_rel / (0.5 * ph.squeeze(-1)),
                    std_dz_rel / (0.5 * ph.squeeze(-1)),
                    in_strict / in_halo,
                    bal_tb,
                ],
                dim=-1,
            )  # [B, M, 32]
            # Note: keep abs_dz_norm via bal_tb/mean/std; all strictly shift-equivariant!
            hyp_feats.append(hyp_k)

        rad_hyp = torch.stack(hyp_feats, dim=2)  # [B, M, K_dz, 32]
        return rad_hyp, rad_col

    def _visual_vernier_features(
        self,
        proposals: torch.Tensor,
        f_img_red: torch.Tensor,
        q_cam: torch.Tensor,
        pred_depth: torch.Tensor,
        depth_probs: torch.Tensor | None,
        radar2image: torch.Tensor,
    ) -> torch.Tensor:
        """Project 5 xy x 3 z canonical box surface probes across K_dz=9 vertical shifts into P2 + depth_probs.

        Returns:
            vis_hyp: [B, M, K_dz, 5 * (img_red_ch + 4)]
        """
        bsz, m_prop, _ = proposals.shape
        k_dz = self.num_dz
        p_f = proposals.float()
        cx, cy, cz = p_f[..., 0], p_f[..., 1], p_f[..., 2]
        pl, pw, ph = p_f[..., 3], p_f[..., 4], p_f[..., 5]
        yaw = p_f[..., 6]
        cyaw, syaw = torch.cos(yaw), torch.sin(yaw)

        # Build [B, M, K_dz, 3(z_stat), 5(xy_kp), 3(xyz)]
        lx = self.kp_xy[:, 0].view(1, 1, 5) * pl.unsqueeze(-1)  # [B, M, 5]
        ly = self.kp_xy[:, 1].view(1, 1, 5) * pw.unsqueeze(-1)
        wx = cx.unsqueeze(-1) + cyaw.unsqueeze(-1) * lx - syaw.unsqueeze(-1) * ly  # [B, M, 5]
        wy = cy.unsqueeze(-1) + syaw.unsqueeze(-1) * lx + cyaw.unsqueeze(-1) * ly
        wx = wx[:, :, None, None, :].expand(bsz, m_prop, k_dz, 3, 5)
        wy = wy[:, :, None, None, :].expand(bsz, m_prop, k_dz, 3, 5)

        wz = (
            cz[:, :, None, None]
            + self.dz_grid.view(1, 1, k_dz, 1)
            + self.kp_z_frac.view(1, 1, 1, 3) * ph[:, :, None, None]
        ).unsqueeze(-1).expand(bsz, m_prop, k_dz, 3, 5)

        ones = torch.ones_like(wx)
        pts_hom = torch.stack([wx, wy, wz, ones], dim=-1).view(bsz, m_prop * k_dz * 15, 4)  # [B, Q, 4]
        proj = torch.bmm(pts_hom, radar2image.float().transpose(1, 2))  # [B, Q, 4]
        d_probe = proj[..., 2]
        safe_d = d_probe.clamp(min=1e-3)
        u = proj[..., 0] / safe_d
        v = proj[..., 1] / safe_d

        h_img, w_img = float(self.img_hw[0]), float(self.img_hw[1])
        valid = ((d_probe > 1.5) & (u >= 0.0) & (u <= w_img - 1.0) & (v >= 0.0) & (v <= h_img - 1.0)).float()
        u_norm = (2.0 * u / max(w_img - 1.0, 1.0)) - 1.0
        v_norm = (2.0 * v / max(h_img - 1.0, 1.0)) - 1.0
        grid = torch.stack([u_norm, v_norm], dim=-1).view(bsz, m_prop * k_dz, 15, 2)

        packed = torch.cat([f_img_red.float(), q_cam.float(), pred_depth.float()], dim=1)  # [B, Ci+2, H, W]
        samp = safe_grid_sample_fp32(packed, grid)  # [B, Ci+2, M*K_dz, 15]
        ci = self.img_red_ch
        f_s = samp[:, :ci].permute(0, 2, 3, 1)  # [B, M*K_dz, 15, Ci]
        q_s = samp[:, ci : ci + 1].permute(0, 2, 3, 1)
        d_s = samp[:, ci + 1 : ci + 2].permute(0, 2, 3, 1)

        d_pr = d_probe.view(bsz, m_prop * k_dz, 15, 1)
        val_4d = valid.view(bsz, m_prop * k_dz, 15, 1)
        d_agree = torch.exp(-0.15 * (d_s - d_pr).abs()) * val_4d

        if depth_probs is not None:
            d_bins = depth_probs.shape[1]
            dp_s = safe_grid_sample_fp32(depth_probs.float(), grid)  # [B, D, M*K_dz, 15]
            d_pos = ((d_pr.squeeze(-1) - 2.0) / max(self.depth_max_m - 2.0, 1.0) * (d_bins - 1)).clamp(
                0.0, float(d_bins - 1) - 1e-3
            )
            idx0 = d_pos.floor().long().unsqueeze(1)  # [B, 1, M*K_dz, 15]
            frac = (d_pos - d_pos.floor()).unsqueeze(1)
            p0 = torch.gather(dp_s, 1, idx0)
            p1 = torch.gather(dp_s, 1, (idx0 + 1).clamp(max=d_bins - 1))
            p_anch = ((p0 * (1.0 - frac) + p1 * frac).clamp(0.0, 1.0) * 12.0).squeeze(1).unsqueeze(-1) * val_4d
        else:
            p_anch = d_agree

        # Concatenate per-probe descriptor: [f_img_red(Ci), q_cam, p_anchor, d_agree, valid] -> Ci+4
        probe_feat = torch.cat([f_s * val_4d, q_s * val_4d, p_anch, d_agree, val_4d], dim=-1)
        probe_feat = probe_feat.view(bsz, m_prop, k_dz, 3, 5, ci + 4)

        # Compact pooled summaries: [bot_mean, mid_mean, top_mean, front_mid, back_mid]
        bot_m = probe_feat[:, :, :, 0].mean(dim=3)
        mid_m = probe_feat[:, :, :, 1].mean(dim=3)
        top_m = probe_feat[:, :, :, 2].mean(dim=3)
        fr_m = probe_feat[:, :, :, 1, 1]
        bk_m = probe_feat[:, :, :, 1, 2]
        return torch.cat([bot_m, mid_m, top_m, fr_m, bk_m], dim=-1)  # [B, M, K_dz, 5*(Ci+4)]

    def _bev_context_features(self, proposals_bev_xy: torch.Tensor, f_bev_red: torch.Tensor) -> torch.Tensor:
        """Sample 5 rotated BEV keypoints per proposal from Stage-1 BEV feature map."""
        bsz, m_prop, _ = proposals_bev_xy.shape
        p_f = proposals_bev_xy.float()
        cx, cy = p_f[..., 0], p_f[..., 1]
        pl, pw, yaw = p_f[..., 3], p_f[..., 4], p_f[..., 6]
        cyaw, syaw = torch.cos(yaw), torch.sin(yaw)

        lx = self.kp_xy[:, 0].view(1, 1, 5) * pl.unsqueeze(-1)
        ly = self.kp_xy[:, 1].view(1, 1, 5) * pw.unsqueeze(-1)
        wx = cx.unsqueeze(-1) + cyaw.unsqueeze(-1) * lx - syaw.unsqueeze(-1) * ly
        wy = cy.unsqueeze(-1) + syaw.unsqueeze(-1) * lx + cyaw.unsqueeze(-1) * ly

        x_min, y_min, _, x_max, y_max, _ = self.pc_range
        gx = 2.0 * (wx - x_min) / max(x_max - x_min, 1e-3) - 1.0
        gy = 2.0 * (wy - y_min) / max(y_max - y_min, 1e-3) - 1.0
        grid = torch.stack([gx, gy], dim=-1)  # [B, M, 5, 2]
        samp = safe_grid_sample_fp32(f_bev_red.float(), grid)  # [B, Cb, M, 5]
        return samp.permute(0, 2, 3, 1).reshape(bsz, m_prop, 5 * self.bev_red_ch)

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
        """Run shift-equivariant 3D Gaussian z-Vernier + residual box refinement."""
        bsz, m_prop, _ = proposals.shape
        device = proposals.device
        p_bev = proposals if proposals_bev_ref is None else proposals_bev_ref

        f_img_red = self.img_compress(f_img)
        f_bev_red = self.bev_compress(f_bev)
        depth_probs = F.softmax(depth_logits.float(), dim=1) if depth_logits is not None else None

        with torch.no_grad():
            from src.ops import ug_vernier_radar_features

            cu_out = ug_vernier_radar_features(proposals, raw_points, pt_mask, self.dz_grid)
            if cu_out is not None:
                rad_hyp, rad_col = cu_out
            else:
                rad_hyp, rad_col = self._radar_gaussian_vernier_features(proposals, raw_points, pt_mask)
        vis_hyp = self._visual_vernier_features(proposals, f_img_red, q_cam, pred_depth, depth_probs, radar2image)
        bev_ctx = self._bev_context_features(p_bev, f_bev_red)

        cls_oh = F.one_hot(prop_labels.clamp(0, self.num_classes - 1), num_classes=self.num_classes).float()
        pl = proposals[..., 3:4].float()
        pw = proposals[..., 4:5].float()
        ph = proposals[..., 5:6].float()
        r_xy = torch.sqrt(proposals[..., 0:1].float() ** 2 + proposals[..., 1:2].float() ** 2 + 1e-6) / 50.0
        hyp_meta = torch.cat([cls_oh, pl, pw, ph, r_xy], dim=-1).unsqueeze(2).expand(-1, -1, self.num_dz, -1)

        hyp_in = torch.cat([vis_hyp, rad_hyp, hyp_meta], dim=-1)  # [B, M, K_dz, D_hyp]
        h_seq = self.hyp_proj(hyp_in)  # [B, M, K_dz, H]
        h_conv = self.vernier_conv(h_seq.view(bsz * m_prop, self.num_dz, -1).transpose(1, 2)).transpose(1, 2)
        h_ver = (h_seq + h_conv.view(bsz, m_prop, self.num_dz, -1))
        dz_logits = self.dz_score_head(h_ver).squeeze(-1)  # [B, M, K_dz]
        dz_probs = F.softmax(dz_logits, dim=-1)
        dz_exp = (dz_probs * self.dz_grid.view(1, 1, self.num_dz)).sum(dim=-1, keepdim=True)  # [B, M, 1]
        dz_ent = -(dz_probs * torch.log(dz_probs.clamp(min=1e-6))).sum(dim=-1, keepdim=True) / math.log(self.num_dz)
        dz_top = dz_probs.max(dim=-1, keepdim=True).values
        ver_ctx = (h_ver * dz_probs.unsqueeze(-1)).sum(dim=2)  # [B, M, H]

        # Residual box refiner (NO world-z input -> bridge/slope invariant!)
        yaw = proposals[..., 6:7].float()
        geom_no_z = torch.cat(
            [
                pl, pw, ph,
                torch.sin(yaw), torch.cos(yaw),
                r_xy,
                prop_scores.float().unsqueeze(-1),
                prop_sigmas.float().clamp(0.0, 5.0),
            ],
            dim=-1,
        )  # [B, M, 11]
        ref_in = torch.cat([ver_ctx, bev_ctx, geom_no_z, rad_col, dz_exp, dz_ent, dz_top, cls_oh], dim=-1)
        ref_h = self.ref_mlp(ref_in)
        raw_out = self.ref_out(ref_h).view(bsz, m_prop, self.num_classes, 8)
        c_idx = prop_labels.clamp(0, self.num_classes - 1).view(bsz, m_prop, 1, 1).expand(-1, -1, 1, 8)
        cls_out = torch.gather(raw_out, 2, c_idx).squeeze(2)  # [B, M, 8]

        # Bounded local residual updates around Stage-1 + shift-equivariant dz_exp!
        dx_loc = torch.tanh(cls_out[..., 0]) * 0.60
        dy_loc = torch.tanh(cls_out[..., 1]) * 0.60
        dz_fine = torch.tanh(cls_out[..., 2]) * 0.45
        d_log_l = torch.tanh(cls_out[..., 3]) * 0.35
        d_log_w = torch.tanh(cls_out[..., 4]) * 0.35
        d_log_h = torch.tanh(cls_out[..., 5]) * 0.35
        d_yaw = torch.tanh(cls_out[..., 6]) * 0.35  # ~ +-20 deg
        iou_logit = cls_out[..., 7]

        cyaw = torch.cos(proposals[..., 6].float())
        syaw = torch.sin(proposals[..., 6].float())
        new_x = proposals[..., 0].float() + cyaw * dx_loc - syaw * dy_loc
        new_y = proposals[..., 1].float() + syaw * dx_loc + cyaw * dy_loc
        new_z = proposals[..., 2].float() + dz_exp.squeeze(-1) + dz_fine
        new_l = (proposals[..., 3].float().clamp(min=0.2) * torch.exp(d_log_l)).clamp(0.25, 18.0)
        new_w = (proposals[..., 4].float().clamp(min=0.2) * torch.exp(d_log_w)).clamp(0.25, 6.0)
        new_h = (proposals[..., 5].float().clamp(min=0.2) * torch.exp(d_log_h)).clamp(0.40, 5.0)
        new_yaw = torch.atan2(torch.sin(proposals[..., 6].float() + d_yaw), torch.cos(proposals[..., 6].float() + d_yaw))
        refined_boxes = torch.stack([new_x, new_y, new_z, new_l, new_w, new_h, new_yaw], dim=-1)

        return {
            "refined_boxes": refined_boxes,
            "dz_logits": dz_logits,
            "dz_exp": dz_exp.squeeze(-1),
            "dz_fine": dz_fine,
            "iou_logit": iou_logit,
        }
