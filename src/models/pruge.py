"""Module 1: Physics-Guided Radar Uncertainty & Doppler Geometry Encoder (PRUGE)
plus StandardPillarEncoder baseline for PointPillars-4DR / CenterPoint-4DR / BEVFusion-RC.

100% TensorRT-friendly operators (no spconv / custom CUDA ops).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResBlock2D(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(ch, ch, 3, 1, 1),
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class BEVBackbone2D(nn.Module):
    """Lightweight multi-scale 2D BEV encoder outputting stride-2 BEV features [B, C, H/2, W/2]."""

    def __init__(self, in_ch: int, bev_ch: int = 128, bev_stride: int = 2) -> None:
        super().__init__()
        # Stride 2 (default) or Stride 1 (high-res BEV probe for tight AP_3D@0.5 / small VRUs)
        s1 = int(bev_stride)
        self.stage1 = nn.Sequential(
            ConvBNAct(in_ch, bev_ch, k=3, s=s1, p=1),
            ResBlock2D(bev_ch),
            ResBlock2D(bev_ch),
        )
        # Stride 4 context branch
        self.stage2 = nn.Sequential(
            ConvBNAct(bev_ch, bev_ch, k=3, s=2, p=1),
            ResBlock2D(bev_ch),
            ResBlock2D(bev_ch),
        )
        # Stride 8 wide context branch
        self.stage3 = nn.Sequential(
            ConvBNAct(bev_ch, bev_ch, k=3, s=2, p=1),
            ResBlock2D(bev_ch),
        )
        self.fuse = nn.Sequential(
            ConvBNAct(bev_ch * 3, bev_ch, k=1, s=1, p=0),
            ResBlock2D(bev_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        h1, w1 = f1.shape[2], f1.shape[3]
        u2 = F.interpolate(f2, size=(h1, w1), mode="bilinear", align_corners=False)
        u3 = F.interpolate(f3, size=(h1, w1), mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([f1, u2, u3], dim=1))


def scatter_pillars_to_bev(
    pillar_feats: torch.Tensor,
    pillar_coords: torch.Tensor,
    pillar_num_pts: torch.Tensor,
    grid_y: int,
    grid_x: int,
) -> torch.Tensor:
    """TensorRT/ONNX-friendly dense 2D pillar scatter.

    Args:
        pillar_feats: [B, P, C]
        pillar_coords: [B, P, 2] (gy, gx)
        pillar_num_pts: [B, P]
    Returns:
        bev: [B, C, grid_y, grid_x]
    """
    bsz, n_p, ch = pillar_feats.shape
    valid_mask = (pillar_num_pts > 0).to(pillar_feats.dtype).unsqueeze(-1)  # [B, P, 1]
    masked_feats = pillar_feats * valid_mask

    gy = pillar_coords[:, :, 0].clamp(0, grid_y - 1).long()
    gx = pillar_coords[:, :, 1].clamp(0, grid_x - 1).long()
    flat_idx = gy * grid_x + gx  # [B, P]

    bev_flat = pillar_feats.new_zeros((bsz, ch, grid_y * grid_x))
    src = masked_feats.transpose(1, 2)  # [B, C, P]
    idx = flat_idx.unsqueeze(1).expand(-1, ch, -1)  # [B, C, P]
    bev_flat.scatter_add_(2, idx, src)
    return bev_flat.view(bsz, ch, grid_y, grid_x)


class StandardPillarEncoder(nn.Module):
    """Standard PointPillars / CenterPoint 4D radar encoder (MaxPool, no spherical physics or inv-var pooling)."""

    def __init__(
        self,
        in_point_ch: int = 5,
        pillar_ch: int = 64,
        bev_ch: int = 128,
        grid_y: int = 80,
        grid_x: int = 180,
        bev_stride: int = 2,
    ) -> None:
        super().__init__()
        self.grid_y = grid_y
        self.grid_x = grid_x
        self.bev_stride = int(bev_stride)
        # [x, y, z, power, doppler, dx_mean, dy_mean, dz_mean] -> 8 dims
        self.mlp = nn.Sequential(
            nn.Linear(in_point_ch + 3, pillar_ch, bias=False),
            nn.LayerNorm(pillar_ch),
            nn.SiLU(inplace=True),
            nn.Linear(pillar_ch, pillar_ch, bias=False),
            nn.LayerNorm(pillar_ch),
            nn.SiLU(inplace=True),
        )
        self.bev_backbone = BEVBackbone2D(pillar_ch, bev_ch, bev_stride=self.bev_stride)
        self.dummy_rel_head = nn.Conv2d(bev_ch, 1, kernel_size=1)

    def forward(
        self,
        pillar_points: torch.Tensor,
        pillar_coords: torch.Tensor,
        pillar_num_pts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_p, n_pts, _ = pillar_points.shape
        pt_idx = torch.arange(n_pts, device=pillar_points.device).view(1, 1, n_pts)
        pt_mask = pt_idx < pillar_num_pts.unsqueeze(-1)  # [B, P, N_p]
        mask_f = pt_mask.to(pillar_points.dtype).unsqueeze(-1)

        denom = pillar_num_pts.clamp(min=1).to(pillar_points.dtype).view(bsz, n_p, 1, 1)
        mean_xyz = (pillar_points[..., :3] * mask_f).sum(dim=2, keepdim=True) / denom
        rel_xyz = (pillar_points[..., :3] - mean_xyz) * mask_f

        feats_in = torch.cat([pillar_points, rel_xyz], dim=-1)
        pt_feat = self.mlp(feats_in)
        pt_feat = pt_feat.masked_fill(~pt_mask.unsqueeze(-1), -1e4)
        pillar_feat = pt_feat.max(dim=2).values
        pillar_feat = pillar_feat * (pillar_num_pts > 0).to(pillar_feat.dtype).unsqueeze(-1)

        bev_in = scatter_pillars_to_bev(pillar_feat, pillar_coords, pillar_num_pts, self.grid_y, self.grid_x)
        f_r = self.bev_backbone(bev_in)
        u_r = torch.sigmoid(self.dummy_rel_head(f_r))
        return f_r, u_r


class PRUGEEncoder(nn.Module):
    """Module 1: Physics-Guided Radar Uncertainty & Doppler Geometry Encoder (PRUGE).

    Key mechanisms:
    1. Explicit spherical physical descriptor [x,y,z, dx,dy,dz, r, sin(az), cos(az), sin(el), power, doppler, log(1+n_p)].
    2. Physics-informed heteroscedastic point variance:
         log_var(i) = log(sigma_0^2 + alpha_r * r_i^2) + MLP_unc(az, el, power, doppler, dz_p)
    3. Inverse-variance precision pooling replacing outlier-sensitive MaxPool, anchored by a zero-init residual path.
    4. Spatial radar reliability field U_R in (0, 1) encoding physical pillar precision density.
    """

    def __init__(
        self,
        in_point_ch: int = 5,
        pillar_ch: int = 64,
        bev_ch: int = 128,
        grid_y: int = 80,
        grid_x: int = 180,
        use_spherical_physics: bool = True,
        use_inverse_variance_pooling: bool = True,
        zero_init_residual: bool = True,
        max_range_m: float = 72.0,
        bev_stride: int = 2,
        use_pillar_z_stats: bool = False,
        use_ug_splat: bool = False,
        pc_range: tuple[float, ...] = (0.0, -25.6, -4.5, 51.2, 25.6, 2.5),
        ug_z_bands: int = 6,
    ) -> None:
        super().__init__()
        self.grid_y = grid_y
        self.grid_x = grid_x
        self.max_range_m = float(max_range_m)
        self.bev_stride = int(bev_stride)
        self.use_spherical_physics = use_spherical_physics
        self.use_inverse_variance_pooling = use_inverse_variance_pooling
        self.use_pillar_z_stats = bool(use_pillar_z_stats)
        self.use_ug_splat = bool(use_ug_splat)

        # Physical descriptor dim:
        # 3 (xyz) + 3 (rel_xyz) + 4 (r, sin_az, cos_az, sin_el) + (in_point_ch - 3) (power, doppler) + 1 (log1p n_p)
        phys_dim = (in_point_ch + 8) if use_spherical_physics else (in_point_ch + 3)

        self.feat_mlp = nn.Sequential(
            nn.Linear(phys_dim, pillar_ch, bias=False),
            nn.LayerNorm(pillar_ch),
            nn.SiLU(inplace=True),
            nn.Linear(pillar_ch, pillar_ch, bias=False),
            nn.LayerNorm(pillar_ch),
            nn.SiLU(inplace=True),
        )

        # Learnable physical radar error-law parameters (softplus-constrained positive)
        # sigma_0 ~ 0.15m baseline range error, alpha_r ~ (tan 1.2 deg)^2 ~ 4.4e-4 angular spread
        self.raw_sigma0 = nn.Parameter(torch.tensor(math.log(math.expm1(0.15))))
        self.raw_alpha_r = nn.Parameter(torch.tensor(math.log(math.expm1(0.0005))))
        self.raw_beta = nn.Parameter(torch.tensor(0.0))  # softplus(0) ~ 0.69 precision temperature

        # Uncertainty residual MLP over [az, el, power, doppler, dz_p]
        self.unc_mlp = nn.Sequential(
            nn.Linear(5, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 1),
        )

        # Zero-initialized projection on precision-pooled branch so epoch-0 starts like stable MaxPool RadarPillarNet
        self.prec_proj = nn.Linear(pillar_ch, pillar_ch)
        if zero_init_residual:
            nn.init.zeros_(self.prec_proj.weight)
            nn.init.zeros_(self.prec_proj.bias)
        self.lambda_res = nn.Parameter(torch.tensor(1.0))

        # Optional explicit per-pillar vertical geometry stats [z_mean, z_min, z_max, z_span]
        if self.use_pillar_z_stats:
            self.z_stat_proj = nn.Conv2d(4, pillar_ch, kernel_size=1, bias=True)
            nn.init.zeros_(self.z_stat_proj.weight)
            nn.init.zeros_(self.z_stat_proj.bias)
        else:
            self.z_stat_proj = None

        # Optional Uncertainty-Guided 3D Gaussian Radar-BEV Splatting (UG-Splat, zero-init residual)
        if self.use_ug_splat:
            from src.models.ug_splat import UncertaintyGuided3DGaussianSplat
            self.ug_splat: nn.Module | None = UncertaintyGuided3DGaussianSplat(
                pt_feat_ch=pillar_ch,
                out_ch=pillar_ch,
                grid_y=grid_y,
                grid_x=grid_x,
                pc_range=pc_range,
                num_z_bands=int(ug_z_bands),
                splat_feat_ch=12,
            )
        else:
            self.ug_splat = None

        self.bev_backbone = BEVBackbone2D(pillar_ch, bev_ch, bev_stride=self.bev_stride)

        # Radar spatial reliability map U_R combining BEV features + aggregated physical precision density
        self.rel_conv = nn.Conv2d(bev_ch, 1, kernel_size=1)
        self.eta_prec = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        pillar_points: torch.Tensor,
        pillar_coords: torch.Tensor,
        pillar_num_pts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_p, n_pts, _ = pillar_points.shape
        dtype = pillar_points.dtype

        pt_idx = torch.arange(n_pts, device=pillar_points.device).view(1, 1, n_pts)
        pt_mask = pt_idx < pillar_num_pts.unsqueeze(-1)  # [B, P, N_p]
        mask_f = pt_mask.to(dtype).unsqueeze(-1)
        valid_pillar = (pillar_num_pts > 0).to(dtype).unsqueeze(-1)  # [B, P, 1]

        x = pillar_points[..., 0]
        y = pillar_points[..., 1]
        z = pillar_points[..., 2]
        pw = pillar_points[..., 3]
        dop = pillar_points[..., 4]

        denom = pillar_num_pts.clamp(min=1).to(dtype).view(bsz, n_p, 1, 1)
        mean_xyz = (pillar_points[..., :3] * mask_f).sum(dim=2, keepdim=True) / denom
        rel_xyz = (pillar_points[..., :3] - mean_xyz) * mask_f

        r_xy = torch.sqrt(x * x + y * y + 1e-6)
        r = torch.sqrt(x * x + y * y + z * z + 1e-6)
        az = torch.atan2(y, x + 1e-6)
        el = torch.atan2(z, r_xy)

        if self.use_spherical_physics:
            log_np = torch.log1p(pillar_num_pts.to(dtype)).view(bsz, n_p, 1, 1).expand(-1, -1, n_pts, -1)
            phys_feats = torch.cat(
                [
                    pillar_points[..., :3],
                    rel_xyz,
                    (r / self.max_range_m).unsqueeze(-1),
                    torch.sin(az).unsqueeze(-1),
                    torch.cos(az).unsqueeze(-1),
                    torch.sin(el).unsqueeze(-1),
                    pillar_points[..., 3:],
                    log_np,
                ],
                dim=-1,
            )
        else:
            phys_feats = torch.cat([pillar_points, rel_xyz], dim=-1)

        pt_feat = self.feat_mlp(phys_feats * mask_f)  # [B, P, N_p, C]

        # Max-pooled stable anchor path
        pt_feat_for_max = pt_feat.masked_fill(~pt_mask.unsqueeze(-1), -1e4)
        max_pool = pt_feat_for_max.max(dim=2).values * valid_pillar

        if self.use_inverse_variance_pooling:
            sigma0 = F.softplus(self.raw_sigma0) + 1e-3
            alpha_r = F.softplus(self.raw_alpha_r) + 1e-6
            beta = F.softplus(self.raw_beta) + 1e-3

            phys_prior_logvar = torch.log(sigma0 * sigma0 + alpha_r * (r * r) + 1e-6)
            # Signed log1p preserves exact log1p(pw) on positive K-Radar power AND avoids clipping negative VoD RCS (dBsm)
            pw_unc = torch.sign(pw) * torch.log1p(pw.abs())
            unc_in = torch.stack([az, el, pw_unc, dop, rel_xyz[..., 2]], dim=-1)
            delta_logvar = self.unc_mlp(unc_in).squeeze(-1).clamp(-4.0, 4.0)
            log_var = (phys_prior_logvar + delta_logvar).clamp(-6.0, 6.0)

            # Softmax inverse-variance precision weights inside each pillar
            logits = (-beta * log_var).masked_fill(~pt_mask, -1e4)
            weights = F.softmax(logits, dim=-1) * mask_f.squeeze(-1)  # [B, P, N_p]
            prec_pool = (pt_feat * weights.unsqueeze(-1)).sum(dim=2)
            pillar_feat = (self.prec_proj(prec_pool) + self.lambda_res * max_pool) * valid_pillar

            # Aggregate physical precision density per pillar: log(sum(1 / sigma^2) + eps)
            inv_var = torch.exp(-log_var) * mask_f.squeeze(-1)
            pillar_prec_log = torch.log1p(inv_var.sum(dim=2, keepdim=True)) * valid_pillar  # [B, P, 1]
        else:
            log_var = pillar_points.new_zeros((bsz, n_p, n_pts))
            pillar_feat = max_pool
            pillar_prec_log = torch.log1p(pillar_num_pts.to(dtype).unsqueeze(-1)) * valid_pillar

        bev_in = scatter_pillars_to_bev(pillar_feat, pillar_coords, pillar_num_pts, self.grid_y, self.grid_x)
        if self.ug_splat is not None:
            bev_in = bev_in + self.ug_splat(pillar_points[..., :3], pt_feat, log_var, pt_mask)
        if self.z_stat_proj is not None:
            z_mean_p = mean_xyz[:, :, 0, 2]  # [B, P]
            z_max_p = z.masked_fill(~pt_mask, -1e4).max(dim=2).values
            z_min_p = z.masked_fill(~pt_mask, 1e4).min(dim=2).values
            z_max_p = torch.where(pillar_num_pts > 0, z_max_p, torch.zeros_like(z_max_p))
            z_min_p = torch.where(pillar_num_pts > 0, z_min_p, torch.zeros_like(z_min_p))
            z_span_p = (z_max_p - z_min_p).clamp(min=0.0)
            z_stats = torch.stack([z_mean_p, z_min_p, z_max_p, z_span_p], dim=-1) * valid_pillar  # [B, P, 4]
            z_bev = scatter_pillars_to_bev(z_stats, pillar_coords, pillar_num_pts, self.grid_y, self.grid_x)
            bev_in = bev_in + self.z_stat_proj(z_bev)
        prec_map_full = scatter_pillars_to_bev(pillar_prec_log, pillar_coords, pillar_num_pts, self.grid_y, self.grid_x)

        f_r = self.bev_backbone(bev_in)
        if self.bev_stride > 1:
            prec_map_ds = F.avg_pool2d(prec_map_full, kernel_size=self.bev_stride, stride=self.bev_stride)
        else:
            prec_map_ds = prec_map_full
        if prec_map_ds.shape[2:] != f_r.shape[2:]:
            prec_map_ds = F.interpolate(prec_map_ds, size=f_r.shape[2:], mode="bilinear", align_corners=False)

        u_r = torch.sigmoid(self.rel_conv(f_r) + self.eta_prec * prec_map_ds)
        return f_r, u_r
