"""Uncertainty-Guided 3D Gaussian Radar-BEV Splatting (UG-Splat).

ConfRad4D module bridging PRUGE's physics-informed point variance (sigma_i)
with CVPR 2026 continuous 3D Gaussian scene representations — WITHOUT depth sorting,
alpha-blending, or slow image-space rasterizers.

Each valid radar point (x_i, y_i, z_i) with physical uncertainty sigma_i is splatted
anisotropically onto its local 3x3 BEV neighborhood x K_z continuous elevation bands
using exact 3D Gaussian weights:
    w_i(dx, dy, z_k) = alpha_i * exp(-((x_i - x_c)^2 + (y_i - y_c)^2)/(2*s_xy^2)
                                     - (z_i - z_k)^2 / (2*s_z^2))

Pure vectorized scatter_add_ (100% differentiable PyTorch; directly fusable into a
~100-line zero-sorting custom CUDA Kernel / TensorRT IPluginV2DynamicExt).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyGuided3DGaussianSplat(nn.Module):
    """Physics-driven continuous 3D Gaussian BEV splatting module (zero-init residual)."""

    def __init__(
        self,
        pt_feat_ch: int = 64,
        out_ch: int = 64,
        grid_y: int = 320,
        grid_x: int = 320,
        pc_range: tuple[float, ...] = (0.0, -25.6, -4.5, 51.2, 25.6, 2.5),
        num_z_bands: int = 4,
        splat_feat_ch: int = 16,
    ) -> None:
        super().__init__()
        self.grid_y = int(grid_y)
        self.grid_x = int(grid_x)
        self.x_min, self.y_min, self.z_min = float(pc_range[0]), float(pc_range[1]), float(pc_range[2])
        self.x_max, self.y_max, self.z_max = float(pc_range[3]), float(pc_range[4]), float(pc_range[5])
        self.cell_x = (self.x_max - self.x_min) / max(self.grid_x, 1)
        self.cell_y = (self.y_max - self.y_min) / max(self.grid_y, 1)
        self.num_z_bands = int(num_z_bands)
        self.splat_feat_ch = int(splat_feat_ch)

        z_centers = torch.linspace(
            self.z_min + 0.5 * (self.z_max - self.z_min) / self.num_z_bands,
            self.z_max - 0.5 * (self.z_max - self.z_min) / self.num_z_bands,
            self.num_z_bands,
            dtype=torch.float32,
        )
        self.register_buffer("z_centers", z_centers, persistent=False)

        # Static 3x3 BEV neighborhood offsets
        offs = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        self.register_buffer("nb_dy", torch.tensor([o[0] for o in offs], dtype=torch.long), persistent=False)
        self.register_buffer("nb_dx", torch.tensor([o[1] for o in offs], dtype=torch.long), persistent=False)

        # Per-point Gaussian attribute heads conditioned on point features + physical sigma
        self.attr_head = nn.Linear(pt_feat_ch + 1, 3)  # [raw_opacity, raw_s_xy_mult, raw_s_z]
        nn.init.zeros_(self.attr_head.weight)
        with torch.no_grad():
            self.attr_head.bias.copy_(torch.tensor([0.0, 0.0, -0.5]))  # alpha~0.5, s_xy~base, s_z~0.45m

        # Lightweight feature compression prior to 3D Gaussian accumulation
        self.feat_proj = nn.Linear(pt_feat_ch, self.splat_feat_ch, bias=False)

        # Zero-init fusion mapping [num_z_bands * (splat_feat_ch + 1)] -> out_ch
        in_bev_ch = self.num_z_bands * (self.splat_feat_ch + 1)
        self.out_proj = nn.Sequential(
            nn.Conv2d(in_bev_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        nn.init.zeros_(self.out_proj[1].weight)
        nn.init.zeros_(self.out_proj[1].bias)

    def forward(
        self,
        xyz: torch.Tensor,
        pt_feat: torch.Tensor,
        log_var: torch.Tensor,
        pt_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            xyz:     [B, P, Np, 3] raw metric radar coordinates
            pt_feat: [B, P, Np, C] per-point encoded features from PRUGE
            log_var: [B, P, Np]    physics-informed point log-variance from PRUGE
            pt_mask: [B, P, Np]    boolean mask of valid (non-padded) points
        Returns:
            bev_gauss: [B, out_ch, grid_y, grid_x] continuous height-stratified Gaussian BEV residual
        """
        bsz, n_p, n_pts, _ = xyz.shape
        dtype = pt_feat.dtype
        mask_f = pt_mask.to(torch.float32)

        # Compute physical uncertainty sigma_i in meters (high-err far pts splat wider!)
        sigma_phys = torch.exp(0.5 * log_var.float()).clamp(0.05, 1.50)  # [B, P, Np]
        attrs = self.attr_head(torch.cat([pt_feat, sigma_phys.to(dtype).unsqueeze(-1)], dim=-1)).float()
        alpha = torch.sigmoid(attrs[..., 0]) * mask_f  # [B, P, Np]
        s_xy = (0.55 * self.cell_x + F.softplus(attrs[..., 1]) * sigma_phys * 0.65).clamp(
            0.35 * self.cell_x, 2.5 * self.cell_x
        )
        s_z = (0.25 + F.softplus(attrs[..., 2]) * 0.55).clamp(0.20, 1.60)

        # Compact point feature [B, N_all, Cf]
        n_all = n_p * n_pts
        f_red = self.feat_proj(pt_feat).float().view(bsz, n_all, self.splat_feat_ch)
        x = xyz[..., 0].float().view(bsz, n_all)
        y = xyz[..., 1].float().view(bsz, n_all)
        z = xyz[..., 2].float().view(bsz, n_all)
        alpha_f = alpha.view(bsz, n_all)
        inv_2sxy2 = (0.5 / (s_xy * s_xy + 1e-6)).view(bsz, n_all)
        inv_2sz2 = (0.5 / (s_z * s_z + 1e-6)).view(bsz, n_all)

        # Elevation band weights [B, N_all, K_z]
        dz = z.unsqueeze(-1) - self.z_centers.view(1, 1, self.num_z_bands)
        wz = torch.exp(-(dz * dz) * inv_2sz2.unsqueeze(-1)) * alpha_f.unsqueeze(-1)  # [B, N_all, K_z]

        # Base discrete BEV coords per point
        gx0 = torch.floor((x - self.x_min) / self.cell_x).long()
        gy0 = torch.floor((y - self.y_min) / self.cell_y).long()
        cx0 = self.x_min + (gx0.float() + 0.5) * self.cell_x
        cy0 = self.y_min + (gy0.float() + 0.5) * self.cell_y

        # Accumulate [Cf + 1] (weighted features + continuous Gaussian occupancy density) per z band
        c_acc = self.num_z_bands * (self.splat_feat_ch + 1)
        bev_num = torch.zeros((bsz, c_acc, self.grid_y * self.grid_x), dtype=torch.float32, device=xyz.device)
        # Pre-flatten per-point [K_z, Cf] -> [B, N_all, K_z*(Cf+1)] only per offset to save peak VRAM
        # Pack weighted feature+density: [B, N_all, K_z, Cf+1]
        f_plus_1 = torch.cat([f_red, torch.ones((bsz, n_all, 1), dtype=torch.float32, device=xyz.device)], dim=-1)
        # Expand memory-efficiently: compute src inside 9-offset loop on active flattened dim [B, c_acc, N_all]
        kz = self.num_z_bands
        cf1 = self.splat_feat_ch + 1
        base_src = (wz.unsqueeze(-1) * f_plus_1.unsqueeze(2)).view(bsz, n_all, kz * cf1).transpose(1, 2)  # [B, c_acc, N_all]
        valid_pt = (alpha_f > 1e-5)

        for oi in range(9):
            dy_i = self.nb_dy[oi]
            dx_i = self.nb_dx[oi]
            gy_n = gy0 + dy_i
            gx_n = gx0 + dx_i
            in_b = valid_pt & (gy_n >= 0) & (gy_n < self.grid_y) & (gx_n >= 0) & (gx_n < self.grid_x)
            gy_c = gy_n.clamp(0, self.grid_y - 1)
            gx_c = gx_n.clamp(0, self.grid_x - 1)
            flat_idx = (gy_c * self.grid_x + gx_c).unsqueeze(1).expand(-1, c_acc, -1)

            xc = cx0 + dx_i.float() * self.cell_x
            yc = cy0 + dy_i.float() * self.cell_y
            w_xy = torch.exp(-((x - xc) ** 2 + (y - yc) ** 2) * inv_2sxy2) * in_b.float()  # [B, N_all]
            bev_num.scatter_add_(2, flat_idx, base_src * w_xy.unsqueeze(1))

        # Normalize features by accumulated Gaussian density inside each (y, x, z_k) band (keep density log1p!)
        bev_grid = bev_num.view(bsz, kz, cf1, self.grid_y, self.grid_x)
        dens = bev_grid[:, :, -1:, :, :]  # [B, K_z, 1, H, W]
        feats = bev_grid[:, :, :-1, :, :] / (dens + 1e-4)
        dens_log = torch.log1p(dens.clamp(min=0.0))
        out_cat = torch.cat([feats, dens_log], dim=2).view(bsz, c_acc, self.grid_y, self.grid_x)
        return self.out_proj(out_cat.to(dtype))
