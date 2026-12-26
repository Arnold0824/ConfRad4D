"""Module 2: Reliability-Gated Calibration-Tolerant BEV Fusion (RGC-Fusion)
plus fair baseline fusion modules (BEVFusion-RC, RCFusion-Rep, LXL-Rep).

CRITICAL SAFETY RULE:
Every F.grid_sample call is wrapped inside `torch.amp.autocast("cuda", enabled=False)`
with explicit `.float()` operands to prevent PyTorch 2.x bf16+grid_sample crashes.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.pruge import ConvBNAct


def _build_bev_3d_anchors(
    pc_range: tuple[float, ...],
    bev_h: int,
    bev_w: int,
    height_anchors: int,
) -> torch.Tensor:
    """Create static 3D anchor grid [K_z, H_b, W_b, 4] in homogeneous radar coordinates [x, y, z, 1]."""
    x_min, y_min, z_min, x_max, y_max, z_max = pc_range
    xs = torch.linspace(x_min + 0.5 * (x_max - x_min) / bev_w, x_max - 0.5 * (x_max - x_min) / bev_w, bev_w)
    ys = torch.linspace(y_min + 0.5 * (y_max - y_min) / bev_h, y_max - 0.5 * (y_max - y_min) / bev_h, bev_h)
    zs = torch.tensor([z_min + (k + 0.5) * (z_max - z_min) / height_anchors for k in range(height_anchors)], dtype=torch.float32)

    # grid layout: [K_z, H_b, W_b] where H_b is y-axis and W_b is x-axis
    zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
    ones = torch.ones_like(xx)
    return torch.stack([xx, yy, zz, ones], dim=-1)  # [K_z, H_b, W_b, 4]


def project_bev_anchors_to_norm_grid(
    anchors_4d: torch.Tensor,
    radar2image: torch.Tensor,
    img_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project [K_z, H_b, W_b, 4] radar anchors via [B, 4, 4] radar2image to normalized grid_sample coords [-1, 1].

    Returns:
        norm_uv: [B, K_z, H_b, W_b, 2] in [-1, 1] (float32)
        depth_anchor: [B, K_z, H_b, W_b] positive camera depth (float32)
        valid_mask: [B, K_z, H_b, W_b] in {0.0, 1.0} (float32)
    """
    bsz = radar2image.shape[0]
    kz, hb, wb, _ = anchors_4d.shape
    h_img, w_img = float(img_hw[0]), float(img_hw[1])

    pts = anchors_4d.to(device=radar2image.device, dtype=torch.float32).view(1, -1, 4).expand(bsz, -1, -1)
    r2i = radar2image.float()
    proj = torch.bmm(pts, r2i.transpose(1, 2))  # [B, N, 4]
    d = proj[..., 2]
    safe_d = d.clamp(min=1e-3)
    u = proj[..., 0] / safe_d
    v = proj[..., 1] / safe_d

    valid = (d > 1.5) & (u >= 0.0) & (u <= w_img - 1.0) & (v >= 0.0) & (v <= h_img - 1.0)
    u_norm = (2.0 * u / max(w_img - 1.0, 1.0)) - 1.0
    v_norm = (2.0 * v / max(h_img - 1.0, 1.0)) - 1.0
    norm_uv = torch.stack([u_norm, v_norm], dim=-1).view(bsz, kz, hb, wb, 2)
    return norm_uv, d.view(bsz, kz, hb, wb), valid.float().view(bsz, kz, hb, wb)


def safe_grid_sample_fp32(feat: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Mandatory bf16-safe F.grid_sample wrapper (runs strictly in float32)."""
    orig_dtype = feat.dtype
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out = F.grid_sample(
            feat.float(),
            grid.float(),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
    return out.to(orig_dtype)


def _build_extrinsic_rot_4x4(yaw_deg: torch.Tensor, pitch_deg: torch.Tensor, roll_deg: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Exact differentiable 4x4 rotation matching scipy Rotation.from_euler('zyx', [y,p,r], degrees=True).

    SciPy lowercase 'zyx' is extrinsic (Rx(r) @ Ry(p) @ Rz(y)); its exact inverse is Rz(-y) @ Ry(-p) @ Rx(-r).
    """
    deg2rad = 3.141592653589793 / 180.0
    sign = -1.0 if inverse else 1.0
    yr = yaw_deg.float() * (sign * deg2rad)
    pr = pitch_deg.float() * (sign * deg2rad)
    rr = roll_deg.float() * (sign * deg2rad)
    cy, sy = torch.cos(yr), torch.sin(yr)
    cp, sp = torch.cos(pr), torch.sin(pr)
    cr, sr = torch.cos(rr), torch.sin(rr)
    zeros = torch.zeros_like(cy)
    ones = torch.ones_like(cy)

    rz = torch.stack([
        torch.stack([cy, -sy, zeros], dim=-1),
        torch.stack([sy, cy, zeros], dim=-1),
        torch.stack([zeros, zeros, ones], dim=-1),
    ], dim=-2)
    ry = torch.stack([
        torch.stack([cp, zeros, sp], dim=-1),
        torch.stack([zeros, ones, zeros], dim=-1),
        torch.stack([-sp, zeros, cp], dim=-1),
    ], dim=-2)
    rx = torch.stack([
        torch.stack([ones, zeros, zeros], dim=-1),
        torch.stack([zeros, cr, -sr], dim=-1),
        torch.stack([zeros, sr, cr], dim=-1),
    ], dim=-2)
    r3 = (rz @ ry @ rx) if inverse else (rx @ ry @ rz)
    bsz = yaw_deg.shape[0]
    t4 = torch.eye(4, dtype=torch.float32, device=yaw_deg.device).unsqueeze(0).expand(bsz, -1, -1).clone()
    t4[:, :3, :3] = r3
    return t4


class SO3CorrelationCalibrator(nn.Module):
    """Physics-exact 3-DOF Online Targetless Radar-Camera SO(3) Self-Calibrator.

    Evaluates a 5x5 candidate (yaw, pitch) rotation correlation surface on a stride-4 BEV subset
    (40x40 x 16ch) weighted by radar feature norm, yielding a scene-invariant soft-argmax drift
    estimate plus a bounded residual MLP for sub-grid refinement & roll estimation.
    Zero pixel-warping degrees of freedom -> cannot memorize training objects!
    """

    def __init__(self, bev_ch: int = 128, img_ch: int = 128, corr_ch: int = 16, max_deg: float = 4.0, grid_deg: float = 3.0) -> None:
        super().__init__()
        self.max_deg = float(max_deg)
        self.rad_proj = nn.Sequential(nn.Conv2d(bev_ch, corr_ch, 1, bias=False), nn.BatchNorm2d(corr_ch))
        self.img_proj = nn.Sequential(nn.Conv2d(img_ch, corr_ch, 1, bias=False), nn.BatchNorm2d(corr_ch))
        ticks = torch.linspace(-grid_deg, grid_deg, 5, dtype=torch.float32)
        gy, gp = torch.meshgrid(ticks, ticks, indexing="ij")
        self.register_buffer("cand_yaw", gy.reshape(-1), persistent=False)    # [25]
        self.register_buffer("cand_pitch", gp.reshape(-1), persistent=False)  # [25]
        self.register_buffer("cand_roll", torch.zeros(25, dtype=torch.float32), persistent=False)
        self.logit_scale = nn.Parameter(torch.tensor(8.0))
        # Tiny roll/sub-grid residual MLP operating strictly on the 25-D correlation surface + left/right disparity
        self.res_mlp = nn.Sequential(nn.Linear(25 + 25 + 2, 48), nn.SiLU(inplace=True), nn.Linear(48, 3))
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)

    def forward(
        self,
        f_r: torch.Tensor,
        f_img_p: torch.Tensor,
        r2i_in: torch.Tensor,
        anchors_mid: torch.Tensor,
        img_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = r2i_in.shape[0]
        g = 25
        # Downsample BEV anchors to ~40x40 (zero bandwidth blowup, <0.4 ms on Jetson!)
        hb, wb = f_r.shape[2], f_r.shape[3]
        sh = max(1, hb // 40)
        sw = max(1, wb // 40)
        anc_ds = anchors_mid[::sh, ::sw]  # [Hs, Ws, 4]
        hs, ws = anc_ds.shape[0], anc_ds.shape[1]

        fr_c = self.rad_proj(f_r)[:, :, ::sh, ::sw].float()  # [B, C, Hs, Ws]
        fr_n = F.normalize(fr_c, dim=1, eps=1e-5)
        w_rad = fr_c.norm(dim=1, keepdim=False).detach().clamp(min=0.0)  # [B, Hs, Ws]
        # Suppress empty background cells so correlation focuses strictly on real radar targets
        w_rad = (w_rad / (w_rad.mean(dim=(1, 2), keepdim=True).clamp(min=1e-4))).clamp(max=4.0)

        fi_c = F.normalize(self.img_proj(f_img_p).float(), dim=1, eps=1e-5)  # [B, C, Hi, Wi]

        # Build 25 inverse candidate correction matrices [25, 4, 4]
        r_cands = _build_extrinsic_rot_4x4(self.cand_yaw, self.cand_pitch, self.cand_roll, inverse=True)  # [25, 4, 4]
        r2i_cands = r2i_in.float().unsqueeze(1) @ r_cands.unsqueeze(0)  # [B, 25, 4, 4]
        pts = anc_ds.to(device=r2i_in.device, dtype=torch.float32).reshape(1, 1, hs * ws, 4).expand(bsz, g, -1, -1)
        proj = torch.matmul(pts, r2i_cands.transpose(-1, -2))  # [B, 25, N, 4]
        d = proj[..., 2]
        sd = d.clamp(min=1e-3)
        u = proj[..., 0] / sd
        v = proj[..., 1] / sd
        h_img, w_img = float(img_hw[0]), float(img_hw[1])
        valid = ((d > 1.5) & (u >= 0.0) & (u <= w_img - 1.0) & (v >= 0.0) & (v <= h_img - 1.0)).float()
        grid = torch.stack([2.0 * u / max(w_img - 1.0, 1.0) - 1.0, 2.0 * v / max(h_img - 1.0, 1.0) - 1.0], dim=-1)
        grid = grid.view(bsz * g, hs, ws, 2)

        fi_rep = fi_c.unsqueeze(1).expand(-1, g, -1, -1, -1).reshape(bsz * g, fi_c.shape[1], fi_c.shape[2], fi_c.shape[3])
        fi_s = safe_grid_sample_fp32(fi_rep, grid).view(bsz, g, fi_c.shape[1], hs, ws)
        cos_map = (fi_s * fr_n.unsqueeze(1)).sum(dim=2)  # [B, 25, Hs, Ws]
        wv = w_rad.unsqueeze(1) * valid.view(bsz, g, hs, ws)
        denom = wv.sum(dim=(2, 3)).clamp(min=1e-3)
        corr_full = (cos_map * wv).sum(dim=(2, 3)) / denom  # [B, 25]

        # Left vs right half pitch-expectation disparity directly observes roll!
        w_half = ws // 2
        corr_l = (cos_map[..., :w_half] * wv[..., :w_half]).sum(dim=(2, 3)) / wv[..., :w_half].sum(dim=(2, 3)).clamp(min=1e-3)
        corr_r = (cos_map[..., w_half:] * wv[..., w_half:]).sum(dim=(2, 3)) / wv[..., w_half:].sum(dim=(2, 3)).clamp(min=1e-3)

        scale = self.logit_scale.float().clamp(1.0, 30.0)
        prob = F.softmax(corr_full * scale, dim=-1)
        yaw_soft = (prob * self.cand_yaw.unsqueeze(0)).sum(dim=-1)
        pitch_soft = (prob * self.cand_pitch.unsqueeze(0)).sum(dim=-1)
        dp_l = (F.softmax(corr_l * scale, dim=-1) * self.cand_pitch.unsqueeze(0)).sum(dim=-1)
        dp_r = (F.softmax(corr_r * scale, dim=-1) * self.cand_pitch.unsqueeze(0)).sum(dim=-1)
        roll_cue = (dp_r - dp_l).unsqueeze(-1)
        mean_corr = corr_full.mean(dim=-1, keepdim=True)

        corr_centered = corr_full - mean_corr
        mlp_in = torch.cat([corr_centered, corr_full, roll_cue, mean_corr], dim=-1)
        delta_res = torch.tanh(self.res_mlp(mlp_in)) * torch.tensor([1.5, 1.5, 2.5], device=r2i_in.device, dtype=torch.float32)
        yaw_hat = (yaw_soft + delta_res[:, 0]).clamp(-self.max_deg, self.max_deg)
        pitch_hat = (pitch_soft + delta_res[:, 1]).clamp(-self.max_deg, self.max_deg)
        roll_hat = delta_res[:, 2].clamp(-self.max_deg, self.max_deg)

        so3_pred_deg = torch.stack([yaw_hat, pitch_hat, roll_hat], dim=-1)
        r_corr = _build_extrinsic_rot_4x4(yaw_hat, pitch_hat, roll_hat, inverse=True)
        r2i_corr = (r2i_in.float() @ r_corr).to(r2i_in.dtype)
        return r2i_corr, so3_pred_deg


class FactorizedSO3Calibrator(nn.Module):
    """Physics-exact Factorized 3-DOF Online Targetless Radar-Camera SO(3) Self-Calibrator (v18b).

    Fixes both root causes identified in the v18 per-axis diagnostic:
    1. Replaces ::4 grid subsampling (drops 93.75% of sparse radar objects) with top-K=512
       highest-norm real radar pillars + exact 3D anchor coordinates (zero quantization error).
    2. Replaces unobservable near/far (W_b) roll heuristic & 1-shot 5x5 grid with 2-stage
       coarse-to-fine differentiable coordinate descent: pitch -> yaw -> roll (exact |y/x|
       roll Jacobian weighting, zero MLP cheating, fails safe to exact 0 deg on camera blackout).
    """

    def __init__(
        self,
        bev_ch: int = 128,
        img_ch: int = 128,
        corr_ch: int = 24,
        topk: int = 512,
        max_deg: float = 4.0,
        coarse_span_deg: float = 3.5,
        fine_span_deg: float = 1.0,
        n_ticks: int = 7,
        n_ticks_fine: int | None = None,
        coarse_init_scale: tuple[float, float, float] = (12.0, 12.0, 10.0),
        fine_init_scale: tuple[float, float, float] = (18.0, 18.0, 14.0),
    ) -> None:
        super().__init__()
        self.topk = int(topk)
        self.max_deg = float(max_deg)
        nt_f = int(n_ticks_fine if n_ticks_fine is not None else n_ticks)
        self.rad_proj = nn.Sequential(
            nn.Conv2d(bev_ch, corr_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(corr_ch),
        )
        self.img_proj = nn.Sequential(
            nn.Conv2d(img_ch, corr_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(corr_ch),
        )
        self.register_buffer("coarse_ticks", torch.linspace(-coarse_span_deg, coarse_span_deg, n_ticks, dtype=torch.float32), persistent=False)
        self.register_buffer("fine_ticks", torch.linspace(-fine_span_deg, fine_span_deg, nt_f, dtype=torch.float32), persistent=False)
        # Separate learned sharpness per axis & stage: [pitch, yaw, roll]
        self.logit_scale_coarse = nn.Parameter(torch.tensor(list(coarse_init_scale), dtype=torch.float32))
        self.logit_scale_fine = nn.Parameter(torch.tensor(list(fine_init_scale), dtype=torch.float32))

    def _sweep_axis(
        self,
        axis: str,
        ticks: torch.Tensor,
        scale: torch.Tensor,
        yaw: torch.Tensor,
        pitch: torch.Tensor,
        roll: torch.Tensor,
        r2i_in: torch.Tensor,
        anc_k: torch.Tensor,
        fr_kn: torch.Tensor,
        fi_n: torch.Tensor,
        w_k: torch.Tensor,
        img_ok: torch.Tensor,
        img_hw: tuple[int, int],
    ) -> torch.Tensor:
        bsz, c_ch, k_pts = fr_kn.shape
        g = ticks.shape[0]
        h_img, w_img = float(img_hw[0]), float(img_hw[1])

        t_exp = ticks.view(1, g).expand(bsz, g)
        y_c = yaw.unsqueeze(1) + t_exp if axis == "yaw" else yaw.unsqueeze(1).expand(bsz, g)
        p_c = pitch.unsqueeze(1) + t_exp if axis == "pitch" else pitch.unsqueeze(1).expand(bsz, g)
        r_c = roll.unsqueeze(1) + t_exp if axis == "roll" else roll.unsqueeze(1).expand(bsz, g)

        r_corr = _build_extrinsic_rot_4x4(
            y_c.reshape(-1), p_c.reshape(-1), r_c.reshape(-1), inverse=True
        ).view(bsz, g, 4, 4)
        r2i_c = r2i_in.float().unsqueeze(1) @ r_corr  # [B, G, 4, 4]
        pts = anc_k.unsqueeze(1).expand(bsz, g, k_pts, 4)
        proj = torch.matmul(pts, r2i_c.transpose(-1, -2))  # [B, G, K, 4]
        d = proj[..., 2]
        sd = d.clamp(min=1e-3)
        u = proj[..., 0] / sd
        v = proj[..., 1] / sd
        valid = ((d > 1.5) & (u >= 0.0) & (u <= w_img - 1.0) & (v >= 0.0) & (v <= h_img - 1.0)).float()
        grid = torch.stack([2.0 * u / max(w_img - 1.0, 1.0) - 1.0, 2.0 * v / max(h_img - 1.0, 1.0) - 1.0], dim=-1)
        grid = grid.view(bsz * g, 1, k_pts, 2)

        fi_rep = fi_n.unsqueeze(1).expand(-1, g, -1, -1, -1).reshape(bsz * g, c_ch, fi_n.shape[2], fi_n.shape[3])
        fi_s = safe_grid_sample_fp32(fi_rep, grid).view(bsz, g, c_ch, k_pts)
        cos_sim = (fi_s * fr_kn.unsqueeze(1)).sum(dim=2)  # [B, G, K]
        wv = w_k.unsqueeze(1) * valid
        denom = wv.sum(dim=-1).clamp(min=1e-3)
        corr = (cos_sim * wv).sum(dim=-1) / denom  # [B, G]

        # Zero out correlation & output delta when camera is completely blacked out -> exact IEEE-754 0.0 deg
        corr = corr * img_ok
        prob = F.softmax(corr * scale.clamp(1.0, 40.0), dim=-1)
        delta = (prob * t_exp).sum(dim=-1) * img_ok.squeeze(-1)
        return delta

    def forward(
        self,
        f_r: torch.Tensor,
        f_img_p: torch.Tensor,
        r2i_in: torch.Tensor,
        anchors_mid: torch.Tensor,
        img_hw: tuple[int, int],
        raw_img_ok: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, _, hb, wb = f_r.shape
        hw = hb * wb
        k_pts = min(self.topk, hw)

        fr_c = self.rad_proj(f_r).float()  # [B, C, H, W]
        c_ch = fr_c.shape[1]
        fr_flat = fr_c.view(bsz, c_ch, hw)
        fr_norm = fr_flat.norm(dim=1)  # [B, HW]
        top_vals, top_idx = torch.topk(fr_norm, k=k_pts, dim=1, sorted=False)  # [B, K]

        idx_c = top_idx.unsqueeze(1).expand(bsz, c_ch, k_pts)
        fr_k = F.normalize(torch.gather(fr_flat, 2, idx_c), dim=1, eps=1e-5)  # [B, C, K]
        anc_flat = anchors_mid.to(device=r2i_in.device, dtype=torch.float32).reshape(1, hw, 4).expand(bsz, -1, -1)
        anc_k = torch.gather(anc_flat, 1, top_idx.unsqueeze(-1).expand(bsz, k_pts, 4))  # [B, K, 4]

        w_base = (top_vals.detach() / top_vals.detach().mean(dim=-1, keepdim=True).clamp(min=1e-4)).clamp(max=3.0)
        # Physics-exact roll Jacobian weight: |y / max(x, 4.0)| emphasizes left/right off-axis pillars
        roll_jac = (anc_k[..., 1].abs() / anc_k[..., 0].clamp(min=4.0)).clamp(min=0.05, max=1.5)
        w_roll = w_base * (roll_jac / roll_jac.mean(dim=-1, keepdim=True).clamp(min=1e-4)).clamp(max=3.0)

        fi_n = F.normalize(self.img_proj(f_img_p).float(), dim=1, eps=1e-5)
        if raw_img_ok is not None:
            img_ok = raw_img_ok.detach().float().view(bsz, 1)
        else:
            img_energy = f_img_p.detach().float().abs().mean(dim=(1, 2, 3), keepdim=False)
            img_ok = (img_energy > 1e-4).float().unsqueeze(-1)  # [B, 1]

        yaw = r2i_in.new_zeros(bsz, dtype=torch.float32)
        pitch = r2i_in.new_zeros(bsz, dtype=torch.float32)
        roll = r2i_in.new_zeros(bsz, dtype=torch.float32)

        # Stage 1: Coarse sweep (pitch -> yaw -> roll)
        sc_c = self.logit_scale_coarse.float()
        pitch = (pitch + self._sweep_axis("pitch", self.coarse_ticks, sc_c[0], yaw, pitch, roll, r2i_in, anc_k, fr_k, fi_n, w_base, img_ok, img_hw)).clamp(-self.max_deg, self.max_deg)
        yaw = (yaw + self._sweep_axis("yaw", self.coarse_ticks, sc_c[1], yaw, pitch, roll, r2i_in, anc_k, fr_k, fi_n, w_base, img_ok, img_hw)).clamp(-self.max_deg, self.max_deg)
        roll = (roll + self._sweep_axis("roll", self.coarse_ticks, sc_c[2], yaw, pitch, roll, r2i_in, anc_k, fr_k, fi_n, w_roll, img_ok, img_hw)).clamp(-self.max_deg, self.max_deg)
        so3_coarse = torch.stack([yaw, pitch, roll], dim=-1)

        # Stage 2: Fine sweep (pitch -> yaw -> roll)
        sc_f = self.logit_scale_fine.float()
        pitch = (pitch + self._sweep_axis("pitch", self.fine_ticks, sc_f[0], yaw, pitch, roll, r2i_in, anc_k, fr_k, fi_n, w_base, img_ok, img_hw)).clamp(-self.max_deg, self.max_deg)
        yaw = (yaw + self._sweep_axis("yaw", self.fine_ticks, sc_f[1], yaw, pitch, roll, r2i_in, anc_k, fr_k, fi_n, w_base, img_ok, img_hw)).clamp(-self.max_deg, self.max_deg)
        roll = (roll + self._sweep_axis("roll", self.fine_ticks, sc_f[2], yaw, pitch, roll, r2i_in, anc_k, fr_k, fi_n, w_roll, img_ok, img_hw)).clamp(-self.max_deg, self.max_deg)
        so3_pred_deg = torch.stack([yaw, pitch, roll], dim=-1)

        r_corr = _build_extrinsic_rot_4x4(yaw, pitch, roll, inverse=True)
        r2i_corr = (r2i_in.float() @ r_corr).to(r2i_in.dtype)
        return r2i_corr, so3_pred_deg, so3_coarse


class RGCBEVFusion(nn.Module):
    """Module 2: Reliability-Gated & Calibration-Tolerant Cross-Modal BEV Fusion (RGC-Fusion).

    Supports controlled ablations & fair baseline configurations via mode flags:
    - mode="rgc_fusion": full proposed method (bounded offset + depth agreement + inverse-variance reliability gate)
    - mode="bevfusion": rigid projection + plain concat/conv (no offset, no reliability gate)
    - mode="rcfusion": TIM'23 interactive channel-spatial BEV fusion (no offset, no physical quality gate)
    - mode="lxl": T-IV'24 radar-occupancy-guided depth-weighted image BEV lifting + concat
    """

    def __init__(
        self,
        bev_ch: int = 128,
        img_ch: int = 128,
        pc_range: tuple[float, ...] = (0.0, -16.0, -2.0, 72.0, 16.0, 7.6),
        bev_hw: tuple[int, int] = (40, 90),
        img_hw: tuple[int, int] = (384, 768),
        height_anchors: int = 4,
        local_offset_max_px: float = 16.0,
        temperature: float = 1.0,
        use_local_offset: bool = True,
        use_inverse_variance_gating: bool = True,
        mode: str = "rgc_fusion",
        use_prob_depth_lift: bool = False,
        depth_max_m: float = 72.0,
        use_height_concat: bool = False,
        use_cm_offset: bool = False,
        use_fixed_gate_with_res: bool = False,
        use_so3_calib: bool = False,
        so3_max_deg: float = 4.0,
        so3_mode: str = "v1",
        so3_coarse_span_deg: float | None = None,
        so3_fine_span_deg: float | None = None,
        so3_n_ticks: int | None = None,
        use_raw_blackout_guard: bool = False,
        use_spatial_patch_gate: bool = False,
    ) -> None:
        super().__init__()
        self.bev_ch = bev_ch
        self.img_hw = img_hw
        self.height_anchors = height_anchors
        self.temperature = float(temperature)
        self.mode = mode
        self.use_local_offset = use_local_offset and (mode == "rgc_fusion")
        self.use_inverse_variance_gating = use_inverse_variance_gating and (mode == "rgc_fusion")
        self.use_prob_depth_lift = bool(use_prob_depth_lift)
        self.depth_max_m = float(depth_max_m)
        self.use_height_concat = bool(use_height_concat)
        self.use_cm_offset = bool(use_cm_offset) and self.use_local_offset
        self.use_fixed_gate_with_res = bool(use_fixed_gate_with_res) and (mode == "rgc_fusion")
        self.use_so3_calib = bool(use_so3_calib) and (mode == "rgc_fusion")
        self.so3_mode = str(so3_mode)
        self.use_raw_blackout_guard = bool(use_raw_blackout_guard) or (self.so3_mode == "factorized_v2")
        self.use_spatial_patch_gate = bool(use_spatial_patch_gate)

        # Normalize pixel search radius to [-1, 1] grid coordinates
        self.register_buffer(
            "delta_max_norm",
            torch.tensor([2.0 * local_offset_max_px / max(img_hw[1] - 1, 1), 2.0 * local_offset_max_px / max(img_hw[0] - 1, 1)], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "anchors_4d",
            _build_bev_3d_anchors(pc_range, bev_hw[0], bev_hw[1], height_anchors),
            persistent=False,
        )

        self.img_proj = ConvBNAct(img_ch, bev_ch, k=1, s=1, p=0) if img_ch != bev_ch else nn.Identity()
        if self.use_so3_calib:
            if self.so3_mode == "factorized_v2":
                # v18c fix: widen coarse search +-3.5 -> +-5.0 deg (9 ticks), sharpen init scales,
                # max_deg >= 6.0 deg to eliminate asymmetric high-angle softmax shrinkage.
                self.so3_calibrator: nn.Module | None = FactorizedSO3Calibrator(
                    bev_ch=bev_ch,
                    img_ch=bev_ch,
                    max_deg=max(float(so3_max_deg), 6.0),
                    coarse_span_deg=float(so3_coarse_span_deg if so3_coarse_span_deg is not None else 5.0),
                    fine_span_deg=float(so3_fine_span_deg if so3_fine_span_deg is not None else 1.25),
                    n_ticks=int(so3_n_ticks if so3_n_ticks is not None else 9),
                    n_ticks_fine=9,
                    coarse_init_scale=(16.0, 16.0, 14.0),
                    fine_init_scale=(22.0, 22.0, 18.0),
                )
            elif self.so3_mode == "factorized":
                self.so3_calibrator = FactorizedSO3Calibrator(bev_ch=bev_ch, img_ch=bev_ch, max_deg=so3_max_deg)
            else:
                self.so3_calibrator = SO3CorrelationCalibrator(bev_ch=bev_ch, img_ch=bev_ch, max_deg=so3_max_deg)
        else:
            self.so3_calibrator = None

        # Height-preserving vertical slice fusion (eliminates z-averaging blur that kills 3D z/h accuracy!)
        if self.use_height_concat:
            slice_ch = max(16, bev_ch // max(4, (height_anchors + 1) // 2))
            self.slice_reduce = ConvBNAct(bev_ch, slice_ch, k=1, s=1, p=0)
            self.height_fuse = nn.Sequential(
                ConvBNAct(slice_ch * height_anchors, bev_ch, k=1, s=1, p=0),
                nn.Conv2d(bev_ch, bev_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(bev_ch),
            )
            nn.init.zeros_(self.height_fuse[-1].weight)
            nn.init.zeros_(self.height_fuse[-1].bias)
        else:
            self.slice_reduce = None
            self.height_fuse = None

        if self.use_local_offset:
            off_in_ch = (bev_ch * 2) if self.use_cm_offset else bev_ch
            self.offset_head = nn.Sequential(
                ConvBNAct(off_in_ch, 64, k=3, s=1, p=1),
                nn.Conv2d(64, 2 * height_anchors, kernel_size=1),
            )
            # Zero-init so epoch 0 starts at exact nominal calibration
            nn.init.zeros_(self.offset_head[-1].weight)
            nn.init.zeros_(self.offset_head[-1].bias)
        else:
            self.offset_head = None

        if mode == "rgc_fusion":
            self.psi_r = nn.Conv2d(bev_ch + 1, 1, kernel_size=1)
            self.psi_c = nn.Conv2d(bev_ch + 1, 1, kernel_size=1)
            self.res_fuse = nn.Sequential(
                ConvBNAct(bev_ch * 2, bev_ch, k=1, s=1, p=0),
                ConvBNAct(bev_ch, bev_ch, k=3, s=1, p=1, groups=bev_ch),
                nn.Conv2d(bev_ch, bev_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(bev_ch),
            )
            self.gamma = nn.Parameter(torch.tensor(0.1))
            if not self.use_inverse_variance_gating and not self.use_fixed_gate_with_res:
                self.plain_fuse = ConvBNAct(bev_ch * 2, bev_ch, k=3, s=1, p=1)
        elif mode == "rcfusion":
            # TIM'23 RCFusion-style interactive channel-spatial attention fusion
            self.se_r = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(bev_ch * 2, bev_ch, 1), nn.Sigmoid())
            self.se_c = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(bev_ch * 2, bev_ch, 1), nn.Sigmoid())
            self.spatial_attn = nn.Sequential(nn.Conv2d(bev_ch * 2, 1, 3, padding=1), nn.Sigmoid())
            self.out_conv = ConvBNAct(bev_ch * 2, bev_ch, k=3, s=1, p=1)
        elif mode == "lxl":
            # T-IV'24 LXL-style radar-occupancy guided image depth weighting + BEV fusion
            self.occ_head = nn.Sequential(ConvBNAct(bev_ch, 32, 3, 1, 1), nn.Conv2d(32, height_anchors, 1))
            self.out_conv = ConvBNAct(bev_ch * 2, bev_ch, k=3, s=1, p=1)
        else:
            # BEVFusion-RC rigid concat fusion
            self.out_conv = ConvBNAct(bev_ch * 2, bev_ch, k=3, s=1, p=1)

    @staticmethod
    def _compute_raw_img_ok_and_patch_map(
        image_01: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact pre-BN camera liveness & local spatial patch-reliability map (0 FLOP backbone cost)."""
        img_f = image_01.detach().float()
        amax = img_f.amax(dim=(1, 2, 3))
        std = img_f.std(dim=(1, 2, 3))
        raw_img_ok = ((amax > 1e-3) & (std > 1e-3)).float()  # [B]

        # Per-patch local luminance & texture variance pooled at feature map scale
        lum = img_f.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        lum_ds = F.interpolate(lum, size=target_hw, mode="area")
        mean_l = F.avg_pool2d(lum_ds, kernel_size=7, stride=1, padding=3)
        sq_l = F.avg_pool2d(lum_ds * lum_ds, kernel_size=7, stride=1, padding=3)
        local_std = (sq_l - mean_l * mean_l).clamp(min=0.0).sqrt()
        # Smooth differentiable gate: 0.0001 on pure-black/flat-gray occluded patches, >95% on clean natural scenes
        patch_ok = torch.sigmoid((mean_l - 0.010) * 400.0) * torch.sigmoid((local_std - 0.0020) * 2000.0)
        patch_ok = patch_ok * raw_img_ok.view(-1, 1, 1, 1)
        return raw_img_ok, patch_ok

    def _lift_camera_to_bev(
        self,
        f_r: torch.Tensor,
        f_img: torch.Tensor,
        q_cam: torch.Tensor,
        pred_depth: torch.Tensor,
        radar2image: torch.Tensor,
        depth_logits: torch.Tensor | None = None,
        raw_img_ok: torch.Tensor | None = None,
        patch_ok_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        bsz, _, hb, wb = f_r.shape
        kz = self.height_anchors
        f_img_p = self.img_proj(f_img)  # [B, C, H8, W8]

        so3_pred_deg: torch.Tensor | None = None
        so3_coarse_deg: torch.Tensor | None = None
        if self.so3_calibrator is not None:
            if isinstance(self.so3_calibrator, FactorizedSO3Calibrator):
                so3_out = self.so3_calibrator(
                    f_r, f_img_p, radar2image, self.anchors_4d[kz // 2], self.img_hw, raw_img_ok=raw_img_ok
                )
            else:
                so3_out = self.so3_calibrator(f_r, f_img_p, radar2image, self.anchors_4d[kz // 2], self.img_hw)
            if len(so3_out) == 3:
                r2i_use, so3_pred_deg, so3_coarse_deg = so3_out
            else:
                r2i_use, so3_pred_deg = so3_out
        else:
            r2i_use = radar2image

        norm_uv, depth_anchor, valid_mask = project_bev_anchors_to_norm_grid(
            self.anchors_4d, r2i_use, self.img_hw
        )  # [B, K_z, H_b, W_b, 2]

        if self.offset_head is not None:
            if self.use_cm_offset:
                # Cross-modal offset sees BOTH radar f_r and nominal drifted camera f_c_nom!
                mid_k = kz // 2
                f_nom_mid = safe_grid_sample_fp32(f_img_p, norm_uv[:, mid_k])
                off_in = torch.cat([f_r, f_nom_mid], dim=1)
            else:
                off_in = f_r
            raw_off = self.offset_head(off_in).view(bsz, kz, 2, hb, wb).permute(0, 1, 3, 4, 2)  # [B, K_z, H_b, W_b, 2]
            delta_uv = torch.tanh(raw_off) * self.delta_max_norm.to(dtype=raw_off.dtype).view(1, 1, 1, 1, 2)
            sample_uv = (norm_uv + delta_uv.float()).clamp(-1.05, 1.05)
        else:
            sample_uv = norm_uv

        # Pack [f_img_p, q_cam, pred_depth (, patch_ok_map)] into one single fp32-guarded grid_sample call!
        c_feat = f_img_p.shape[1]
        pack_list = [f_img_p, q_cam, pred_depth]
        extra_c = 2
        if patch_ok_map is not None:
            pack_list.append(patch_ok_map.to(dtype=f_img_p.dtype))
            extra_c = 3
        packed_img = torch.cat(pack_list, dim=1)  # [B, C+extra_c, H8, W8]
        # Reshape batch*K_z to run ONE vectorized grid_sample (100% static TRT shape!)
        packed_rep = packed_img.unsqueeze(1).expand(-1, kz, -1, -1, -1).reshape(bsz * kz, c_feat + extra_c, f_img_p.shape[2], f_img_p.shape[3])
        grid_flat = sample_uv.reshape(bsz * kz, hb, wb, 2)
        sampled = safe_grid_sample_fp32(packed_rep, grid_flat).view(bsz, kz, c_feat + extra_c, hb, wb)

        f_c_all = sampled[:, :, :c_feat]                  # [B, K_z, C, H_b, W_b]
        q_c_all = sampled[:, :, c_feat : c_feat + 1]      # [B, K_z, 1, H_b, W_b]
        d_c_all = sampled[:, :, c_feat + 1 : c_feat + 2]  # [B, K_z, 1, H_b, W_b]
        p_ok_all = sampled[:, :, c_feat + 2 : c_feat + 3] if patch_ok_map is not None else None

        valid_5d = valid_mask.unsqueeze(2).to(f_c_all.dtype)  # [B, K_z, 1, H_b, W_b]

        # Depth-consistency weighting across height anchors:
        # When use_prob_depth_lift=True and depth_logits exist, linearly interpolate exact P(d=d_anchor|u,v)
        # (eliminates empty-air E[depth] ghosting between foreground cars and background walls!)
        depth_diff = (d_c_all - depth_anchor.unsqueeze(2).to(f_c_all.dtype)).abs()
        if self.use_prob_depth_lift and depth_logits is not None:
            d_bins, h_d, w_d = depth_logits.shape[1], depth_logits.shape[2], depth_logits.shape[3]
            d_probs = F.softmax(depth_logits.float(), dim=1)  # [B, D, H, W]
            # Exact-math trilinear (bilinear in u,v + linear in depth bin d) 8-corner scalar gather.
            # Replaces 48*K_z-channel grid_sample + 300MB HBM tensor with 8 scalar gathers (zero retraining!).
            u_f = (sample_uv[..., 0].float() + 1.0) * (0.5 * max(w_d - 1, 1))
            v_f = (sample_uv[..., 1].float() + 1.0) * (0.5 * max(h_d - 1, 1))
            u0 = torch.floor(u_f)
            v0 = torch.floor(v_f)
            fu = u_f - u0
            fv = v_f - v0
            u0_i = u0.long()
            v0_i = v0.long()
            u1_i = u0_i + 1
            v1_i = v0_i + 1
            m_u0 = (u0_i >= 0) & (u0_i < w_d)
            m_u1 = (u1_i >= 0) & (u1_i < w_d)
            m_v0 = (v0_i >= 0) & (v0_i < h_d)
            m_v1 = (v1_i >= 0) & (v1_i < h_d)
            u0_c = u0_i.clamp(0, w_d - 1)
            u1_c = u1_i.clamp(0, w_d - 1)
            v0_c = v0_i.clamp(0, h_d - 1)
            v1_c = v1_i.clamp(0, h_d - 1)

            w00 = ((1.0 - fu) * (1.0 - fv)) * (m_u0 & m_v0).float()
            w10 = (fu * (1.0 - fv)) * (m_u1 & m_v0).float()
            w01 = ((1.0 - fu) * fv) * (m_u0 & m_v1).float()
            w11 = (fu * fv) * (m_u1 & m_v1).float()

            d_pos = ((depth_anchor.float() - 2.0) / max(self.depth_max_m - 2.0, 1.0) * (d_bins - 1)).clamp(0.0, float(d_bins - 1) - 1e-3)
            d0 = torch.floor(d_pos).long()
            frac = d_pos - d0.float()
            d1 = (d0 + 1).clamp(max=d_bins - 1)

            hw_d = h_d * w_d
            dp_flat = d_probs.view(bsz, d_bins * hw_d)
            off_d0 = (d0 * hw_d).view(bsz, -1)
            off_d1 = (d1 * hw_d).view(bsz, -1)
            idx00 = (v0_c * w_d + u0_c).view(bsz, -1)
            idx10 = (v0_c * w_d + u1_c).view(bsz, -1)
            idx01 = (v1_c * w_d + u0_c).view(bsz, -1)
            idx11 = (v1_c * w_d + u1_c).view(bsz, -1)

            p_d0 = (
                dp_flat.gather(1, off_d0 + idx00) * w00.view(bsz, -1)
                + dp_flat.gather(1, off_d0 + idx10) * w10.view(bsz, -1)
                + dp_flat.gather(1, off_d0 + idx01) * w01.view(bsz, -1)
                + dp_flat.gather(1, off_d0 + idx11) * w11.view(bsz, -1)
            )
            p_d1 = (
                dp_flat.gather(1, off_d1 + idx00) * w00.view(bsz, -1)
                + dp_flat.gather(1, off_d1 + idx10) * w10.view(bsz, -1)
                + dp_flat.gather(1, off_d1 + idx01) * w01.view(bsz, -1)
                + dp_flat.gather(1, off_d1 + idx11) * w11.view(bsz, -1)
            )
            frac_f = frac.view(bsz, -1)
            p_anchor = (p_d0 * (1.0 - frac_f) + p_d1 * frac_f).clamp(0.0, 1.0).view(bsz, kz, 1, hb, wb).to(f_c_all.dtype)
            # Scale up sharply (mean uniform p ~ 1/48) + mild expected-depth fallback
            h_weights = (p_anchor * 12.0 + 0.15 * torch.exp(-0.08 * depth_diff)) * valid_5d
        elif self.mode == "lxl":
            occ_w = torch.sigmoid(self.occ_head(f_r)).unsqueeze(2)
            h_weights = torch.exp(-0.08 * depth_diff) * occ_w * valid_5d
        else:
            h_weights = torch.exp(-0.10 * depth_diff) * valid_5d

        w_sum = h_weights.sum(dim=1).clamp(min=1e-5)  # [B, 1, H_b, W_b]
        h_norm = h_weights / w_sum.unsqueeze(1)  # [B, K_z, 1, H_b, W_b]
        any_valid = (valid_5d.sum(dim=1) > 0).to(f_c_all.dtype)

        f_c = (f_c_all * h_norm).sum(dim=1) * any_valid
        u_c = (q_c_all * h_norm).sum(dim=1) * any_valid
        p_ok_bev = ((p_ok_all * h_norm).sum(dim=1) * any_valid).clamp(0.0, 1.0) if p_ok_all is not None else None
        if self.slice_reduce is not None and self.height_fuse is not None:
            weighted_slices = (f_c_all * h_norm).reshape(bsz * kz, c_feat, hb, wb)
            red = self.slice_reduce(weighted_slices).view(bsz, kz * self.slice_reduce.conv.out_channels, hb, wb)
            f_c = (f_c + self.height_fuse(red)) * any_valid
        elif self.use_prob_depth_lift and depth_logits is not None:
            # Blend weighted-mean with peak-weighted response across height anchors
            f_c = 0.85 * f_c + 0.15 * (f_c_all * valid_5d).amax(dim=1) * any_valid
        return f_c, u_c, so3_pred_deg, so3_coarse_deg, r2i_use, p_ok_bev

    def forward(
        self,
        f_r: torch.Tensor,
        u_r: torch.Tensor,
        f_img: torch.Tensor,
        q_cam: torch.Tensor,
        pred_depth: torch.Tensor,
        radar2image: torch.Tensor,
        depth_logits: torch.Tensor | None = None,
        image_01: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        raw_img_ok: torch.Tensor | None = None
        patch_ok_map: torch.Tensor | None = None
        if image_01 is not None and (self.use_raw_blackout_guard or self.use_spatial_patch_gate):
            raw_ok_full, patch_map_full = self._compute_raw_img_ok_and_patch_map(
                image_01, (f_img.shape[2], f_img.shape[3])
            )
            if self.use_raw_blackout_guard:
                raw_img_ok = raw_ok_full
            if self.use_spatial_patch_gate:
                patch_ok_map = patch_map_full

        f_c, u_c, so3_pred_deg, so3_coarse_deg, r2i_use, p_ok_bev = self._lift_camera_to_bev(
            f_r, f_img, q_cam, pred_depth, radar2image,
            depth_logits=depth_logits,
            raw_img_ok=raw_img_ok,
            patch_ok_map=patch_ok_map,
        )

        # Pre-BN camera blackout / spatial occluded-patch masking eliminates Conv+BN bias poisoning!
        cam_mask: torch.Tensor | None = None
        if p_ok_bev is not None:
            cam_mask = p_ok_bev.to(dtype=f_c.dtype)
        if raw_img_ok is not None:
            rm = raw_img_ok.to(dtype=f_c.dtype).view(-1, 1, 1, 1)
            cam_mask = rm if cam_mask is None else (cam_mask * rm)
        if cam_mask is not None:
            f_c = f_c * cam_mask
            u_c = u_c * cam_mask

        if self.mode == "rgc_fusion":
            if self.use_inverse_variance_gating:
                psi_r = self.psi_r(torch.cat([f_r, u_r], dim=1))
                psi_c = self.psi_c(torch.cat([f_c, u_c], dim=1))
                gates = F.softmax(torch.cat([psi_r, psi_c], dim=1) / self.temperature, dim=1)
                g_r = gates[:, 0:1]
                g_c = gates[:, 1:2]
                if cam_mask is not None:
                    g_c = g_c * cam_mask
                    g_r = 1.0 - g_c
                res = self.res_fuse(torch.cat([f_r * u_r, f_c * u_c], dim=1))
                if cam_mask is not None:
                    # Smoothly attenuate cross-modal residual when patch/camera is dead so zero-image biases cannot leak
                    res = res * cam_mask
                f_fuse = g_r * f_r + g_c * f_c + self.gamma * res
            elif self.use_fixed_gate_with_res:
                # Pure single-factor gate ablation: retains identical res_fuse + gamma, fixes g_r = g_c = 0.5
                g_r = torch.full_like(u_r, 0.5)
                g_c = torch.full_like(u_c, 0.5)
                res = self.res_fuse(torch.cat([f_r, f_c], dim=1))
                f_fuse = g_r * f_r + g_c * f_c + self.gamma * res
            else:
                f_fuse = self.plain_fuse(torch.cat([f_r, f_c], dim=1))
                g_r = torch.full_like(u_r, 0.5)
                g_c = torch.full_like(u_c, 0.5)
        elif self.mode == "rcfusion":
            cat = torch.cat([f_r, f_c], dim=1)
            wr = self.se_r(cat)
            wc = self.se_c(cat)
            sp = self.spatial_attn(cat)
            f_fuse = self.out_conv(torch.cat([f_r * wr * sp, f_c * wc * sp], dim=1))
            g_r = torch.full_like(u_r, 0.5)
            g_c = torch.full_like(u_c, 0.5)
        else:
            # BEVFusion-RC / LXL-Rep
            f_fuse = self.out_conv(torch.cat([f_r, f_c], dim=1))
            g_r = torch.full_like(u_r, 0.5)
            g_c = torch.full_like(u_c, 0.5)

        out = {"f_fuse": f_fuse, "g_r": g_r, "g_c": g_c, "u_r": u_r, "u_c": u_c, "r2i_corr": r2i_use}
        if so3_pred_deg is not None:
            out["so3_pred_deg"] = so3_pred_deg
        if so3_coarse_deg is not None:
            out["so3_coarse_deg"] = so3_coarse_deg
        if cam_mask is not None:
            out["cam_valid_mask"] = cam_mask
        return out
