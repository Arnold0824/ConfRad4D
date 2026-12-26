"""Numerical parity & latency benchmark: fused CUDA UG-Vernier vs PyTorch reference."""
from __future__ import annotations

import time
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.z_refiner import UGVernierRefiner
from src.ops import load_ug_vernier_cuda, ug_vernier_radar_features


def main() -> None:
    torch.manual_seed(20261215)
    device = torch.device("cuda:0")
    lib = load_ug_vernier_cuda(verbose=True)
    if lib is None:
        raise RuntimeError("CUDA library failed to compile")

    refiner = UGVernierRefiner().to(device).eval()

    for bsz, m_prop, n_pts in [(1, 150, 2048), (4, 150, 2048), (16, 150, 2048)]:
        proposals = torch.empty((bsz, m_prop, 7), device=device, dtype=torch.float32)
        proposals[..., 0] = torch.empty((bsz, m_prop), device=device).uniform_(4.0, 45.0)
        proposals[..., 1] = torch.empty((bsz, m_prop), device=device).uniform_(-20.0, 20.0)
        proposals[..., 2] = torch.empty((bsz, m_prop), device=device).uniform_(-1.5, 0.5)
        proposals[..., 3] = torch.empty((bsz, m_prop), device=device).uniform_(0.6, 4.5)
        proposals[..., 4] = torch.empty((bsz, m_prop), device=device).uniform_(0.5, 2.2)
        proposals[..., 5] = torch.empty((bsz, m_prop), device=device).uniform_(1.2, 2.2)
        proposals[..., 6] = torch.empty((bsz, m_prop), device=device).uniform_(-3.14, 3.14)

        raw_points = torch.randn((bsz, n_pts, 7), device=device, dtype=torch.float32)
        raw_points[..., 0] = torch.empty((bsz, n_pts), device=device).uniform_(0.0, 51.2)
        raw_points[..., 1] = torch.empty((bsz, n_pts), device=device).uniform_(-25.6, 25.6)
        raw_points[..., 2] = torch.empty((bsz, n_pts), device=device).uniform_(-3.0, 2.0)
        raw_points[:, :100, :3] = proposals[:, :10, None, :3].repeat(1, 1, 10, 1).reshape(bsz, 100, 3) + 0.4 * torch.randn((bsz, 100, 3), device=device)
        pt_mask = torch.rand((bsz, n_pts), device=device) > 0.08

        with torch.no_grad():
            ref_hyp, ref_col = refiner._radar_gaussian_vernier_features(proposals, raw_points, pt_mask)
            cu_hyp, cu_col = ug_vernier_radar_features(proposals, raw_points, pt_mask, refiner.dz_grid)

        diff_hyp = (ref_hyp - cu_hyp).abs().max().item()
        diff_col = (ref_col - cu_col).abs().max().item()
        mean_hyp = (ref_hyp - cu_hyp).abs().mean().item()
        mean_col = (ref_col - cu_col).abs().mean().item()

        torch.cuda.synchronize()
        for _ in range(10):
            with torch.no_grad():
                refiner._radar_gaussian_vernier_features(proposals, raw_points, pt_mask)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            with torch.no_grad():
                refiner._radar_gaussian_vernier_features(proposals, raw_points, pt_mask)
        torch.cuda.synchronize()
        pt_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

        for _ in range(10):
            ug_vernier_radar_features(proposals, raw_points, pt_mask, refiner.dz_grid)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            ug_vernier_radar_features(proposals, raw_points, pt_mask, refiner.dz_grid)
        torch.cuda.synchronize()
        cu_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

        print(
            f"[B={bsz:2d}, M={m_prop}, N={n_pts}] "
            f"max|Δhyp|={diff_hyp:.2e} (mean={mean_hyp:.2e}) | "
            f"max|Δcol|={diff_col:.2e} (mean={mean_col:.2e}) | "
            f"PyTorch={pt_ms:.3f} ms vs CUDA={cu_ms:.3f} ms | "
            f"SPEEDUP={pt_ms / cu_ms:.2f}x"
        )


if __name__ == "__main__":
    main()
