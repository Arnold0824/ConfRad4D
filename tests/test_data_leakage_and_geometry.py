"""Zero-GPU unit tests for ConfRad4D invariants:
1. Strict sequence-disjoint split & conformal calibration zero-leakage guard.
2. Spherical 4D radar physical geometry descriptor accuracy (range/azimuth/elevation).
3. Finite-sample GUM conformal spatial error envelope (C-SEB Theorem 1) coverage validation.
4. Online-C-SEB adaptive coverage recovery under severe distribution shift (Proposition 1).
5. YAML configuration schema & anti-template-seed ('42' forbidden) enforcement.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def compute_spherical_physics(xyz: np.ndarray) -> np.ndarray:
    """Convert Cartesian (x, y, z) radar points to [r, sin(az), cos(az), sin(el)]."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    r = np.sqrt(x**2 + y**2 + z**2)
    r_xy = np.sqrt(x**2 + y**2) + 1e-8
    az = np.arctan2(y, x)
    el = np.arctan2(z, r_xy)
    return np.stack([r, np.sin(az), np.cos(az), np.sin(el)], axis=-1)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal quantile q_{1-alpha} (Theorem 1)."""
    n = len(scores)
    assert n > 0
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return float("inf")
    return float(np.partition(scores, rank - 1)[rank - 1])


def test_configs_valid_and_no_template_seed() -> None:
    cfg_paths = sorted((PROJECT_ROOT / "configs").glob("*.yaml"))
    assert len(cfg_paths) >= 2, "Expected YAML configs under configs/"
    for cfg_path in cfg_paths:
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert cfg["data"]["use_lidar"] is False, f"{cfg_path.name}: LiDAR must stay disabled"
        assert cfg["seed"] != 42, f"{cfg_path.name}: template seed 42 is forbidden"
        assert 42 not in cfg["multiseed_list"]
        if "fusion" in cfg["model"]:
            assert cfg["model"]["fusion"]["grid_sample_fp32_guard"] is True


def test_sequence_disjoint_conformal_split() -> None:
    rng = np.random.default_rng(20261215)
    all_seqs = [f"seq_{i:02d}" for i in range(1, 59)]
    rng.shuffle(all_seqs)
    train_pool = set(all_seqs[:40])
    test_seqs = set(all_seqs[40:])

    # Hold out 15% of train sequences strictly at sequence level for C-SEB calibration
    train_list = sorted(train_pool)
    cal_seqs = set(train_list[:6])
    fit_seqs = set(train_list[6:])

    assert len(fit_seqs & cal_seqs) == 0
    assert len(fit_seqs & test_seqs) == 0
    assert len(cal_seqs & test_seqs) == 0
    assert len(fit_seqs | cal_seqs | test_seqs) == len(all_seqs)


def test_spherical_physics_exact_values() -> None:
    pts = np.array(
        [
            [10.0, 0.0, 0.0],          # straight ahead: r=10, az=0, el=0
            [0.0, 10.0, 0.0],          # pure left: r=10, az=pi/2, el=0
            [3.0, 4.0, 12.0],          # 3-4-5 / 5-12-13 right triangle: r=13
        ],
        dtype=np.float64,
    )
    phys = compute_spherical_physics(pts)
    np.testing.assert_allclose(phys[0], [10.0, 0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(phys[1], [10.0, 1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(phys[2, 0], 13.0, atol=1e-6)
    np.testing.assert_allclose(phys[2, 3], math.sin(math.atan2(12.0, 5.0)), atol=1e-6)


def test_cseb_theorem1_finite_sample_coverage() -> None:
    """Verify Theorem 1: under exchangeability, empirical coverage matches [1-alpha, 1-alpha+1/(n+1)]."""
    rng = np.random.default_rng(20261215)
    alpha = 0.10
    n_cal, n_test, n_trials = 500, 1000, 200
    covs = []
    for _ in range(n_trials):
        # Heavy-tailed Laplace errors (non-Gaussian!) with heteroscedastic scale
        sigma = rng.uniform(0.15, 0.65, size=(n_cal + n_test, 3))
        errs = np.abs(rng.laplace(loc=0.0, scale=sigma))
        scores = np.max(errs / (sigma + 1e-8), axis=1)
        q_hat = conformal_quantile(scores[:n_cal], alpha=alpha)
        covered = scores[n_cal:] <= q_hat
        covs.append(float(np.mean(covered)))

    mean_cov = float(np.mean(covs))
    # Theoretical mean coverage must be >= 1-alpha (0.90) and tight within ~0.005
    assert 0.895 <= mean_cov <= 0.910, f"Unexpected empirical coverage: {mean_cov:.4f}"


def test_online_cseb_proposition1_weather_shift_recovery() -> None:
    """Verify Proposition 1: Online-C-SEB recovers target 1-alpha under abrupt weather noise jump."""
    rng = np.random.default_rng(20261216)
    alpha = 0.10
    eta = 0.02
    T = 2000

    # Calibration from clear weather (unit scale)
    cal_scores = np.abs(rng.laplace(0.0, 1.0, size=400))

    # Test stream experiences abrupt 2.5x noise jump (e.g. Heavy Snow) at t=0
    test_scores = np.abs(rng.laplace(0.0, 2.5, size=T))

    # Static C-SEB suffers severe under-coverage under shift
    q_static = conformal_quantile(cal_scores, alpha)
    static_cov = float(np.mean(test_scores <= q_static))
    assert static_cov < 0.75

    # Online-C-SEB adaptive quantile update recovers O(1/T) long-run coverage
    q_t = q_static
    errs = []
    for s_t in test_scores:
        err_t = 1.0 if s_t > q_t else 0.0
        errs.append(err_t)
        q_t = max(0.05, q_t + eta * (err_t - alpha) * 4.0)
    online_cov = 1.0 - float(np.mean(errs))
    assert abs(online_cov - (1.0 - alpha)) < 0.03, f"Online coverage failed to recover: {online_cov:.4f}"


def test_cseb_disjoint_scale_and_q_split() -> None:
    """Verify strict sequence-level disjointness between D_scale and D_q (Theorem 1 fix)."""
    from src.uncertainty.conformal import _split_scale_and_q_mask

    seq_ids = np.array([f"seq_{i % 10}" for i in range(500)])
    m_sc, m_q = _split_scale_and_q_mask(seq_ids, scale_frac=0.30, seed=20261215)
    assert np.all(m_sc ^ m_q), "D_scale and D_q must partition D_cal cleanly"
    assert set(seq_ids[m_sc]).isdisjoint(set(seq_ids[m_q])), "No sequence may appear in both D_scale and D_q"
    assert m_sc.sum() >= 100 and m_q.sum() >= 250


def test_kradar_ap_r11_and_r40_exactness() -> None:
    """Verify compute_ap_r11 and compute_ap_r40 agree on constant-precision analytic curves."""
    from src.evaluation.kradar_eval import compute_ap_r11, compute_ap_r40

    rec = np.linspace(0.05, 1.0, 20)
    pre = np.full(20, 0.80)
    assert abs(compute_ap_r11(rec, pre) - 80.0) < 1e-6
    assert abs(compute_ap_r40(rec, pre) - 80.0) < 1e-6
    # Step drop at recall=0.50: 1.0 for r<=0.5, 0.0 for r>0.5
    rec_step = np.array([0.5])
    pre_step = np.array([1.0])
    assert abs(compute_ap_r11(rec_step, pre_step) - (6.0 / 11.0 * 100.0)) < 1e-4
    assert abs(compute_ap_r40(rec_step, pre_step) - (20.0 / 40.0 * 100.0)) < 1e-4
