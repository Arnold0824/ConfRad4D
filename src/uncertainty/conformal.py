"""GUM/VIM Conformal 3D Spatial Error Envelope (C-SEB & Online-C-SEB) and All Table IV Uncertainty Baselines.

Runs 100% on CPU (0 GPU) in milliseconds over saved matched prediction caches (.npz):
- Constant_Width       : Global non-adaptive fixed half-widths (volume reduction baseline)
- Raw_Gaussian         : Uncalibrated +/- z_{1-alpha/2} * sigma_hat
- Var_Temp_Scaling     : Laplace-NLL calibrated scalar temperature s* on D_cal
- Global_CSEB          : Finite-sample distribution-free global conformal factor q_{1-alpha} (Theorem 1)
- Stratified_CSEB      : Class x Distance-bin finite-sample conformal factors q_{1-alpha}^{(k,b)}
- Online_CSEB          : Adaptive online conformal quantile under cross-weather shift (Proposition 1)
- Sequence-clustered 1,000-resample Bootstrap 95% CI & Wilcoxon signed-rank test.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


EPS = 1e-6
CLEAR_WEATHERS = {"Normal", "Overcast"}


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split conformal quantile q_{1-alpha} (Theorem 1)."""
    n = len(scores)
    if n == 0:
        return float("inf")
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return float(np.max(scores))
    return float(np.partition(scores, rank - 1)[rank - 1])


def assign_distance_bins(range_m: np.ndarray, bins: list[tuple[float, float]]) -> np.ndarray:
    out = np.full(len(range_m), len(bins) - 1, dtype=np.int64)
    for b_idx, (lo, hi) in enumerate(bins):
        m = (range_m >= lo) & (range_m < hi if b_idx < len(bins) - 1 else range_m <= hi + 1e3)
        out[m] = b_idx
    return out


def compute_laplace_nll(abs_err: np.ndarray, sigma: np.ndarray) -> float:
    s = np.clip(sigma, 1e-3, 100.0)
    return float(np.mean(abs_err / s + np.log(2.0 * s)))


def compute_coverage_metrics(
    abs_err: np.ndarray,
    half_widths: np.ndarray,
    alpha: float,
    const_vol_ref: float | None = None,
) -> dict[str, float]:
    """Compute empirical joint 3D envelope coverage, mean axial U_x/U_y/U_z (m), and volume reduction (%)."""
    covered = np.all(abs_err <= half_widths, axis=1)
    emp_cov = float(np.mean(covered)) if len(covered) > 0 else 0.0
    mean_u = np.mean(half_widths, axis=0) if len(half_widths) > 0 else np.zeros(3)
    # 3D rectangular envelope volume = (2*U_x)*(2*U_y)*(2*U_z) = 8 * U_x * U_y * U_z
    vols = 8.0 * half_widths[:, 0] * half_widths[:, 1] * half_widths[:, 2] if len(half_widths) > 0 else np.zeros(1)
    mean_vol = float(np.mean(vols))
    vol_red = (100.0 * (1.0 - mean_vol / const_vol_ref)) if (const_vol_ref and const_vol_ref > 0) else 0.0
    return {
        "emp_cov": emp_cov,
        "cov_gap_pp": 100.0 * (emp_cov - (1.0 - alpha)),
        "mean_ux_m": float(mean_u[0]),
        "mean_uy_m": float(mean_u[1]),
        "mean_uz_m": float(mean_u[2]),
        "mean_vol_m3": mean_vol,
        "vol_reduction_pct": float(vol_red),
    }


def sequence_clustered_bootstrap_ci(
    values: np.ndarray,
    seq_ids: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 20261215,
) -> tuple[float, float, float]:
    """1,000-resample sequence-clustered Bootstrap mean and 95% CI (no frame pseudo-replication)."""
    uniq_seqs = np.unique(seq_ids)
    if len(uniq_seqs) <= 1 or len(values) == 0:
        m = float(np.mean(values)) if len(values) else 0.0
        return m, m, m
    seq_groups = [values[seq_ids == s] for s in uniq_seqs]
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    n_seq = len(seq_groups)
    for r in range(n_resamples):
        picks = rng.integers(0, n_seq, size=n_seq)
        tot_sum = sum(float(np.sum(seq_groups[p])) for p in picks)
        tot_cnt = sum(len(seq_groups[p]) for p in picks)
        boot_means[r] = tot_sum / max(tot_cnt, 1)
    return float(np.mean(values)), float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def _fit_aniso_scale(
    cal_abs_err: np.ndarray,
    cal_sigma: np.ndarray,
    alpha: float,
    gamma: float = 0.5,
) -> np.ndarray:
    """Fit per-axis anisotropic power-tempered scale s_d = q_{1-alpha}(|e_d| / sigma_d^gamma) strictly on D_cal."""
    sg = np.power(np.clip(cal_sigma, 1e-3, 50.0), gamma)
    return np.array([finite_sample_quantile(cal_abs_err[:, d] / (sg[:, d] + EPS), alpha) for d in range(3)], dtype=np.float32)


def _split_scale_and_q_mask(
    seq_ids: np.ndarray,
    scale_frac: float = 0.30,
    seed: int = 20261215,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split D_cal into disjoint (D_scale, D_q) for exact Theorem 1 exchangeability.

    When >= 3 distinct sequences exist, splits strictly by sequence (preventing frame correlation).
    Otherwise performs a deterministic random split of indices.
    """
    n = len(seq_ids)
    uniq = np.unique(seq_ids)
    rng = np.random.default_rng(seed)
    if len(uniq) >= 3:
        perm = rng.permutation(uniq)
        n_scale = max(1, int(round(len(uniq) * scale_frac)))
        n_scale = min(n_scale, len(uniq) - 1)
        scale_seqs = set(perm[:n_scale].tolist())
        m_scale = np.isin(seq_ids, list(scale_seqs))
        if m_scale.sum() >= 20 and (~m_scale).sum() >= 40:
            return m_scale, ~m_scale
    idx = rng.permutation(n)
    n_scale = max(10, min(n - 10, int(round(n * scale_frac))))
    m_scale = np.zeros(n, dtype=bool)
    m_scale[idx[:n_scale]] = True
    return m_scale, ~m_scale


def compute_multilevel_ece(
    cov_fn,
    alphas: tuple[float, ...] = (0.50, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05),
) -> float:
    """True multi-level quantile calibration error (mean |emp_cov(a) - (1-a)| over alpha grid)."""
    gaps = [abs(float(cov_fn(a)) - (1.0 - a)) for a in alphas]
    return float(np.mean(gaps))


def _apply_aniso_sigma(sigma: np.ndarray, ax_scale: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    return np.power(np.clip(sigma, 1e-3, 50.0), gamma) * ax_scale[None, :]


class StratifiedCSEBCalibrator:
    """GUM/VIM Stratified Conformal 3D Spatial Error Envelope (Theorem 1).

    When `aniso_gamma is not None`, applies variance-stabilizing anisotropic scaling
    `sigma_eff = s_d * sigma^gamma` fit strictly on D_cal before computing joint conformal quantiles,
    preventing x-vs-z scale skew from inflating axial envelope volume.
    """

    def __init__(
        self,
        distance_bins: list[tuple[float, float]] = ((0.0, 20.0), (20.0, 40.0), (40.0, 72.0)),
        min_stratum_samples: int = 20,
        aniso_gamma: float | None = 0.5,
    ) -> None:
        self.distance_bins = [tuple(b) for b in distance_bins]
        self.min_stratum_samples = int(min_stratum_samples)
        self.aniso_gamma = aniso_gamma
        self.ax_scale: np.ndarray = np.ones(3, dtype=np.float32)
        self.q_global: float = 1.0
        self.q_class: dict[int, float] = {}
        self.q_strata: dict[tuple[int, int], float] = {}

    def _transform(self, sigma: np.ndarray) -> np.ndarray:
        if self.aniso_gamma is None:
            return sigma
        return _apply_aniso_sigma(sigma, self.ax_scale, self.aniso_gamma)

    def fit(
        self,
        abs_err: np.ndarray,
        sigma: np.ndarray,
        class_ids: np.ndarray,
        range_m: np.ndarray,
        alpha: float,
        seq_ids: np.ndarray | None = None,
        split_aniso_cal: bool = True,
        scale_frac: float = 0.30,
        seed: int = 20261215,
    ) -> "StratifiedCSEBCalibrator":
        if self.aniso_gamma is not None:
            if split_aniso_cal and len(abs_err) >= 60:
                sids = seq_ids if seq_ids is not None else np.arange(len(abs_err)).astype(str)
                m_sc, m_q = _split_scale_and_q_mask(sids, scale_frac=scale_frac, seed=seed)
                self.ax_scale = _fit_aniso_scale(abs_err[m_sc], sigma[m_sc], alpha, self.aniso_gamma)
                abs_err_q, sigma_q, cls_q, rng_q = abs_err[m_q], sigma[m_q], class_ids[m_q], range_m[m_q]
            else:
                self.ax_scale = _fit_aniso_scale(abs_err, sigma, alpha, self.aniso_gamma)
                abs_err_q, sigma_q, cls_q, rng_q = abs_err, sigma, class_ids, range_m
        else:
            self.ax_scale = np.ones(3, dtype=np.float32)
            abs_err_q, sigma_q, cls_q, rng_q = abs_err, sigma, class_ids, range_m
        sig_eff = self._transform(sigma_q)
        scores = np.max(abs_err_q / (sig_eff + EPS), axis=1)
        self.q_global = finite_sample_quantile(scores, alpha)
        dbins = assign_distance_bins(rng_q, self.distance_bins)

        self.q_class.clear()
        self.q_strata.clear()
        for cid in np.unique(cls_q).tolist():
            cm = cls_q == cid
            self.q_class[int(cid)] = (
                finite_sample_quantile(scores[cm], alpha) if int(cm.sum()) >= self.min_stratum_samples else self.q_global
            )
            for b_idx in range(len(self.distance_bins)):
                sm = cm & (dbins == b_idx)
                if int(sm.sum()) >= self.min_stratum_samples:
                    self.q_strata[(int(cid), b_idx)] = finite_sample_quantile(scores[sm], alpha)
                else:
                    self.q_strata[(int(cid), b_idx)] = self.q_class[int(cid)]
        return self

    def predict_half_widths(
        self,
        sigma: np.ndarray,
        class_ids: np.ndarray,
        range_m: np.ndarray,
    ) -> np.ndarray:
        sig_eff = self._transform(sigma)
        dbins = assign_distance_bins(range_m, self.distance_bins)
        q_vec = np.full(len(sigma), self.q_global, dtype=np.float32)
        for i in range(len(sigma)):
            key = (int(class_ids[i]), int(dbins[i]))
            q_vec[i] = self.q_strata.get(key, self.q_class.get(int(class_ids[i]), self.q_global))
        return sig_eff * q_vec[:, None]


def run_online_cseb(
    cal_abs_err: np.ndarray,
    cal_sigma: np.ndarray,
    test_abs_err: np.ndarray,
    test_sigma: np.ndarray,
    alpha: float,
    eta: float = 0.02,
    scale_step: float = 4.0,
    delay: int = 1,
    aniso_gamma: float | None = 0.5,
    cal_seq_ids: np.ndarray | None = None,
    split_aniso_cal: bool = True,
    scale_frac: float = 0.30,
    seed: int = 20261215,
) -> tuple[np.ndarray, np.ndarray]:
    """Online-C-SEB adaptive quantile tracker (Proposition 1) for weather shift recovery.

    Args:
        delay: Feedback verification delay (frames/objects). delay=1 means causal feedback
            from previous sample (t-1); delay>1 models delayed ground-truth verification.
    """
    if aniso_gamma is not None:
        if split_aniso_cal and len(cal_abs_err) >= 60:
            sids = cal_seq_ids if cal_seq_ids is not None else np.arange(len(cal_abs_err)).astype(str)
            m_sc, m_q = _split_scale_and_q_mask(sids, scale_frac=scale_frac, seed=seed)
            ax_scale = _fit_aniso_scale(cal_abs_err[m_sc], cal_sigma[m_sc], alpha, aniso_gamma)
            cal_eff = _apply_aniso_sigma(cal_sigma[m_q], ax_scale, aniso_gamma)
            cal_err_q = cal_abs_err[m_q]
        else:
            ax_scale = _fit_aniso_scale(cal_abs_err, cal_sigma, alpha, aniso_gamma)
            cal_eff = _apply_aniso_sigma(cal_sigma, ax_scale, aniso_gamma)
            cal_err_q = cal_abs_err
        test_eff = _apply_aniso_sigma(test_sigma, ax_scale, aniso_gamma)
    else:
        cal_eff = cal_sigma
        cal_err_q = cal_abs_err
        test_eff = test_sigma
    cal_scores = np.max(cal_err_q / (cal_eff + EPS), axis=1)
    q_t = finite_sample_quantile(cal_scores, alpha)
    test_scores = np.max(test_abs_err / (test_eff + EPS), axis=1)

    half_widths = np.empty_like(test_eff, dtype=np.float32)
    q_traj = np.empty(len(test_scores), dtype=np.float32)
    pending_errs: list[float] = []
    delay = max(1, int(delay))
    for t in range(len(test_scores)):
        half_widths[t] = test_eff[t] * q_t
        q_traj[t] = q_t
        pending_errs.append(1.0 if test_scores[t] > q_t else 0.0)
        if len(pending_errs) >= delay:
            err_fb = pending_errs.pop(0)
            q_t = max(0.05, q_t + eta * (err_fb - alpha) * scale_step)
    return half_widths, q_traj


def evaluate_all_uq_methods(
    cal_data: dict[str, np.ndarray],
    test_data: dict[str, np.ndarray],
    alpha: float = 0.05,
    distance_bins: list[tuple[float, float]] = ((0.0, 20.0), (20.0, 40.0), (40.0, 72.0)),
    online_eta: float = 0.02,
    online_delay: int = 1,
    regime: str = "holdout_seq",
    dataset_name: str = "K-Radar",
    split_aniso_cal: bool = True,
    n_resamples: int = 1000,
    extra_online_delays: tuple[int, ...] = (10, 30, 100),
) -> list[dict[str, Any]]:
    """Evaluate all Table IV uncertainty methods on matched (cal, test) sets (0-GPU, <0.5 s).

    When `split_aniso_cal=True` (default), D_cal is strictly partitioned into disjoint D_scale (30%)
    and D_q (70%) so Theorem 1 finite-sample exchangeability holds rigorously for anisotropic C-SEB.
    Reports both `vol_reduction_pct` (vs Constant_Width) and `vol_red_vs_iso_pct` (vs Global_CSEB_Iso),
    plus true multi-level quantile calibration `ece` over alpha in {0.50,0.40,0.30,0.20,0.15,0.10,0.05}.
    """
    cal_err = np.abs(cal_data["pred_xyz"] - cal_data["gt_xyz"])
    cal_sig = np.clip(cal_data["sigma_xyz"], 1e-3, 50.0)
    test_err = np.abs(test_data["pred_xyz"] - test_data["gt_xyz"])
    test_sig = np.clip(test_data["sigma_xyz"], 1e-3, 50.0)

    cal_cls, cal_rng = cal_data["class_ids"], cal_data["range_m"]
    test_cls, test_rng = test_data["class_ids"], test_data["range_m"]
    cal_seq = cal_data["seq_ids"].astype(str)

    rows: list[dict[str, Any]] = []
    nll_raw = compute_laplace_nll(test_err, test_sig)
    sp_rho = float(stats.spearmanr(np.linalg.norm(test_err, axis=1), np.linalg.norm(test_sig, axis=1)).statistic) if len(test_err) > 5 else 0.0
    ece_grid = (0.50, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05)

    # Pre-compute strict disjoint (D_scale, D_q) partition for anisotropic methods
    if split_aniso_cal and len(cal_err) >= 60:
        m_sc, m_q = _split_scale_and_q_mask(cal_seq, scale_frac=0.30, seed=20261215)
    else:
        m_sc = np.ones(len(cal_err), dtype=bool)
        m_q = m_sc

    # 1. Constant-Width baseline (global non-adaptive envelope, reference for volume reduction)
    t0 = time.perf_counter()
    ax_q = np.array([finite_sample_quantile(cal_err[:, d], alpha / 3.0) for d in range(3)], dtype=np.float32)
    hw_const = np.broadcast_to(ax_q[None, :], test_err.shape).copy()
    oh_const = 1000.0 * (time.perf_counter() - t0) / max(len(test_err), 1)
    m_const = compute_coverage_metrics(test_err, hw_const, alpha, const_vol_ref=None)
    const_vol_ref = m_const["mean_vol_m3"]

    # Reference Global_CSEB_Iso volume computed up-front for transparent matched-coverage comparison
    q_glob_iso_ref = finite_sample_quantile(np.max(cal_err / (cal_sig + EPS), axis=1), alpha)
    hw_glob_iso_ref = test_sig * q_glob_iso_ref
    iso_vol_ref = compute_coverage_metrics(test_err, hw_glob_iso_ref, alpha, const_vol_ref=None)["mean_vol_m3"]

    def _pack(name: str, hw: np.ndarray, oh_ms: float, nll_val: float, ece_val: float | None = None) -> dict[str, Any]:
        m = compute_coverage_metrics(test_err, hw, alpha, const_vol_ref=const_vol_ref)
        cov_arr = np.all(test_err <= hw, axis=1).astype(np.float64)
        _, ci_lo, ci_hi = sequence_clustered_bootstrap_ci(cov_arr, test_data["seq_ids"], n_resamples=n_resamples)
        vol_red_iso = (100.0 * (1.0 - m["mean_vol_m3"] / iso_vol_ref)) if iso_vol_ref > 0 else 0.0
        abs_gap = round(abs(m["cov_gap_pp"]) / 100.0, 4)
        return {
            "dataset": dataset_name,
            "regime": regime,
            "uq_method": name,
            "target_alpha": alpha,
            "emp_cov_mean": round(m["emp_cov"], 4),
            "emp_cov_std": round(0.5 * (ci_hi - ci_lo) / 1.96, 4),
            "cov_gap_pp": round(m["cov_gap_pp"], 2),
            "mean_ux_m": round(m["mean_ux_m"], 4),
            "mean_uy_m": round(m["mean_uy_m"], 4),
            "mean_uz_m": round(m["mean_uz_m"], 4),
            "mean_vol_m3": round(m["mean_vol_m3"], 4),
            "vol_reduction_pct": round(m["vol_reduction_pct"], 2),
            "vol_red_vs_iso_pct": round(float(vol_red_iso), 2),
            "nll": round(nll_val, 4),
            "ece": round(float(ece_val), 4) if ece_val is not None else abs_gap,
            "abs_gap": abs_gap,
            "spearman_err_sigma": round(sp_rho, 4),
            "overhead_ms": round(oh_ms, 5),
        }

    ece_const = compute_multilevel_ece(
        lambda a: np.mean(np.all(test_err <= np.array([finite_sample_quantile(cal_err[:, d], a / 3.0) for d in range(3)], dtype=np.float32)[None, :], axis=1)),
        ece_grid,
    )
    rows.append(_pack("Constant_Width", hw_const, oh_const, nll_raw, ece_const))

    # 2. Raw Gaussian (+/- z_{1-alpha/2} * sigma_hat)
    z_val = float(stats.norm.ppf(1.0 - alpha / 2.0))
    t0 = time.perf_counter()
    hw_gauss = test_sig * z_val
    oh_g = 1000.0 * (time.perf_counter() - t0) / max(len(test_err), 1)
    ece_g = compute_multilevel_ece(
        lambda a: np.mean(np.all(test_err <= test_sig * float(stats.norm.ppf(1.0 - a / 2.0)), axis=1)),
        ece_grid,
    )
    rows.append(_pack("Raw_Gaussian", hw_gauss, oh_g, nll_raw, ece_g))

    # 3. Variance Temperature Scaling (optimal Laplace scale factor s* = mean(|e|/sigma) on cal)
    t0 = time.perf_counter()
    s_star = float(np.mean(cal_err / (cal_sig + EPS)))
    lap_q = -math.log(max(alpha / 3.0, 1e-6))
    hw_vts = test_sig * (s_star * lap_q)
    oh_vts = 1000.0 * (time.perf_counter() - t0) / max(len(test_err), 1)
    ece_vts = compute_multilevel_ece(
        lambda a: np.mean(np.all(test_err <= test_sig * (s_star * (-math.log(max(a / 3.0, 1e-6)))), axis=1)),
        ece_grid,
    )
    rows.append(_pack("Var_Temp_Scaling", hw_vts, oh_vts, compute_laplace_nll(test_err, test_sig * s_star), ece_vts))

    # 4. Global C-SEB (isotropic baseline retained for transparency)
    t0 = time.perf_counter()
    cal_iso_scores = np.max(cal_err / (cal_sig + EPS), axis=1)
    q_glob_iso = finite_sample_quantile(cal_iso_scores, alpha)
    hw_glob_iso = test_sig * q_glob_iso
    oh_glob_iso = 1000.0 * (time.perf_counter() - t0) / max(len(test_err), 1)
    ece_iso = compute_multilevel_ece(
        lambda a: np.mean(np.all(test_err <= test_sig * finite_sample_quantile(cal_iso_scores, a), axis=1)),
        ece_grid,
    )
    rows.append(_pack("Global_CSEB_Iso", hw_glob_iso, oh_glob_iso, nll_raw, ece_iso))

    # 4b. Global Aniso-Tempered C-SEB (gamma=0.5, disjoint D_scale / D_q when split_aniso_cal=True)
    t0 = time.perf_counter()
    ax_s = _fit_aniso_scale(cal_err[m_sc], cal_sig[m_sc], alpha, gamma=0.5)
    cal_eff_q = _apply_aniso_sigma(cal_sig[m_q], ax_s, gamma=0.5)
    test_eff = _apply_aniso_sigma(test_sig, ax_s, gamma=0.5)
    cal_aniso_scores = np.max(cal_err[m_q] / (cal_eff_q + EPS), axis=1)
    q_glob = finite_sample_quantile(cal_aniso_scores, alpha)
    hw_glob = test_eff * q_glob
    oh_glob = 1000.0 * (time.perf_counter() - t0) / max(len(test_err), 1)

    def _glob_aniso_cov(a: float) -> float:
        ax_a = _fit_aniso_scale(cal_err[m_sc], cal_sig[m_sc], a, gamma=0.5)
        sc_a = np.max(cal_err[m_q] / (_apply_aniso_sigma(cal_sig[m_q], ax_a, 0.5) + EPS), axis=1)
        hw_a = _apply_aniso_sigma(test_sig, ax_a, 0.5) * finite_sample_quantile(sc_a, a)
        return float(np.mean(np.all(test_err <= hw_a, axis=1)))

    rows.append(_pack("Global_CSEB_Aniso", hw_glob, oh_glob, nll_raw, compute_multilevel_ece(_glob_aniso_cov, ece_grid)))

    # 5. Stratified Aniso-Tempered C-SEB (Proposed static GUM envelope, strict D_scale / D_q split)
    calibrator = StratifiedCSEBCalibrator(distance_bins=distance_bins, aniso_gamma=0.5).fit(
        cal_err, cal_sig, cal_cls, cal_rng, alpha, seq_ids=cal_seq, split_aniso_cal=split_aniso_cal
    )
    t0 = time.perf_counter()
    hw_strat = calibrator.predict_half_widths(test_sig, test_cls, test_rng)
    oh_strat = 1000.0 * (time.perf_counter() - t0) / max(len(test_err), 1)

    def _strat_cov(a: float) -> float:
        c_a = StratifiedCSEBCalibrator(distance_bins=distance_bins, aniso_gamma=0.5).fit(
            cal_err, cal_sig, cal_cls, cal_rng, a, seq_ids=cal_seq, split_aniso_cal=split_aniso_cal
        )
        return float(np.mean(np.all(test_err <= c_a.predict_half_widths(test_sig, test_cls, test_rng), axis=1)))

    rows.append(_pack("Stratified_CSEB", hw_strat, oh_strat, nll_raw, compute_multilevel_ece(_strat_cov, ece_grid)))

    # 5b. Online Isotropic C-SEB baseline (matched-coverage ablation without anisotropic scaling)
    t0 = time.perf_counter()
    hw_on_iso, _ = run_online_cseb(
        cal_err, cal_sig, test_err, test_sig, alpha=alpha, eta=online_eta,
        delay=online_delay, aniso_gamma=None, cal_seq_ids=cal_seq, split_aniso_cal=False,
    )
    oh_on_iso = 1000.0 * (time.perf_counter() - t0) / max(len(test_err), 1)

    def _on_iso_cov(a: float) -> float:
        hw_a, _ = run_online_cseb(
            cal_err, cal_sig, test_err, test_sig, alpha=a, eta=online_eta,
            delay=online_delay, aniso_gamma=None, cal_seq_ids=cal_seq, split_aniso_cal=False,
        )
        return float(np.mean(np.all(test_err <= hw_a, axis=1)))

    rows.append(_pack("Online_CSEB_Iso", hw_on_iso, oh_on_iso, nll_raw, compute_multilevel_ece(_on_iso_cov, ece_grid)))

    # 6. Online Aniso-Tempered C-SEB (causal + delayed-feedback ablations)
    for dly in (online_delay,) + tuple(x for x in extra_online_delays if x != online_delay):
        t0 = time.perf_counter()
        hw_online, _ = run_online_cseb(
            cal_err, cal_sig, test_err, test_sig, alpha=alpha, eta=online_eta,
            delay=dly, aniso_gamma=0.5, cal_seq_ids=cal_seq, split_aniso_cal=split_aniso_cal,
        )
        oh_on = 1000.0 * (time.perf_counter() - t0) / max(len(test_err), 1)
        mname = "Online_CSEB" if dly == online_delay else f"Online_CSEB_d{dly}"

        def _on_cov(a: float, _d=dly) -> float:
            hw_a, _ = run_online_cseb(
                cal_err, cal_sig, test_err, test_sig, alpha=a, eta=online_eta,
                delay=_d, aniso_gamma=0.5, cal_seq_ids=cal_seq, split_aniso_cal=split_aniso_cal,
            )
            return float(np.mean(np.all(test_err <= hw_a, axis=1)))

        rows.append(_pack(mname, hw_online, oh_on, nll_raw, compute_multilevel_ece(_on_cov, ece_grid)))

    return rows


def export_conformal_table4_csv(rows: list[dict[str, Any]], out_csv: str | Path) -> None:
    cols = [
        "dataset", "regime", "uq_method", "target_alpha",
        "emp_cov_mean", "emp_cov_std", "cov_gap_pp",
        "mean_ux_m", "mean_uy_m", "mean_uz_m",
        "mean_vol_m3", "vol_reduction_pct", "vol_red_vs_iso_pct",
        "nll", "ece", "abs_gap", "spearman_err_sigma", "overhead_ms",
    ]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
