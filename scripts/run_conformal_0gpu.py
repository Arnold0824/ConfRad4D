#!/usr/bin/env python3
"""Zero-GPU GUM/VIM Conformal 3D Spatial Error Envelope (C-SEB & Online-C-SEB) Evaluation Driver.

Consumes lightweight matched prediction .npz caches (0 GPU, runs in <1 second) and produces:
- Return-Contract metrics/04_conformal_uncertainty_table.csv (holdout_seq + 5-fold seq CV + cross-weather shift)
- Return-Contract metrics/05_distance_stratified_error.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.uncertainty.conformal import (
    CLEAR_WEATHERS,
    StratifiedCSEBCalibrator,
    assign_distance_bins,
    evaluate_all_uq_methods,
    export_conformal_table4_csv,
)


def _slice_npz(d: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in d.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="0-GPU GUM C-SEB & Online-C-SEB evaluation.")
    parser.add_argument("--npz", type=Path, default=None, help="Single matched prediction .npz cache (5-fold / cross-weather / split-json)")
    parser.add_argument("--cal-npz", type=Path, default=None, help="Optional disjoint calibration .npz (e.g., matched_seq_cal_clean.npz)")
    parser.add_argument("--test-npz", type=Path, default=None, help="Optional disjoint test .npz (e.g., matched_seq_test_clean.npz)")
    parser.add_argument("--split-json", type=Path, default=Path("data/kradar_slim/resources/split/seq_disjoint_conformal.json"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=str, default="K-Radar")
    parser.add_argument("--online-delay", type=int, default=1, help="Primary feedback delay for Online-C-SEB")
    parser.add_argument("--extra-delays", type=int, nargs="*", default=[10, 30, 100])
    parser.add_argument("--no-split-aniso", action="store_true", help="Diagnostic only: disable disjoint D_scale/D_q split")
    parser.add_argument("--n-resamples", type=int, default=1000)
    args = parser.parse_args()

    split_aniso = not args.no_split_aniso
    if args.dataset.lower() == "vod":
        distance_bins = [(0.0, 15.0), (15.0, 30.0), (30.0, 51.2)]
    else:
        distance_bins = [(0.0, 20.0), (20.0, 40.0), (40.0, 72.0)]

    all_rows = []
    extra_d = tuple(args.extra_delays)
    cal_for_dist = None
    tst_for_dist = None

    # Protocol A (Preferred): explicit disjoint --cal-npz (seq_cal) -> --test-npz (seq_test)
    if args.cal_npz is not None and args.test_npz is not None:
        cal_d = dict(np.load(args.cal_npz, allow_pickle=False))
        tst_d = dict(np.load(args.test_npz, allow_pickle=False))
        cal_for_dist, tst_for_dist = cal_d, tst_d
        for alpha in (0.10, 0.05):
            all_rows.extend(
                evaluate_all_uq_methods(
                    cal_d, tst_d, alpha=alpha, distance_bins=distance_bins,
                    online_delay=args.online_delay, regime="holdout_seq",
                    dataset_name=args.dataset, split_aniso_cal=split_aniso,
                    n_resamples=args.n_resamples, extra_online_delays=extra_d,
                )
            )
        # Also run cross-weather using cal_d Clear -> tst_d Adverse
        clr_m = np.isin(cal_d["weathers"].astype(str), list(CLEAR_WEATHERS))
        adv_m = ~np.isin(tst_d["weathers"].astype(str), list(CLEAR_WEATHERS))
        if clr_m.sum() >= 30 and adv_m.sum() >= 30:
            for alpha in (0.10, 0.05):
                all_rows.extend(
                    evaluate_all_uq_methods(
                        _slice_npz(cal_d, clr_m), _slice_npz(tst_d, adv_m),
                        alpha=alpha, distance_bins=distance_bins,
                        online_delay=args.online_delay, regime="cross_weather_cal_clear_to_test_adv",
                        dataset_name=args.dataset, split_aniso_cal=split_aniso,
                        n_resamples=args.n_resamples, extra_online_delays=extra_d,
                    )
                )

    raw = dict(np.load(args.npz, allow_pickle=False)) if args.npz is not None else None
    if raw is not None:
        seq_ids = raw["seq_ids"].astype(str)
        weathers = raw["weathers"].astype(str)
        split_cfg = json.loads(args.split_json.read_text(encoding="utf-8")) if args.split_json.exists() else {}

        # Protocol A (from single combined npz containing both cal & test seqs)
        if cal_for_dist is None and "cal_holdout_seqs" in split_cfg and "test_disjoint_seqs" in split_cfg:
            cal_m = np.isin(seq_ids, split_cfg["cal_holdout_seqs"])
            tst_m = np.isin(seq_ids, split_cfg["test_disjoint_seqs"])
            if cal_m.sum() >= 30 and tst_m.sum() >= 30:
                cal_for_dist, tst_for_dist = _slice_npz(raw, cal_m), _slice_npz(raw, tst_m)
                for alpha in (0.10, 0.05):
                    all_rows.extend(
                        evaluate_all_uq_methods(
                            cal_for_dist, tst_for_dist, alpha=alpha, distance_bins=distance_bins,
                            online_delay=args.online_delay, regime="holdout_seq",
                            dataset_name=args.dataset, split_aniso_cal=split_aniso,
                            n_resamples=args.n_resamples, extra_online_delays=extra_d,
                        )
                    )
        elif cal_for_dist is None:
            # Deterministic sequence-disjoint holdout when no external split json exists (e.g. VoD)
            uniq_s = sorted(np.unique(seq_ids).tolist())
            if len(uniq_s) >= 9:
                tst_s = set(uniq_s[::3])
                cal_m = ~np.isin(seq_ids, list(tst_s))
                tst_m = np.isin(seq_ids, list(tst_s))
                if cal_m.sum() >= 60 and tst_m.sum() >= 30:
                    cal_for_dist, tst_for_dist = _slice_npz(raw, cal_m), _slice_npz(raw, tst_m)
                    for alpha in (0.10, 0.05):
                        all_rows.extend(
                            evaluate_all_uq_methods(
                                cal_for_dist, tst_for_dist, alpha=alpha, distance_bins=distance_bins,
                                online_delay=args.online_delay, regime="holdout_seq",
                                dataset_name=args.dataset, split_aniso_cal=split_aniso,
                                n_resamples=args.n_resamples, extra_online_delays=extra_d,
                            )
                        )

        # Protocol B: Cross-weather shift (Clear [Normal+Overcast] -> Adverse [Fog/Rain/Sleet/Snow])
        clr_m = np.isin(weathers, list(CLEAR_WEATHERS))
        adv_m = ~clr_m
        if clr_m.sum() >= 30 and adv_m.sum() >= 30:
            for alpha in (0.10, 0.05):
                all_rows.extend(
                    evaluate_all_uq_methods(
                        _slice_npz(raw, clr_m), _slice_npz(raw, adv_m),
                        alpha=alpha, distance_bins=distance_bins,
                        online_delay=args.online_delay, regime="cross_weather_clear_to_adverse",
                        dataset_name=args.dataset, split_aniso_cal=split_aniso,
                        n_resamples=args.n_resamples, extra_online_delays=extra_d,
                    )
                )

        # Protocol C: 5-fold sequence-wise cross-conformal (strictly disjoint sequences per fold)
        folds = split_cfg.get("five_fold_seq_cv", [])
        if len(folds) != 5:
            uniq_seqs = sorted(np.unique(seq_ids).tolist())
            if len(uniq_seqs) >= 5:
                folds = [uniq_seqs[k::5] for k in range(5)]
        if len(folds) == 5:
            if cal_for_dist is None:
                f_tst_m = np.isin(seq_ids, folds[0])
                cal_for_dist, tst_for_dist = _slice_npz(raw, ~f_tst_m), _slice_npz(raw, f_tst_m)
            for alpha in (0.10, 0.05):
                fold_rows_by_method: dict[str, list[dict]] = {}
                for k in range(5):
                    val_seqs = set(folds[k])
                    f_tst_m = np.isin(seq_ids, list(val_seqs))
                    f_cal_m = ~f_tst_m
                    if f_cal_m.sum() < 30 or f_tst_m.sum() < 10:
                        continue
                    for r in evaluate_all_uq_methods(
                        _slice_npz(raw, f_cal_m), _slice_npz(raw, f_tst_m),
                        alpha=alpha, distance_bins=distance_bins,
                        online_delay=args.online_delay, regime="in_distribution_5fold",
                        dataset_name=args.dataset, split_aniso_cal=split_aniso,
                        n_resamples=args.n_resamples, extra_online_delays=extra_d,
                    ):
                        fold_rows_by_method.setdefault(r["uq_method"], []).append(r)
                for mname, frs in fold_rows_by_method.items():
                    if not frs:
                        continue
                    agg = dict(frs[0])
                    for col in (
                        "emp_cov_mean", "cov_gap_pp", "mean_ux_m", "mean_uy_m", "mean_uz_m",
                        "mean_vol_m3", "vol_reduction_pct", "vol_red_vs_iso_pct",
                        "nll", "ece", "abs_gap", "spearman_err_sigma", "overhead_ms",
                    ):
                        agg[col] = round(float(np.mean([x[col] for x in frs])), 4)
                    agg["emp_cov_std"] = round(float(np.std([x["emp_cov_mean"] for x in frs])), 4)
                    all_rows.append(agg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "04_conformal_uncertainty_table.csv"
    export_conformal_table4_csv(all_rows, out_csv)

    # Distance-stratified error & 95% C-SEB half-width curve (aggregated across ALL 5 folds when raw npz given!)
    if raw is not None and len(np.unique(raw["seq_ids"].astype(str))) >= 5:
        sids_all = raw["seq_ids"].astype(str)
        split_cfg2 = json.loads(args.split_json.read_text(encoding="utf-8")) if args.split_json.exists() else {}
        folds2 = split_cfg2.get("five_fold_seq_cv", [])
        if len(folds2) != 5:
            uq2 = sorted(np.unique(sids_all).tolist())
            folds2 = [uq2[k::5] for k in range(5)]
        errs_all, hws_all, rngs_all = [], [], []
        for k in range(5):
            tm = np.isin(sids_all, list(set(folds2[k])))
            cm = ~tm
            if cm.sum() < 60 or tm.sum() < 10:
                continue
            cd, td = _slice_npz(raw, cm), _slice_npz(raw, tm)
            c_err = np.abs(cd["pred_xyz"] - cd["gt_xyz"])
            t_err = np.abs(td["pred_xyz"] - td["gt_xyz"])
            cseb = StratifiedCSEBCalibrator(distance_bins=distance_bins, aniso_gamma=0.5).fit(
                c_err, np.clip(cd["sigma_xyz"], 1e-3, 50.0),
                cd["class_ids"], cd["range_m"], alpha=0.05,
                seq_ids=cd["seq_ids"].astype(str), split_aniso_cal=split_aniso,
            )
            errs_all.append(t_err)
            hws_all.append(cseb.predict_half_widths(np.clip(td["sigma_xyz"], 1e-3, 50.0), td["class_ids"], td["range_m"]))
            rngs_all.append(td["range_m"])
        tst_err = np.concatenate(errs_all, axis=0)
        hw = np.concatenate(hws_all, axis=0)
        rng_vec = np.concatenate(rngs_all, axis=0)
        dbins = assign_distance_bins(rng_vec, distance_bins)
        dist_rows = []
        for b_idx, (lo, hi) in enumerate(distance_bins):
            m = dbins == b_idx
            if not np.any(m):
                continue
            dist_rows.append(
                {
                    "dataset": args.dataset,
                    "distance_bin": f"{lo:g}-{hi:g}m",
                    "n_samples": int(m.sum()),
                    "ate_m": round(float(np.mean(np.linalg.norm(tst_err[m], axis=1))), 4),
                    "cov_95": round(float(np.mean(np.all(tst_err[m] <= hw[m], axis=1))), 4),
                    "mean_ux_m": round(float(np.mean(hw[m, 0])), 4),
                    "mean_uy_m": round(float(np.mean(hw[m, 1])), 4),
                    "mean_uz_m": round(float(np.mean(hw[m, 2])), 4),
                }
            )
        with (args.out_dir / "05_distance_stratified_error.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["dataset", "distance_bin", "n_samples", "ate_m", "cov_95", "mean_ux_m", "mean_uy_m", "mean_uz_m"])
            w.writeheader()
            w.writerows(dist_rows)
    elif cal_for_dist is not None and tst_for_dist is not None:
        cal_err = np.abs(cal_for_dist["pred_xyz"] - cal_for_dist["gt_xyz"])
        tst_err = np.abs(tst_for_dist["pred_xyz"] - tst_for_dist["gt_xyz"])
        cseb = StratifiedCSEBCalibrator(distance_bins=distance_bins, aniso_gamma=0.5).fit(
            cal_err, np.clip(cal_for_dist["sigma_xyz"], 1e-3, 50.0),
            cal_for_dist["class_ids"], cal_for_dist["range_m"], alpha=0.05,
            seq_ids=cal_for_dist["seq_ids"].astype(str), split_aniso_cal=split_aniso,
        )
        hw = cseb.predict_half_widths(
            np.clip(tst_for_dist["sigma_xyz"], 1e-3, 50.0), tst_for_dist["class_ids"], tst_for_dist["range_m"]
        )
        dbins = assign_distance_bins(tst_for_dist["range_m"], distance_bins)
        dist_rows = []
        for b_idx, (lo, hi) in enumerate(distance_bins):
            m = dbins == b_idx
            if not np.any(m):
                continue
            dist_rows.append(
                {
                    "dataset": args.dataset,
                    "distance_bin": f"{lo:g}-{hi:g}m",
                    "n_samples": int(m.sum()),
                    "ate_m": round(float(np.mean(np.linalg.norm(tst_err[m], axis=1))), 4),
                    "cov_95": round(float(np.mean(np.all(tst_err[m] <= hw[m], axis=1))), 4),
                    "mean_ux_m": round(float(np.mean(hw[m, 0])), 4),
                    "mean_uy_m": round(float(np.mean(hw[m, 1])), 4),
                    "mean_uz_m": round(float(np.mean(hw[m, 2])), 4),
                }
            )
        with (args.out_dir / "05_distance_stratified_error.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["dataset", "distance_bin", "n_samples", "ate_m", "cov_95", "mean_ux_m", "mean_uy_m", "mean_uz_m"])
            w.writeheader()
            w.writerows(dist_rows)

    print(f"Exported {len(all_rows)} GUM C-SEB rows -> {out_csv}")


if __name__ == "__main__":
    main()
