"""Phase 6 Benchmark Suite: Numerical Parity, CPU Microbenchmarks, Replay Comparison & Live GPU Harness.

Writes outputs exclusively to ``experiments/results/phase6_optimized/``.
Never modifies any F1-F6 baseline code, raw CSVs, or historical results.
"""

from __future__ import annotations

import argparse
import ast
import json
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adaptive_controller import (
    CONTEXT_DIM_6D,
    TunedSeed1Params,
    bootstrap_mean_ci,
    build_chunk_records,
    build_replay_context_6d,
    evaluate_policy_stream,
    load_colab_host_overhead,
    load_validated_setting_data,
)
from src.config import (
    EXPERIMENT_WORKLOADS,
    PROCESSED_RESULTS_DIR,
    RAW_RESULTS_DIR,
)

EXPERIMENT_BIN_SWEEP: Tuple[int, ...] = (256, 4096, 8192, 12288)
from src.data_generator import generate_chunks
from src.drift_detector import JSDDriftDetector
from src.feature_extractor import extract_subsample_features
from src.linucb import DisjointLinUCB, RewardNormalizer
from src.optimized_drift_detector import OptimizedJSDDriftDetector
from src.optimized_feature_extractor import (
    extract_collision_prob_only,
    fast_extract_subsample_features,
)
from src.optimized_linucb import OptimizedDisjointLinUCB
from src.overhead_aware_controller import (
    OverheadAwareConfig,
    OverheadAwareController,
    evaluate_overhead_aware_stream,
)

PHASE6_OUT_DIR: Path = Path(__file__).resolve().parent / "results" / "phase6_optimized"
TEST_SEEDS: Tuple[int, ...] = (2, 3, 4, 5, 6)
SIZES_AND_BINS: Tuple[Tuple[int, Tuple[int, ...]], ...] = (
    (2**18, (256,)),
    (2**20, EXPERIMENT_BIN_SWEEP),
    (2**22, (256,)),
)


def _load_frozen_seed1_params() -> Dict[str, TunedSeed1Params]:
    df = pd.read_csv(PROCESSED_RESULTS_DIR / "replay_seed1_tuning_params.csv")
    out: Dict[str, TunedSeed1Params] = {}
    for _, row in df.iterrows():
        jsd_map = {
            int(k): float(v)
            for k, v in ast.literal_eval(str(row["jsd_thresholds_by_bins"])).items()
        }
        out[str(row["setting"])] = TunedSeed1Params(
            jsd_threshold=float(row["jsd_threshold"]),
            jsd_thresholds_by_bins=jsd_map,
            sample_once_k=int(row["sample_once_k"]),
            rule_bins_cutoff=int(row["rule_bins_cutoff"]),
            rule_coll_cutoff=float(row["rule_coll_cutoff"]),
            rule_high_bins_low_coll_arm=int(row["rule_high_bins_low_coll_arm"]),
            rule_default_arm=int(row["rule_default_arm"]),
            linucb_alpha=float(row["linucb_alpha"]),
            alpha_boost_factor=float(row["alpha_boost_factor"]),
            alpha_boost_chunks=int(row["alpha_boost_chunks"]),
            decay_gamma=float(row["decay_gamma"]),
            decay_cooldown_chunks=int(row["decay_cooldown_chunks"]),
        )
    return out


def run_numerical_parity_audit(out_dir: Path) -> pd.DataFrame:
    """Measure exact numerical differences across feature, JSD, and LinUCB optimizations."""
    rows: List[Dict[str, Any]] = []
    for nb in EXPERIMENT_BIN_SWEEP:
        for wl in ("uniform", "moderate_skew", "extreme_skew", "scheduled_dynamic"):
            chunks = [
                c
                for _, c in generate_chunks(
                    wl, num_chunks=12, chunk_elements=2**16, num_bins=nb, seed=2, dtype="int32"
                )
            ]
            pb_prev = None
            po_prev = None
            det_b = JSDDriftDetector(num_bins=nb, threshold=0.2, mode="max")
            det_o = OptimizedJSDDriftDetector(num_bins=nb, threshold=0.2, mode="max")
            lin_b = DisjointLinUCB(3, CONTEXT_DIM_6D, 0.5, 1.0, True, True, 1.5, 5, True, 0.5, 15, (0, 1, 2))
            lin_o = OptimizedDisjointLinUCB(3, CONTEXT_DIM_6D, 0.5, 1.0, True, True, 1.5, 5, True, 0.5, 15, (0, 1, 2))

            max_feat_abs = 0.0
            max_feat_rel = 0.0
            max_jsd_abs = 0.0
            max_score_abs = 0.0
            drift_mismatches = 0
            arm_mismatches = 0

            for cid, ch in enumerate(chunks):
                fb, pb_prev = extract_subsample_features(
                    ch, num_bins=nb, sample_size=2**14, rng_or_seed=100 + cid, prev_probs=pb_prev
                )
                fo, po_prev = fast_extract_subsample_features(
                    ch, num_bins=nb, sample_size=2**14, rng_or_seed=100 + cid, prev_probs=po_prev
                )
                for k in ("max_bin_share", "normalized_entropy", "collision_prob", "freq_variance", "jsd_prev"):
                    diff = abs(fo[k] - fb[k])
                    max_feat_abs = max(max_feat_abs, diff)
                    if abs(fb[k]) > 1e-15:
                        max_feat_rel = max(max_feat_rel, diff / abs(fb[k]))

                rb = det_b.update(pb_prev, is_probs=True)
                ro = det_o.update(po_prev, is_probs=True)
                max_jsd_abs = max(max_jsd_abs, abs(ro.score - rb.score), abs(ro.jsd_ref - rb.jsd_ref))
                if ro.drift_flag != rb.drift_flag:
                    drift_mismatches += 1

                ctx = build_replay_context_6d({
                    "collision_prob": fb["collision_prob"],
                    "norm_entropy": fb["normalized_entropy"],
                    "max_bin_share": fb["max_bin_share"],
                    "jsd_prev": fb["jsd_prev"],
                    "num_bins": nb,
                })
                ab, ib = lin_b.select_arm(ctx, drift_flag=rb.drift_flag)
                ao, io = lin_o.select_arm(ctx, drift_flag=ro.drift_flag)
                if ao != ab:
                    arm_mismatches += 1
                max_score_abs = max(
                    max_score_abs,
                    float(np.max(np.abs(np.asarray(io.scores) - np.asarray(ib.scores)))),
                )
                rw = 0.5 + 0.1 * ((cid % 3) - 1)
                lin_b.update(ab, rw, context=ctx)
                lin_o.update(ao, rw, context=None)

            rows.append(
                {
                    "num_bins": nb,
                    "workload": wl,
                    "max_feature_abs_err": max_feat_abs,
                    "max_feature_rel_err": max_feat_rel,
                    "max_jsd_detector_abs_err": max_jsd_abs,
                    "max_linucb_score_abs_err": max_score_abs,
                    "drift_event_mismatches": drift_mismatches,
                    "linucb_arm_mismatches": arm_mismatches,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "numerical_error_audit.csv", index=False)
    return df


def _benchmark_single_variant_stream(
    variant: str,
    chunks: Sequence[np.ndarray],
    num_bins: int,
    tuned: TunedSeed1Params,
    seed: int,
) -> List[Dict[str, Any]]:
    """Measure per-chunk CPU timings (ns -> ms) for one variant on one workload stream."""
    thresh = tuned.jsd_thresholds_by_bins.get(num_bins, tuned.jsd_threshold)
    log2_nb = float(np.log2(float(num_bins)))
    out_rows: List[Dict[str, Any]] = []

    if variant == "opt_combined_exact":
        ctrl = OverheadAwareController(
            num_bins=num_bins,
            tuned=tuned,
            config=OverheadAwareConfig(variant="opt_exact"),
            seed=seed,
        )
        for cid, ch in enumerate(chunks):
            dec = ctrl.select_for_chunk(ch)
            upd_ms = ctrl.observe_feedback(dec, kernel_ms=0.2, cpu_overhead_ms=dec.total_controller_ms)
            out_rows.append(
                {
                    "chunk_id": cid,
                    "feat_extract_ms": dec.feat_extract_ms,
                    "jsd_ms": dec.jsd_ms,
                    "ctx_ms": dec.ctx_ms,
                    "select_ms": dec.select_ms,
                    "update_ms": upd_ms,
                    "total_controller_ms": dec.total_controller_ms + upd_ms,
                    "reused_decision": dec.reused_decision,
                    "bypassed_low_bins": dec.bypassed_low_bins,
                }
            )
        return out_rows

    if variant == "opt_combined_gated":
        ctrl = OverheadAwareController(
            num_bins=num_bins,
            tuned=tuned,
            config=OverheadAwareConfig(
                variant="opt_gated",
                decision_interval=4,
                max_reuse_chunks=8,
                min_expected_benefit_margin=0.015,
                estimated_switch_cost_ms=0.005,
                hysteresis_margin=0.015,
                enable_low_bins_bypass=True,
                skip_if_bins_below=tuned.rule_bins_cutoff,
                drift_reconsider=True,
            ),
            seed=seed,
        )
        for cid, ch in enumerate(chunks):
            dec = ctrl.select_for_chunk(ch)
            upd_ms = ctrl.observe_feedback(dec, kernel_ms=0.2, cpu_overhead_ms=dec.total_controller_ms)
            out_rows.append(
                {
                    "chunk_id": cid,
                    "feat_extract_ms": dec.feat_extract_ms,
                    "jsd_ms": dec.jsd_ms,
                    "ctx_ms": dec.ctx_ms,
                    "select_ms": dec.select_ms,
                    "update_ms": upd_ms,
                    "total_controller_ms": dec.total_controller_ms + upd_ms,
                    "reused_decision": dec.reused_decision,
                    "bypassed_low_bins": dec.bypassed_low_bins,
                }
            )
        return out_rows

    if variant == "opt_rule_fast":
        ctrl = OverheadAwareController(
            num_bins=num_bins,
            tuned=tuned,
            config=OverheadAwareConfig(
                variant="opt_rule_fast",
                enable_low_bins_bypass=True,
                skip_if_bins_below=tuned.rule_bins_cutoff,
            ),
            seed=seed,
        )
        for cid, ch in enumerate(chunks):
            dec = ctrl.select_for_chunk(ch)
            out_rows.append(
                {
                    "chunk_id": cid,
                    "feat_extract_ms": dec.feat_extract_ms,
                    "jsd_ms": 0.0,
                    "ctx_ms": 0.0,
                    "select_ms": dec.select_ms,
                    "update_ms": 0.0,
                    "total_controller_ms": dec.total_controller_ms,
                    "reused_decision": False,
                    "bypassed_low_bins": dec.bypassed_low_bins,
                }
            )
        return out_rows

    if variant == "baseline_rule_based":
        prev_p = None
        for cid, ch in enumerate(chunks):
            tf0 = time.perf_counter_ns()
            feats, prev_p = extract_subsample_features(
                ch, num_bins=num_bins, sample_size=2**14, rng_or_seed=seed * 10000 + cid, prev_probs=prev_p
            )
            feat_ms = float(time.perf_counter_ns() - tf0) * 1e-6
            ts0 = time.perf_counter_ns()
            _ = (
                tuned.rule_high_bins_low_coll_arm
                if (num_bins >= tuned.rule_bins_cutoff and feats["collision_prob"] < tuned.rule_coll_cutoff)
                else tuned.rule_default_arm
            )
            sel_ms = float(time.perf_counter_ns() - ts0) * 1e-6
            out_rows.append(
                {
                    "chunk_id": cid,
                    "feat_extract_ms": feat_ms,
                    "jsd_ms": 0.0,
                    "ctx_ms": 0.0,
                    "select_ms": sel_ms,
                    "update_ms": 0.0,
                    "total_controller_ms": feat_ms + sel_ms,
                    "reused_decision": False,
                    "bypassed_low_bins": False,
                }
            )
        return out_rows

    # Granular baseline & single-component ablations
    use_opt_feat = variant in ("opt_feat_only",)
    use_opt_jsd = variant in ("opt_jsd_only",)
    use_opt_lin = variant in ("opt_linucb_only",)

    det = (
        OptimizedJSDDriftDetector(num_bins=num_bins, threshold=thresh, ref_window_size=5, mode="prev")
        if use_opt_jsd
        else JSDDriftDetector(num_bins=num_bins, threshold=thresh, ref_window_size=5, mode="prev")
    )
    bandit = (
        OptimizedDisjointLinUCB(
            3, CONTEXT_DIM_6D, tuned.linucb_alpha, 1.0, True, True,
            tuned.alpha_boost_factor, tuned.alpha_boost_chunks, True,
            tuned.decay_gamma, tuned.decay_cooldown_chunks, (0, 1, 2),
        )
        if use_opt_lin
        else DisjointLinUCB(
            3, CONTEXT_DIM_6D, tuned.linucb_alpha, 1.0, True, True,
            tuned.alpha_boost_factor, tuned.alpha_boost_chunks, True,
            tuned.decay_gamma, tuned.decay_cooldown_chunks, (0, 1, 2),
        )
    )
    reward_norm = RewardNormalizer(use_running_bounds=True)
    prev_p = None

    for cid, ch in enumerate(chunks):
        tf0 = time.perf_counter_ns()
        if use_opt_feat:
            feats, prev_p = fast_extract_subsample_features(
                ch, num_bins=num_bins, sample_size=2**14, rng_or_seed=seed * 10000 + cid, prev_probs=prev_p, include_freq_variance=False
            )
        else:
            feats, prev_p = extract_subsample_features(
                ch, num_bins=num_bins, sample_size=2**14, rng_or_seed=seed * 10000 + cid, prev_probs=prev_p
            )
        feat_ms = float(time.perf_counter_ns() - tf0) * 1e-6

        tj0 = time.perf_counter_ns()
        dr = det.update(prev_p, is_probs=True)
        jsd_ms = float(time.perf_counter_ns() - tj0) * 1e-6

        tc0 = time.perf_counter_ns()
        ctx = np.array(
            [1.0, feats["collision_prob"], feats["normalized_entropy"], feats["max_bin_share"], feats["jsd_prev"], log2_nb],
            dtype=np.float64,
        )
        ctx_ms = float(time.perf_counter_ns() - tc0) * 1e-6

        ts0 = time.perf_counter_ns()
        arm, _ = bandit.select_arm(ctx, drift_flag=dr.drift_flag)
        sel_ms = float(time.perf_counter_ns() - ts0) * 1e-6

        tu0 = time.perf_counter_ns()
        r = reward_norm.compute_reward(kernel_ms=0.2, decision_overhead_ms=feat_ms + jsd_ms + ctx_ms + sel_ms)
        bandit.update(arm, r, context=(None if use_opt_lin else ctx))
        upd_ms = float(time.perf_counter_ns() - tu0) * 1e-6

        out_rows.append(
            {
                "chunk_id": cid,
                "feat_extract_ms": feat_ms,
                "jsd_ms": jsd_ms,
                "ctx_ms": ctx_ms,
                "select_ms": sel_ms,
                "update_ms": upd_ms,
                "total_controller_ms": feat_ms + jsd_ms + ctx_ms + sel_ms + upd_ms,
                "reused_decision": False,
                "bypassed_low_bins": False,
            }
        )
    return out_rows


def run_cpu_microbenchmarks(
    out_dir: Path,
    tuned_map: Mapping[str, TunedSeed1Params],
    num_chunks: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run controlled CPU microbenchmarks across seeds 2..6, all 5 workloads, and all sizes/bins."""
    variants = (
        "baseline_driftaware",
        "opt_feat_only",
        "opt_linucb_only",
        "opt_jsd_only",
        "opt_combined_exact",
        "opt_combined_gated",
        "baseline_rule_based",
        "opt_rule_fast",
    )
    tuned_pooled = tuned_map["pooled_all_bins_at_2p20"]
    raw_rows: List[Dict[str, Any]] = []

    for n_elem, bins_tuple in SIZES_AND_BINS:
        for nb in bins_tuple:
            for wl in EXPERIMENT_WORKLOADS:
                for sd in TEST_SEEDS:
                    chunks = [
                        ch
                        for _, ch in generate_chunks(
                            wl,
                            num_chunks=num_chunks,
                            chunk_elements=n_elem,
                            num_bins=nb,
                            seed=sd,
                            dtype="int32",
                        )
                    ]
                    for var in variants:
                        per_chunk = _benchmark_single_variant_stream(var, chunks, nb, tuned_pooled, seed=sd)
                        for rec in per_chunk:
                            raw_rows.append(
                                {
                                    "timing_scope": "local_cpu_only",
                                    "variant": var,
                                    "n_elements": n_elem,
                                    "num_bins": nb,
                                    "workload": wl,
                                    "seed": sd,
                                    **rec,
                                }
                            )

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(out_dir / "cpu_microbenchmark_raw.csv", index=False)

    # Steady-state summary (drop chunk_id == 0 warm-up)
    steady = raw_df[raw_df["chunk_id"] != 0].copy()

    # Aggregate stream-level means per (variant, n_elements, num_bins, workload, seed)
    stream_means = (
        steady.groupby(["variant", "n_elements", "num_bins", "workload", "seed"], as_index=False)
        .agg(
            feat_extract_ms=("feat_extract_ms", "mean"),
            jsd_ms=("jsd_ms", "mean"),
            ctx_ms=("ctx_ms", "mean"),
            select_ms=("select_ms", "mean"),
            update_ms=("update_ms", "mean"),
            total_controller_ms=("total_controller_ms", "mean"),
            reuse_rate=("reused_decision", "mean"),
            bypass_rate=("bypassed_low_bins", "mean"),
        )
    )

    summary_rows: List[Dict[str, Any]] = []
    for (var, n_elem, nb), grp in stream_means.groupby(["variant", "n_elements", "num_bins"], sort=True):
        # Compute bootstrap CI across independent seed*workload stream means + overall chunk median/std
        sub_chunks = steady[(steady["variant"] == var) & (steady["n_elements"] == n_elem) & (steady["num_bins"] == nb)]
        m, ci_lo, ci_hi = bootstrap_mean_ci(grp["total_controller_ms"].to_numpy())
        summary_rows.append(
            {
                "timing_scope": "local_cpu_only",
                "variant": var,
                "n_elements": int(n_elem),
                "num_bins": int(nb),
                "n_streams": int(len(grp)),
                "feat_extract_ms_median": float(sub_chunks["feat_extract_ms"].median()),
                "jsd_ms_median": float(sub_chunks["jsd_ms"].median()),
                "ctx_ms_median": float(sub_chunks["ctx_ms"].median()),
                "select_ms_median": float(sub_chunks["select_ms"].median()),
                "update_ms_median": float(sub_chunks["update_ms"].median()),
                "total_ms_median": float(sub_chunks["total_controller_ms"].median()),
                "total_ms_mean": m,
                "total_ms_std": float(sub_chunks["total_controller_ms"].std()),
                "total_ms_ci95_low": ci_lo,
                "total_ms_ci95_high": ci_hi,
                "reuse_rate_pct": 100.0 * float(grp["reuse_rate"].mean()),
                "bypass_rate_pct": 100.0 * float(grp["bypass_rate"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "cpu_microbenchmark_summary.csv", index=False)

    # Paired CPU speedups vs baseline_driftaware on matched (n_elements, num_bins, workload, seed) streams
    base_streams = stream_means[stream_means["variant"] == "baseline_driftaware"].set_index(
        ["n_elements", "num_bins", "workload", "seed"]
    )["total_controller_ms"]

    paired_rows: List[Dict[str, Any]] = []
    for (var, n_elem, nb), grp in stream_means.groupby(["variant", "n_elements", "num_bins"], sort=True):
        if var == "baseline_driftaware":
            continue
        cur = grp.set_index(["n_elements", "num_bins", "workload", "seed"])["total_controller_ms"]
        diffs = (cur - base_streams.loc[cur.index]).to_numpy()
        ratios = (base_streams.loc[cur.index] / np.maximum(cur, 1e-9)).to_numpy()
        dm, d_lo, d_hi = bootstrap_mean_ci(diffs)
        rm, r_lo, r_hi = bootstrap_mean_ci(ratios)
        paired_rows.append(
            {
                "timing_scope": "local_cpu_only",
                "comparison": f"{var} - baseline_driftaware",
                "n_elements": int(n_elem),
                "num_bins": int(nb),
                "n_paired_streams": int(len(diffs)),
                "mean_diff_ms": dm,
                "diff_ci95_low_ms": d_lo,
                "diff_ci95_high_ms": d_hi,
                "mean_speedup_x": rm,
                "speedup_ci95_low_x": r_lo,
                "speedup_ci95_high_x": r_hi,
            }
        )
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "cpu_microbenchmark_paired.csv", index=False)
    return raw_df, summary_df, paired_df


def run_phase6_replay_comparison(
    out_dir: Path,
    tuned_map: Mapping[str, TunedSeed1Params],
    cpu_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Replay Phase 6 optimized/gated controllers on seed-2 Tesla T4 traces using newly measured local CPU overhead."""
    oh_colab = load_colab_host_overhead(RAW_RESULTS_DIR)
    # Extract newly measured 2^20 CPU overhead medians per bin count
    cpu_2p20 = cpu_summary_df[cpu_summary_df["n_elements"] == 2**20]

    def _get_medians(variant: str) -> Tuple[Dict[int, float], float, float]:
        sub = cpu_2p20[cpu_2p20["variant"] == variant]
        feat_by_bins = {int(r["num_bins"]): float(r["feat_extract_ms_median"]) for _, r in sub.iterrows()}
        sel = float(sub["select_ms_median"].median())
        upd = float(sub["update_ms_median"].median())
        return feat_by_bins, sel, upd

    exact_feat, exact_sel, exact_upd = _get_medians("opt_combined_exact")
    rule_fast_feat, rule_fast_sel, _ = _get_medians("opt_rule_fast")

    settings = {
        "bins_256_at_2p20": (256,),
        "bins_12288_at_2p20": (12288,),
        "pooled_all_bins_at_2p20": EXPERIMENT_BIN_SWEEP,
    }
    replay_rows: List[Dict[str, Any]] = []

    for setting_name, bins_tuple in settings.items():
        df_s2, rep_s2 = load_validated_setting_data(
            bins_tuple, chunk_size=2**20, workloads=EXPERIMENT_WORKLOADS, seed=2, raw_dir=RAW_RESULTS_DIR
        )
        rec_s2 = build_chunk_records(df_s2, EXPERIMENT_WORKLOADS, bins_tuple, seed=2)
        tuned = tuned_map[setting_name]

        for eval_scope, charge_oh in (("kernel_only", False), ("e2e_with_host_cpu", True)):
            # 1. Static_1 (best fixed baseline) + baseline rule_based + baseline driftaware_full
            for b_name in ("static_1", "rule_based", "driftaware_full"):
                runs = [
                    evaluate_policy_stream(
                        policy=b_name,
                        records=rec_s2,
                        repeat_lookup=rep_s2,
                        timing_mode="repeat_sampled",
                        overhead_dict=oh_colab,
                        tuned=tuned,
                        replay_seed=r_seed,
                        tie_break_order=(0, 1, 2),
                        charge_overhead=charge_oh,
                    )
                    for r_seed in range(5)
                ]
                cm, c_lo, c_hi = bootstrap_mean_ci([r["cum_time_ms"] for r in runs])
                rm, r_lo, r_hi = bootstrap_mean_ci([r["regret_vs_best_fixed_ms"] for r in runs])
                am, _, _ = bootstrap_mean_ci([r["selection_accuracy_pct"] for r in runs])
                replay_rows.append(
                    {
                        "provenance": "replay_derived_plus_colab_cpu" if charge_oh else "replay_derived_kernel_only",
                        "setting": setting_name,
                        "eval_scope": eval_scope,
                        "controller": f"baseline_{b_name}",
                        "cum_time_ms_mean": cm,
                        "cum_time_ms_ci95_low": c_lo,
                        "cum_time_ms_ci95_high": c_hi,
                        "regret_vs_best_fixed_ms_mean": rm,
                        "regret_ci95_low": r_lo,
                        "regret_ci95_high": r_hi,
                        "accuracy_pct_mean": am,
                        "best_fixed_total_ms": float(np.mean([r["best_fixed_total_ms"] for r in runs])),
                        "gated_skips_mean": 0.0,
                        "switches_mean": float("nan"),
                    }
                )

            # 2. Phase 6 variants using newly measured local CPU medians (tagged distinctly!)
            p6_specs = [
                (
                    "opt_combined_exact",
                    OverheadAwareConfig(variant="opt_exact"),
                    exact_feat,
                    exact_sel,
                    exact_upd,
                    0.0,
                ),
                (
                    "opt_combined_gated_k4",
                    OverheadAwareConfig(
                        variant="opt_gated",
                        decision_interval=4,
                        max_reuse_chunks=8,
                        min_expected_benefit_margin=0.015,
                        estimated_switch_cost_ms=0.005,
                        hysteresis_margin=0.015,
                        enable_low_bins_bypass=True,
                        skip_if_bins_below=tuned.rule_bins_cutoff,
                        drift_reconsider=True,
                    ),
                    exact_feat,
                    exact_sel,
                    exact_upd,
                    0.0005,
                ),
                (
                    "opt_rule_fast",
                    OverheadAwareConfig(
                        variant="opt_rule_fast",
                        enable_low_bins_bypass=True,
                        skip_if_bins_below=tuned.rule_bins_cutoff,
                    ),
                    rule_fast_feat,
                    rule_fast_sel,
                    0.0,
                    0.0,
                ),
            ]
            for label, cfg, fmap, sm, um, rm_reuse in p6_specs:
                runs = [
                    evaluate_overhead_aware_stream(
                        config=cfg,
                        records=rec_s2,
                        repeat_lookup=rep_s2,
                        timing_mode="repeat_sampled",
                        tuned=tuned,
                        feat_overhead_by_bins_ms=fmap,
                        select_overhead_ms=sm,
                        update_overhead_ms=um,
                        reuse_overhead_ms=rm_reuse,
                        replay_seed=r_seed,
                        tie_break_order=(0, 1, 2),
                        charge_overhead=charge_oh,
                    )
                    for r_seed in range(5)
                ]
                cm, c_lo, c_hi = bootstrap_mean_ci([r["cum_time_ms"] for r in runs])
                rm, r_lo, r_hi = bootstrap_mean_ci([r["regret_vs_best_fixed_ms"] for r in runs])
                am, _, _ = bootstrap_mean_ci([r["selection_accuracy_pct"] for r in runs])
                replay_rows.append(
                    {
                        "provenance": "replay_derived_plus_local_cpu" if charge_oh else "replay_derived_kernel_only",
                        "setting": setting_name,
                        "eval_scope": eval_scope,
                        "controller": label,
                        "cum_time_ms_mean": cm,
                        "cum_time_ms_ci95_low": c_lo,
                        "cum_time_ms_ci95_high": c_hi,
                        "regret_vs_best_fixed_ms_mean": rm,
                        "regret_ci95_low": r_lo,
                        "regret_ci95_high": r_hi,
                        "accuracy_pct_mean": am,
                        "best_fixed_total_ms": float(np.mean([r["best_fixed_total_ms"] for r in runs])),
                        "gated_skips_mean": float(np.mean([r["gated_skips"] for r in runs])),
                        "switches_mean": float(np.mean([r["strategy_switches"] for r in runs])),
                    }
                )

    out_df = pd.DataFrame(replay_rows)
    out_df.to_csv(out_dir / "phase6_replay_comparison.csv", index=False)
    return out_df


def run_live_gpu_benchmarks(out_dir: Path, tuned_map: Mapping[str, TunedSeed1Params]) -> Dict[str, Any]:
    """Run live end-to-end GPU+controller stream timing when NVIDIA GPU + nvcc are available."""
    if shutil.which("nvidia-smi") is None or shutil.which("nvcc") is None:
        return {
            "live_gpu_executed": False,
            "reason": "nvidia-smi or nvcc unavailable in current environment; Tesla T4 validation pending on Colab.",
        }

    from src.cuda_harness import CudaHistogramRunner, compile_cuda_library, detect_gpu_environment

    gpu_env = detect_gpu_environment()
    so_path = compile_cuda_library(arch_flag=gpu_env.arch_flag)
    tuned = tuned_map["pooled_all_bins_at_2p20"]
    rows: List[Dict[str, Any]] = []

    for n_elem, bins_tuple in ((2**20, EXPERIMENT_BIN_SWEEP), (2**22, (256,))):
        for nb in bins_tuple:
            for wl in EXPERIMENT_WORKLOADS:
                for sd in TEST_SEEDS:
                    chunks = [
                        ch
                        for _, ch in generate_chunks(
                            wl, num_chunks=40, chunk_elements=n_elem, num_bins=nb, seed=sd, dtype="int32"
                        )
                    ]
                    policies = [
                        ("static_1", None),
                        ("static_0", None),
                        ("opt_combined_exact", OverheadAwareConfig(variant="opt_exact")),
                        ("opt_combined_gated", OverheadAwareConfig(variant="opt_gated", enable_low_bins_bypass=True)),
                        ("opt_rule_fast", OverheadAwareConfig(variant="opt_rule_fast", enable_low_bins_bypass=True)),
                    ]
                    with CudaHistogramRunner(so_path) as runner:
                        runner.init(num_bins=nb, dtype="int32", max_n=n_elem, block_size=256, grid_size=256)
                        for p_name, p_cfg in policies:
                            ctrl = (
                                OverheadAwareController(num_bins=nb, tuned=tuned, config=p_cfg, seed=sd)
                                if p_cfg is not None
                                else None
                            )
                            total_e2e_ms = 0.0
                            total_ctrl_ms = 0.0
                            total_gpu_k_ms = 0.0
                            prev_arm = None
                            switches = 0
                            for ch in chunks:
                                t_all0 = time.perf_counter_ns()
                                if ctrl is not None:
                                    dec = ctrl.select_for_chunk(ch)
                                    arm = dec.chosen_arm
                                    ctrl_ms = dec.total_controller_ms
                                else:
                                    arm = 1 if p_name == "static_1" else 0
                                    ctrl_ms = 0.0
                                if prev_arm is not None and arm != prev_arm:
                                    switches += 1
                                prev_arm = arm
                                h2d_ms = runner.upload_chunk(ch)
                                k_arr, m_arr = runner.run_arm(arm=arm, n=n_elem, warmup=0, repeats=1)
                                hist, d2h_ms = runner.download_hist()
                                ref = np.bincount(ch.astype(np.int64, copy=False), minlength=nb).astype(np.uint32)
                                if not np.array_equal(hist, ref):
                                    raise RuntimeError(f"Histogram verification failed on {p_name} {wl} bins={nb} seed={sd}")
                                gpu_k = float(k_arr[0])
                                upd_ms = ctrl.observe_feedback(dec, kernel_ms=gpu_k, cpu_overhead_ms=ctrl_ms) if ctrl is not None else 0.0
                                total_e2e_ms += float(time.perf_counter_ns() - t_all0) * 1e-6
                                total_ctrl_ms += ctrl_ms + upd_ms
                                total_gpu_k_ms += gpu_k

                            rows.append(
                                {
                                    "gpu_name": gpu_env.gpu_name,
                                    "driver": gpu_env.driver,
                                    "cuda_version": gpu_env.cuda_version,
                                    "n_elements": n_elem,
                                    "num_bins": nb,
                                    "workload": wl,
                                    "seed": sd,
                                    "policy": p_name,
                                    "true_wall_e2e_ms": total_e2e_ms,
                                    "sum_gpu_kernel_ms": total_gpu_k_ms,
                                    "sum_controller_ms": total_ctrl_ms,
                                    "strategy_switches": switches,
                                    "correct": True,
                                }
                            )

    live_df = pd.DataFrame(rows)
    live_df.to_csv(out_dir / "live_gpu_e2e_benchmarks.csv", index=False)
    return {
        "live_gpu_executed": True,
        "gpu_name": gpu_env.gpu_name,
        "driver": gpu_env.driver,
        "cuda_version": gpu_env.cuda_version,
        "rows": len(live_df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 optimization benchmarks.")
    parser.add_argument("--chunks-per-stream", type=int, default=20, help="Chunks per stream for CPU microbenchmark.")
    parser.add_argument("--live-gpu", action="store_true", help="Attempt live CUDA benchmarks if nvidia-smi/nvcc exist.")
    args = parser.parse_args()

    out_dir = PHASE6_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tuned_map = _load_frozen_seed1_params()

    print("1/4 Running numerical parity audit...")
    num_df = run_numerical_parity_audit(out_dir)
    print(f"    Max feature abs err: {num_df['max_feature_abs_err'].max():.3e} | "
          f"Max LinUCB score abs err: {num_df['max_linucb_score_abs_err'].max():.3e} | "
          f"Drift/Arm mismatches: {int(num_df['drift_event_mismatches'].sum())}/{int(num_df['linucb_arm_mismatches'].sum())}")

    print("2/4 Running CPU microbenchmarks across seeds 2..6, 5 workloads, sizes 2^18..2^22...")
    _, cpu_summ, cpu_paired = run_cpu_microbenchmarks(out_dir, tuned_map, num_chunks=args.chunks_per_stream)
    print(f"    Saved {len(cpu_summ)} CPU summary rows and {len(cpu_paired)} paired speedup rows.")

    print("3/4 Running replay comparison (seed-2 Tesla T4 traces + measured CPU costs)...")
    rep_df = run_phase6_replay_comparison(out_dir, tuned_map, cpu_summ)
    print(f"    Saved {len(rep_df)} replay comparison rows.")

    live_status: Dict[str, Any] = {
        "live_gpu_executed": False,
        "reason": "Skipped (--live-gpu not set or local CPU-only environment).",
    }
    if args.live_gpu:
        print("4/4 Checking GPU runtime for live CUDA benchmarks...")
        live_status = run_live_gpu_benchmarks(out_dir, tuned_map)
        print("   ", live_status)
    else:
        print("4/4 Live GPU execution skipped locally (no --live-gpu).")

    meta = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "test_seeds": list(TEST_SEEDS),
        "chunks_per_stream_cpu_bench": args.chunks_per_stream,
        "live_gpu_status": live_status,
    }
    (out_dir / "phase6_run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Phase 6 outputs written to {out_dir}")


if __name__ == "__main__":
    main()
