"""Phase 8.4 Runtime Overhead and Reproducibility Audit Driver.

Measures component-level and end-to-end CPU controller overhead for the
integrated Phase 8.3 ``HybridStrategyAwareController`` (with
``StrategyRelevanceDriftDetector`` disabled vs. enabled), separated strictly
across Tier 0 (bypass), Tier 2 (confident rules), and Tier 3 (gray-zone LinUCB),
plus isolated Phase 6 reference components.

Preservation guarantees:
  - Strictly read-only relative to F1-F6 code/datasets, Phase 6 modules,
    CUDA sources, and Phase 8.1-8.3 source modules.
  - Writes outputs ONLY to ``experiments/results/phase8_4_audit/``.
  - Never calibrates on held-out seeds ``2..6`` (uses frozen ``seed=1`` defaults).
  - Never fabricates GPU measurements when CUDA is unavailable locally.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adaptive_controller import CONTEXT_DIM_6D
from src.data_generator import generate_chunks
from src.hybrid_strategy_aware_controller import (
    HybridControllerConfig,
    HybridStrategyAwareController,
    Seed1HybridCalibration,
)
from src.optimized_drift_detector import OptimizedJSDDriftDetector
from src.optimized_feature_extractor import (
    DEFAULT_SUBSAMPLE_SIZE,
    extract_collision_prob_only,
    fast_extract_subsample_features,
)
from src.optimized_linucb import OptimizedDisjointLinUCB
from src.strategy_relevance_drift_detector import (
    StrategyRelevanceDriftConfig,
    StrategyRelevanceDriftDetector,
)

DEFAULT_OUT_DIR: Path = Path(__file__).resolve().parent / "results" / "phase8_4_audit"
ALL_WORKLOADS: Tuple[str, ...] = (
    "uniform",
    "moderate_skew",
    "extreme_skew",
    "scheduled_dynamic",
    "rotating_dynamic",
)
HELD_OUT_SEEDS: Tuple[int, ...] = (2, 3, 4, 5, 6)
BIN_SWEEP: Tuple[int, ...] = (256, 12288)
EXTENDED_BIN_SWEEP: Tuple[int, ...] = (256, 4096, 8192, 12288)


def detect_hardware_and_gpu() -> Dict[str, Any]:
    """Inspect local Python, NumPy, OS, CPU, and NVIDIA GPU availability."""
    info: Dict[str, Any] = {
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "nvidia_smi_path": shutil.which("nvidia-smi"),
        "nvcc_path": shutil.which("nvcc"),
        "nvidia_gpu_available": False,
        "gpu_devices": [],
        "measurement_scope": "cpu_only_host_controller_overhead",
    }
    if info["nvidia_smi_path"]:
        try:
            proc = subprocess.run(
                [
                    info["nvidia_smi_path"],
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info["nvidia_gpu_available"] = True
                info["gpu_devices"] = [line.strip() for line in proc.stdout.strip().splitlines()]
        except Exception as exc:  # pragma: no cover - defensive probe
            info["nvidia_probe_error"] = str(exc)
    return info


def summarize_ms(values_ms: Sequence[float]) -> Dict[str, float]:
    """Compute exact distribution statistics over latency samples in ms."""
    arr = np.asarray(values_ms, dtype=np.float64)
    if arr.size == 0:
        return {
            "median_ms": float("nan"),
            "mean_ms": float("nan"),
            "std_ms": float("nan"),
            "p95_ms": float("nan"),
            "min_ms": float("nan"),
            "max_ms": float("nan"),
        }
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def seed_clustered_bootstrap_ci(
    seed_diffs: Sequence[float],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute bootstrap 95% CI resampling strictly over independent workload seeds."""
    arr = np.asarray(seed_diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean_diff_ms": float("nan"), "ci95_low_ms": float("nan"), "ci95_high_ms": float("nan")}
    if n == 1:
        v = float(arr[0])
        return {"mean_diff_ms": v, "ci95_low_ms": v, "ci95_high_ms": v}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return {
        "mean_diff_ms": float(np.mean(arr)),
        "ci95_low_ms": float(np.percentile(means, 2.5)),
        "ci95_high_ms": float(np.percentile(means, 97.5)),
    }


def _make_gray_zone_stream(
    num_bins: int,
    num_chunks: int,
    chunk_elements: int,
    seed: int,
) -> List[np.ndarray]:
    """Deterministic gray-zone stream (~0.00095 collision_prob inside [0.000415, 0.001661])."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, num_bins, 8400]))
    stream: List[np.ndarray] = []
    hot_fraction = 0.029
    n_hot = int(round(hot_fraction * chunk_elements))
    n_unif = chunk_elements - n_hot
    for _ in range(num_chunks):
        unif = rng.integers(0, num_bins, size=n_unif, dtype=np.int32)
        hot = np.zeros(n_hot, dtype=np.int32)
        combined = np.concatenate([unif, hot])
        rng.shuffle(combined)
        stream.append(combined)
    return stream


def _time_callable_ns(
    fn: Callable[[], Any],
    warmup_reps: int,
    measured_reps: int,
) -> List[float]:
    for _ in range(warmup_reps):
        fn()
    out_ms: List[float] = []
    for _ in range(measured_reps):
        t0 = time.perf_counter_ns()
        fn()
        out_ms.append(float(time.perf_counter_ns() - t0) * 1e-6)
    return out_ms


def measure_isolated_components(
    seeds: Sequence[int],
    num_bins_list: Sequence[int],
    chunk_elements: int,
    sample_size: int,
    warmup_reps: int,
    measured_reps: int,
) -> pd.DataFrame:
    """Measure isolated feature, drift, and LinUCB primitives across seeds and bin counts."""
    rows: List[Dict[str, Any]] = []
    cal = Seed1HybridCalibration()

    # Pre-generate one deterministic mixed 4-chunk stream per (seed, num_bins)
    for num_bins in num_bins_list:
        per_seed_timings: Dict[str, List[float]] = {
            "p6_coll_only_ms": [],
            "p6_subsample_no_jsd_ms": [],
            "p6_subsample_with_jsd_ms": [],
            "p82_drift_is_probs_ms": [],
            "p82_drift_raw_chunk_ms": [],
            "p6_opt_jsd_is_probs_ms": [],
            "p6_opt_linucb_select_ms": [],
            "p6_opt_linucb_update_ms": [],
        }
        chunks_measured = 0

        for sd in seeds:
            chunks = [
                ch
                for _, ch in generate_chunks(
                    "scheduled_dynamic",
                    chunk_elements=chunk_elements,
                    num_chunks=8,
                    num_bins=num_bins,
                    seed=sd,
                    dtype="int32",
                )
            ]
            chunks_measured = len(chunks)
            # Extract deterministic probability vectors and contexts outside timing
            probs_seq: List[np.ndarray] = []
            ctxs: List[np.ndarray] = []
            prev_p: Optional[np.ndarray] = None
            for cid, ch in enumerate(chunks):
                f, p = fast_extract_subsample_features(
                    ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=sd * 100 + cid, prev_probs=prev_p
                )
                probs_seq.append(p.copy())
                prev_p = p.copy()
                ctxs.append(
                    np.array(
                        [
                            1.0,
                            f["collision_prob"],
                            f["normalized_entropy"],
                            f["max_bin_share"],
                            f["jsd_prev"],
                            float(np.log2(float(num_bins))),
                        ],
                        dtype=np.float64,
                    )
                )

            # Warmup & timed sweeps per chunk (aggregated outside I/O)
            det_rel_probs = StrategyRelevanceDriftDetector(num_bins=num_bins, seed=sd)
            det_rel_raw = StrategyRelevanceDriftDetector(num_bins=num_bins, seed=sd)
            det_jsd = OptimizedJSDDriftDetector(num_bins=num_bins, threshold=0.3)
            lin = OptimizedDisjointLinUCB(
                num_arms=3,
                context_dim=CONTEXT_DIM_6D,
                alpha=0.25,
                enable_alpha_boost=False,
                enable_decay=False,
            )

            # Warmup cycles
            for _ in range(warmup_reps):
                det_rel_probs.reset()
                det_rel_raw.reset()
                det_jsd.reset()
                lin.reset()
                p_prev_w: Optional[np.ndarray] = None
                for cid, ch in enumerate(chunks):
                    extract_collision_prob_only(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=cid)
                    fast_extract_subsample_features(
                        ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=cid, prev_probs=None, include_freq_variance=False
                    )
                    _, p_cur = fast_extract_subsample_features(
                        ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=cid, prev_probs=p_prev_w, include_freq_variance=False
                    )
                    p_prev_w = p_cur
                    det_rel_probs.update(probs_seq[cid], is_probs=True)
                    det_rel_raw.update(ch, is_probs=False)
                    det_jsd.update(probs_seq[cid], is_probs=True)
                    a_w, _, _, _ = lin.select_arm_fast(ctxs[cid], drift_flag=False)
                    lin.update(a_w, 0.5, context=None)

            # Measured reps
            for _ in range(measured_reps):
                det_rel_probs.reset()
                det_rel_raw.reset()
                det_jsd.reset()
                lin.reset()
                p_prev_m: Optional[np.ndarray] = None
                for cid, ch in enumerate(chunks):
                    t0 = time.perf_counter_ns()
                    extract_collision_prob_only(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=cid)
                    per_seed_timings["p6_coll_only_ms"].append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    fast_extract_subsample_features(
                        ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=cid, prev_probs=None, include_freq_variance=False
                    )
                    per_seed_timings["p6_subsample_no_jsd_ms"].append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    _, p_cur = fast_extract_subsample_features(
                        ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=cid, prev_probs=p_prev_m, include_freq_variance=False
                    )
                    per_seed_timings["p6_subsample_with_jsd_ms"].append(float(time.perf_counter_ns() - t0) * 1e-6)
                    p_prev_m = p_cur

                    t0 = time.perf_counter_ns()
                    det_rel_probs.update(probs_seq[cid], is_probs=True)
                    per_seed_timings["p82_drift_is_probs_ms"].append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    det_rel_raw.update(ch, is_probs=False)
                    per_seed_timings["p82_drift_raw_chunk_ms"].append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    det_jsd.update(probs_seq[cid], is_probs=True)
                    per_seed_timings["p6_opt_jsd_is_probs_ms"].append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    arm_m, _, _, _ = lin.select_arm_fast(ctxs[cid], drift_flag=False)
                    per_seed_timings["p6_opt_linucb_select_ms"].append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    lin.update(arm_m, 0.5, context=None)
                    per_seed_timings["p6_opt_linucb_update_ms"].append(float(time.perf_counter_ns() - t0) * 1e-6)

        for comp_name, vals in per_seed_timings.items():
            stats = summarize_ms(vals)
            rows.append(
                {
                    "component": comp_name,
                    "num_bins": int(num_bins),
                    "n_elements": int(chunk_elements),
                    "sample_size": int(sample_size),
                    "n_independent_seeds": len(seeds),
                    "chunks_per_seed": int(chunks_measured),
                    "warmup_reps": int(warmup_reps),
                    "measured_reps": int(measured_reps),
                    "total_samples": len(vals),
                    **stats,
                }
            )
    return pd.DataFrame(rows)


def _run_controller_stream(
    ctrl: HybridStrategyAwareController,
    chunks: Sequence[np.ndarray],
    warmup_reps: int,
    measured_reps: int,
    simulated_kernel_ms_fn: Callable[[int, int], float],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Measure per-chunk external and internal timings across deterministic repetitions."""
    for _ in range(warmup_reps):
        ctrl.reset()
        for cid, ch in enumerate(chunks):
            d = ctrl.select_for_chunk(ch)
            ctrl.observe_feedback(d, kernel_ms=simulated_kernel_ms_fn(cid, d.chosen_arm))

    records: List[Dict[str, Any]] = []
    last_counters: Dict[str, int] = {}
    for rep in range(measured_reps):
        ctrl.reset()
        for cid, ch in enumerate(chunks):
            t0 = time.perf_counter_ns()
            dec = ctrl.select_for_chunk(ch)
            ext_select_ms = float(time.perf_counter_ns() - t0) * 1e-6

            k_ms = simulated_kernel_ms_fn(cid, dec.chosen_arm)
            tf0 = time.perf_counter_ns()
            upd_ms = ctrl.observe_feedback(dec, kernel_ms=k_ms)
            ext_feedback_ms = float(time.perf_counter_ns() - tf0) * 1e-6

            records.append(
                {
                    "rep": rep,
                    "chunk_id": cid,
                    "tier_used": dec.tier_used,
                    "used_bandit": dec.used_bandit,
                    "chosen_arm": dec.chosen_arm,
                    "drift_detector_ran": dec.drift_detector_ran,
                    "drift_detected": dec.drift_detected,
                    "strategy_relevant_drift": dec.strategy_relevant_drift,
                    "reevaluation_triggered": dec.reevaluation_triggered,
                    "linucb_invoked_on_reeval": dec.linucb_invoked_on_reeval,
                    "feat_extract_ms": dec.feat_extract_ms,
                    "drift_check_ms": dec.drift_check_ms,
                    "select_ms": dec.select_ms,
                    "internal_controller_ms": dec.total_controller_ms,
                    "ext_select_ms": ext_select_ms,
                    "update_ms": upd_ms,
                    "ext_feedback_ms": ext_feedback_ms,
                    "ext_total_ms": ext_select_ms + ext_feedback_ms,
                }
            )
        last_counters = {
            "tier0_bypass_count": ctrl.tier0_bypass_count,
            "tier0_probe_count": ctrl.tier0_probe_count,
            "tier2_rule_count": ctrl.tier2_rule_count,
            "bandit_select_count": ctrl.bandit_select_count,
            "bandit_update_count": ctrl.bandit_update_count,
            "drift_check_count": ctrl.drift_check_count,
            "drift_detected_count": ctrl.drift_detected_count,
            "strategy_relevant_drift_count": ctrl.strategy_relevant_drift_count,
            "reevaluation_count": ctrl.reevaluation_count,
            "latency_feedback_count": ctrl.latency_feedback_count,
            "subsample_extract_count": ctrl.subsample_extract_count,
        }
    return records, last_counters


def run_audit_benchmarks(
    out_dir: Path = DEFAULT_OUT_DIR,
    seeds: Sequence[int] = HELD_OUT_SEEDS,
    workloads: Sequence[str] = ALL_WORKLOADS,
    num_bins_list: Sequence[int] = BIN_SWEEP,
    chunk_elements: int = 2**20,
    chunks_per_stream: int = 16,
    sample_size: int = DEFAULT_SUBSAMPLE_SIZE,
    warmup_reps: int = 1,
    measured_reps: int = 3,
    gray_chunks_per_seed: int = 12,
) -> Dict[str, Any]:
    """Execute full Phase 8.4 reproducible CPU audit benchmarks and save CSV/JSON outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware_and_gpu()
    cal = Seed1HybridCalibration()

    # 1. Isolated component baseline & Phase 8.2 vs Phase 6 checks
    iso_df = measure_isolated_components(
        seeds=seeds,
        num_bins_list=num_bins_list,
        chunk_elements=chunk_elements,
        sample_size=sample_size,
        warmup_reps=warmup_reps,
        measured_reps=measured_reps,
    )
    iso_df.to_csv(out_dir / "phase8_4_isolated_components.csv", index=False)

    # 2. Paired controller runs on standard 5 workloads x seeds (Tier 0 @ 256 vs Tier 2 @ 12288)
    #    PLUS dedicated Tier 3 gray-zone streams @ 12288 bins across independent seeds.
    raw_stream_rows: List[Dict[str, Any]] = []
    seed_level_rows: List[Dict[str, Any]] = []

    def _standard_kernel_sim(cid: int, arm: int) -> float:
        base = (0.12, 0.17, 0.21)[arm]
        return base + 0.0005 * float(cid % 3)

    # Evaluate standard matrix + Tier 3 gray-zone matrix
    scenarios: List[Tuple[str, int, Sequence[str]]] = []
    for nb in num_bins_list:
        bucket = "tier0_low_bins" if nb < cal.bypass_bins_cutoff else "tier2_confident_high_bins"
        scenarios.append((bucket, int(nb), workloads))
    if 12288 in num_bins_list:
        scenarios.append(("tier3_gray_zone", 12288, ("gray_zone",)))

    for tier_bucket, num_bins, wl_group in scenarios:
        for wl in wl_group:
            for sd in seeds:
                # Deterministic identical chunks shared across Mode A & Mode B
                if wl == "gray_zone":
                    chunks = _make_gray_zone_stream(
                        num_bins=num_bins,
                        num_chunks=gray_chunks_per_seed,
                        chunk_elements=chunk_elements,
                        seed=sd,
                    )
                else:
                    chunks = [
                        ch
                        for _, ch in generate_chunks(
                            wl,
                            chunk_elements=chunk_elements,
                            num_chunks=chunks_per_stream,
                            num_bins=num_bins,
                            seed=sd,
                            dtype="int32",
                        )
                    ]

                mode_recs: Dict[str, List[Dict[str, Any]]] = {}
                for mode_name, det_flag in (("detector_disabled", False), ("detector_enabled", True)):
                    cfg = HybridControllerConfig(
                        sample_size=sample_size,
                        enable_drift_detector=det_flag,
                        tier0_probe_interval=50,
                    )
                    ctrl = HybridStrategyAwareController(
                        num_bins=num_bins,
                        calibration=cal,
                        config=cfg,
                        seed=sd,
                    )
                    recs, cnts = _run_controller_stream(
                        ctrl=ctrl,
                        chunks=chunks,
                        warmup_reps=warmup_reps,
                        measured_reps=measured_reps,
                        simulated_kernel_ms_fn=_standard_kernel_sim,
                    )
                    mode_recs[mode_name] = recs
                    for r in recs:
                        raw_stream_rows.append(
                            {
                                "tier_bucket": tier_bucket,
                                "num_bins": num_bins,
                                "n_elements": chunk_elements,
                                "workload": wl,
                                "seed": sd,
                                "mode": mode_name,
                                **r,
                            }
                        )

                    # Seed-level summary (strictly 1 observation per independent seed)
                    df_r = pd.DataFrame(recs)
                    seed_level_rows.append(
                        {
                            "tier_bucket": tier_bucket,
                            "num_bins": num_bins,
                            "n_elements": chunk_elements,
                            "workload": wl,
                            "seed": sd,
                            "mode": mode_name,
                            "chunks_per_seed": len(chunks),
                            "measured_reps": measured_reps,
                            "feat_extract_ms_median": float(df_r["feat_extract_ms"].median()),
                            "drift_check_ms_median": float(df_r["drift_check_ms"].median()),
                            "select_ms_median": float(df_r["select_ms"].median()),
                            "ext_select_ms_median": float(df_r["ext_select_ms"].median()),
                            "ext_feedback_ms_median": float(df_r["ext_feedback_ms"].median()),
                            "ext_total_ms_median": float(df_r["ext_total_ms"].median()),
                            "ext_total_ms_mean": float(df_r["ext_total_ms"].mean()),
                            **cnts,
                        }
                    )

    raw_df = pd.DataFrame(raw_stream_rows)
    seed_df = pd.DataFrame(seed_level_rows)
    seed_df.to_csv(out_dir / "phase8_4_per_seed_details.csv", index=False)

    # 3. Tier-separated summary table (Mode A vs Mode B) across actual observed tier_used
    summary_rows: List[Dict[str, Any]] = []
    for (tier_bucket, num_bins, wl, mode), grp in raw_df.groupby(
        ["tier_bucket", "num_bins", "workload", "mode"], sort=False
    ):
        tot_s = summarize_ms(grp["ext_total_ms"].to_numpy())
        sel_s = summarize_ms(grp["ext_select_ms"].to_numpy())
        fb_s = summarize_ms(grp["ext_feedback_ms"].to_numpy())
        feat_s = summarize_ms(grp["feat_extract_ms"].to_numpy())
        drift_s = summarize_ms(grp["drift_check_ms"].to_numpy())
        lin_s = summarize_ms(grp["select_ms"].to_numpy())
        upd_s = summarize_ms(grp["update_ms"].to_numpy())

        summary_rows.append(
            {
                "tier_bucket": tier_bucket,
                "num_bins": int(num_bins),
                "n_elements": int(chunk_elements),
                "workload": wl,
                "mode": mode,
                "n_independent_seeds": int(grp["seed"].nunique()),
                "chunks_per_seed": int(grp["chunk_id"].nunique()),
                "warmup_reps": int(warmup_reps),
                "measured_reps": int(measured_reps),
                "total_chunk_evals": int(len(grp)),
                "feat_extract_ms_median": feat_s["median_ms"],
                "feat_extract_ms_mean": feat_s["mean_ms"],
                "drift_check_ms_median": drift_s["median_ms"],
                "drift_check_ms_mean": drift_s["mean_ms"],
                "select_ms_median": lin_s["median_ms"],
                "update_ms_median": upd_s["median_ms"],
                "ext_select_ms_median": sel_s["median_ms"],
                "ext_feedback_ms_median": fb_s["median_ms"],
                "ext_total_ms_median": tot_s["median_ms"],
                "ext_total_ms_mean": tot_s["mean_ms"],
                "ext_total_ms_std": tot_s["std_ms"],
                "ext_total_ms_p95": tot_s["p95_ms"],
                "ext_total_ms_min": tot_s["min_ms"],
                "ext_total_ms_max": tot_s["max_ms"],
                "bandit_select_rate_pct": 100.0 * float(grp["used_bandit"].mean()),
                "drift_detected_rate_pct": 100.0 * float(grp["drift_detected"].mean()),
                "strategy_relevant_rate_pct": 100.0 * float(grp["strategy_relevant_drift"].mean()),
            }
        )

    # Also add clean pooled-by-tier_bucket rows (never pooling Tier 0, Tier 2, Tier 3 together!)
    for (tier_bucket, num_bins, mode), grp in raw_df.groupby(
        ["tier_bucket", "num_bins", "mode"], sort=False
    ):
        tot_s = summarize_ms(grp["ext_total_ms"].to_numpy())
        sel_s = summarize_ms(grp["ext_select_ms"].to_numpy())
        fb_s = summarize_ms(grp["ext_feedback_ms"].to_numpy())
        feat_s = summarize_ms(grp["feat_extract_ms"].to_numpy())
        drift_s = summarize_ms(grp["drift_check_ms"].to_numpy())
        lin_s = summarize_ms(grp["select_ms"].to_numpy())
        upd_s = summarize_ms(grp["update_ms"].to_numpy())

        summary_rows.append(
            {
                "tier_bucket": tier_bucket,
                "num_bins": int(num_bins),
                "n_elements": int(chunk_elements),
                "workload": "ALL_IN_TIER",
                "mode": mode,
                "n_independent_seeds": int(grp["seed"].nunique()),
                "chunks_per_seed": int(grp.groupby(["workload", "seed"]).ngroups and len(grp) // (int(grp["seed"].nunique()) * measured_reps)),
                "warmup_reps": int(warmup_reps),
                "measured_reps": int(measured_reps),
                "total_chunk_evals": int(len(grp)),
                "feat_extract_ms_median": feat_s["median_ms"],
                "feat_extract_ms_mean": feat_s["mean_ms"],
                "drift_check_ms_median": drift_s["median_ms"],
                "drift_check_ms_mean": drift_s["mean_ms"],
                "select_ms_median": lin_s["median_ms"],
                "update_ms_median": upd_s["median_ms"],
                "ext_select_ms_median": sel_s["median_ms"],
                "ext_feedback_ms_median": fb_s["median_ms"],
                "ext_total_ms_median": tot_s["median_ms"],
                "ext_total_ms_mean": tot_s["mean_ms"],
                "ext_total_ms_std": tot_s["std_ms"],
                "ext_total_ms_p95": tot_s["p95_ms"],
                "ext_total_ms_min": tot_s["min_ms"],
                "ext_total_ms_max": tot_s["max_ms"],
                "bandit_select_rate_pct": 100.0 * float(grp["used_bandit"].mean()),
                "drift_detected_rate_pct": 100.0 * float(grp["drift_detected"].mean()),
                "strategy_relevant_rate_pct": 100.0 * float(grp["strategy_relevant_drift"].mean()),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "phase8_4_controller_summary.csv", index=False)

    # 4. Seed-clustered paired differences (enabled - disabled)
    paired_rows: List[Dict[str, Any]] = []
    for (tier_bucket, num_bins, wl), grp in seed_df.groupby(
        ["tier_bucket", "num_bins", "workload"], sort=False
    ):
        dis = grp[grp["mode"] == "detector_disabled"].set_index("seed")
        ena = grp[grp["mode"] == "detector_enabled"].set_index("seed")
        common_seeds = sorted(set(dis.index).intersection(ena.index))
        diffs_med = [
            float(ena.loc[s, "ext_total_ms_median"] - dis.loc[s, "ext_total_ms_median"])
            for s in common_seeds
        ]
        diffs_mean = [
            float(ena.loc[s, "ext_total_ms_mean"] - dis.loc[s, "ext_total_ms_mean"])
            for s in common_seeds
        ]
        ci_med = seed_clustered_bootstrap_ci(diffs_med)
        ci_mean = seed_clustered_bootstrap_ci(diffs_mean)
        paired_rows.append(
            {
                "tier_bucket": tier_bucket,
                "num_bins": int(num_bins),
                "workload": wl,
                "n_independent_seeds": len(common_seeds),
                "seeds": ",".join(str(s) for s in common_seeds),
                "disabled_median_of_seed_medians_ms": float(np.median(dis.loc[common_seeds, "ext_total_ms_median"])),
                "enabled_median_of_seed_medians_ms": float(np.median(ena.loc[common_seeds, "ext_total_ms_median"])),
                "paired_median_diff_mean_ms": ci_med["mean_diff_ms"],
                "paired_median_diff_ci95_low_ms": ci_med["ci95_low_ms"],
                "paired_median_diff_ci95_high_ms": ci_med["ci95_high_ms"],
                "paired_mean_diff_mean_ms": ci_mean["mean_diff_ms"],
                "paired_mean_diff_ci95_low_ms": ci_mean["ci95_low_ms"],
                "paired_mean_diff_ci95_high_ms": ci_mean["ci95_high_ms"],
                "per_seed_median_diffs_ms": json.dumps([round(x, 6) for x in diffs_med]),
            }
        )

    # Also compute tier_bucket-level paired summary over independent seeds (averaging across the 5 workloads within each seed!)
    for (tier_bucket, num_bins), grp in seed_df.groupby(["tier_bucket", "num_bins"], sort=False):
        by_seed_mode = grp.groupby(["seed", "mode"])[
            ["ext_total_ms_median", "ext_total_ms_mean"]
        ].mean().unstack("mode")
        common_seeds = sorted(by_seed_mode.index.tolist())
        diffs_med = [
            float(by_seed_mode.loc[s, ("ext_total_ms_median", "detector_enabled")] - by_seed_mode.loc[s, ("ext_total_ms_median", "detector_disabled")])
            for s in common_seeds
        ]
        diffs_mean = [
            float(by_seed_mode.loc[s, ("ext_total_ms_mean", "detector_enabled")] - by_seed_mode.loc[s, ("ext_total_ms_mean", "detector_disabled")])
            for s in common_seeds
        ]
        ci_med = seed_clustered_bootstrap_ci(diffs_med)
        ci_mean = seed_clustered_bootstrap_ci(diffs_mean)
        paired_rows.append(
            {
                "tier_bucket": tier_bucket,
                "num_bins": int(num_bins),
                "workload": "SEED_CLUSTERED_ALL",
                "n_independent_seeds": len(common_seeds),
                "seeds": ",".join(str(s) for s in common_seeds),
                "disabled_median_of_seed_medians_ms": float(
                    np.median([by_seed_mode.loc[s, ("ext_total_ms_median", "detector_disabled")] for s in common_seeds])
                ),
                "enabled_median_of_seed_medians_ms": float(
                    np.median([by_seed_mode.loc[s, ("ext_total_ms_median", "detector_enabled")] for s in common_seeds])
                ),
                "paired_median_diff_mean_ms": ci_med["mean_diff_ms"],
                "paired_median_diff_ci95_low_ms": ci_med["ci95_low_ms"],
                "paired_median_diff_ci95_high_ms": ci_med["ci95_high_ms"],
                "paired_mean_diff_mean_ms": ci_mean["mean_diff_ms"],
                "paired_mean_diff_ci95_low_ms": ci_mean["ci95_low_ms"],
                "paired_mean_diff_ci95_high_ms": ci_mean["ci95_high_ms"],
                "per_seed_median_diffs_ms": json.dumps([round(x, 6) for x in diffs_med]),
            }
        )

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "phase8_4_paired_seed_comparison.csv", index=False)

    metadata: Dict[str, Any] = {
        "phase": "8.4",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw,
        "configuration": {
            "seeds": list(seeds),
            "calibration_seed_excluded": 1,
            "workloads": list(workloads),
            "num_bins_list": list(num_bins_list),
            "chunk_elements": int(chunk_elements),
            "chunks_per_stream": int(chunks_per_stream),
            "gray_chunks_per_seed": int(gray_chunks_per_seed),
            "sample_size": int(sample_size),
            "warmup_reps": int(warmup_reps),
            "measured_reps": int(measured_reps),
            "seed1_calibration": {
                "bypass_bins_cutoff": cal.bypass_bins_cutoff,
                "rule_bins_cutoff": cal.rule_bins_cutoff,
                "rule_coll_cutoff": cal.rule_coll_cutoff,
                "gray_zone_low": cal.gray_zone_low,
                "gray_zone_high": cal.gray_zone_high,
            },
        },
        "output_files": [
            "phase8_4_metadata.json",
            "phase8_4_isolated_components.csv",
            "phase8_4_per_seed_details.csv",
            "phase8_4_controller_summary.csv",
            "phase8_4_paired_seed_comparison.csv",
        ],
    }
    with open(out_dir / "phase8_4_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Phase 8.4 correctness/overhead CPU audit benchmarks.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--seeds", type=int, nargs="+", default=list(HELD_OUT_SEEDS))
    p.add_argument("--workloads", type=str, nargs="+", default=list(ALL_WORKLOADS))
    p.add_argument("--num-bins", type=int, nargs="+", default=list(BIN_SWEEP))
    p.add_argument("--chunk-elements", type=int, default=2**20)
    p.add_argument("--chunks-per-stream", type=int, default=16)
    p.add_argument("--gray-chunks-per-seed", type=int, default=12)
    p.add_argument("--sample-size", type=int, default=DEFAULT_SUBSAMPLE_SIZE)
    p.add_argument("--warmup-reps", type=int, default=1)
    p.add_argument("--measured-reps", type=int, default=3)
    return p.parse_args(argv)


def main() -> None:
    args = _parse_args()
    meta = run_audit_benchmarks(
        out_dir=args.out_dir,
        seeds=args.seeds,
        workloads=args.workloads,
        num_bins_list=args.num_bins,
        chunk_elements=args.chunk_elements,
        chunks_per_stream=args.chunks_per_stream,
        sample_size=args.sample_size,
        warmup_reps=args.warmup_reps,
        measured_reps=args.measured_reps,
        gray_chunks_per_seed=args.gray_chunks_per_seed,
    )
    print("Phase 8.4 benchmark complete:", json.dumps(meta["configuration"], indent=2))


if __name__ == "__main__":
    main()
