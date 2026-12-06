"""Phase 8.5 Optimization Benchmark Suite.

Compares before vs. after CPU overhead for:
  1. Isolated precomputed-signature vs. probability-vector drift detector update.
  2. Isolated rolling latency MAD implementations (NumPy median vs. exact sorted Python vs. statistics).
  3. Integrated controller across Tier 0 (256 bins), Tier 2 (12,288 bins), and Tier 3
     gray zone (12,288 bins) on held-out seeds 2..6 at N = 2^20.

Strictly writes CSV/JSON outputs to ``experiments/results/phase8_5_optimization/``
and compares against recorded Phase 8.4 baselines without modifying protected code.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_phase8_4_audit import (
    ALL_WORKLOADS,
    HELD_OUT_SEEDS,
    _make_gray_zone_stream,
    _run_controller_stream,
    detect_hardware_and_gpu,
    seed_clustered_bootstrap_ci,
    summarize_ms,
)
from src.data_generator import generate_chunks
from src.hybrid_strategy_aware_controller import (
    HybridControllerConfig,
    HybridStrategyAwareController,
    Seed1HybridCalibration,
)
from src.optimized_feature_extractor import (
    DEFAULT_SUBSAMPLE_SIZE,
    fast_extract_subsample_features,
)
from src.strategy_relevance_drift_detector import (
    ContentionSignature,
    StrategyRelevanceDriftDetector,
    compute_rolling_median_mad,
)

PHASE84_OUT_DIR: Path = Path(__file__).resolve().parent / "results" / "phase8_4_audit"
DEFAULT_OUT_DIR: Path = Path(__file__).resolve().parent / "results" / "phase8_5_optimization"

PHASE84_BASELINES_MS: Dict[Tuple[str, str], float] = {
    ("tier0_low_bins", "detector_enabled"): 0.0517,
    ("tier2_confident_high_bins", "detector_enabled"): 0.6941,
    ("tier3_gray_zone", "detector_enabled"): 1.2945,
    ("tier0_low_bins", "detector_disabled"): 0.0112,
    ("tier2_confident_high_bins", "detector_disabled"): 0.3573,
    ("tier3_gray_zone", "detector_disabled"): 1.3680,
}


def _med_mad_numpy(buf: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(buf, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return med, mad


def _med_mad_statistics(buf: Sequence[float]) -> Tuple[float, float]:
    med = float(statistics.median(buf))
    mad = float(statistics.median(abs(v - med) for v in buf))
    return med, mad


def benchmark_isolated_components_phase85(
    seeds: Sequence[int],
    num_bins_list: Sequence[int],
    chunk_elements: int,
    sample_size: int,
    warmup_reps: int,
    measured_reps: int,
) -> pd.DataFrame:
    """Benchmark Optimization A (precomputed sig vs probs) and Optimization B (latency MAD)."""
    rows: List[Dict[str, Any]] = []

    # 1. Drift detector update(probs) vs update_from_signature(sig)
    for num_bins in num_bins_list:
        probs_times: List[float] = []
        sig_kw_times: List[float] = []
        sig_api_times: List[float] = []
        chunks_per_seed = 8

        for sd in seeds:
            chunks = [
                ch
                for _, ch in generate_chunks(
                    "scheduled_dynamic",
                    chunk_elements=chunk_elements,
                    num_chunks=chunks_per_seed,
                    num_bins=num_bins,
                    seed=sd,
                    dtype="int32",
                )
            ]
            probs_seq: List[np.ndarray] = []
            sigs_seq: List[ContentionSignature] = []
            for cid, ch in enumerate(chunks):
                feats, p = fast_extract_subsample_features(
                    ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=sd * 100 + cid
                )
                probs_seq.append(p.copy())
                sigs_seq.append(
                    ContentionSignature.from_metrics(
                        feats["collision_prob"],
                        feats["normalized_entropy"],
                        feats["max_bin_share"],
                    )
                )

            d_prob = StrategyRelevanceDriftDetector(num_bins=num_bins, seed=sd)
            d_kw = StrategyRelevanceDriftDetector(num_bins=num_bins, seed=sd)
            d_api = StrategyRelevanceDriftDetector(num_bins=num_bins, seed=sd)

            for _ in range(warmup_reps):
                d_prob.reset()
                d_kw.reset()
                d_api.reset()
                for p, s in zip(probs_seq, sigs_seq):
                    d_prob.update(p, is_probs=True)
                    d_kw.update(p, is_probs=True, precomputed_signature=s)
                    d_api.update_from_signature(s)

            for _ in range(measured_reps):
                d_prob.reset()
                d_kw.reset()
                d_api.reset()
                for p, s in zip(probs_seq, sigs_seq):
                    t0 = time.perf_counter_ns()
                    d_prob.update(p, is_probs=True)
                    probs_times.append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    d_kw.update(p, is_probs=True, precomputed_signature=s)
                    sig_kw_times.append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    d_api.update_from_signature(s)
                    sig_api_times.append(float(time.perf_counter_ns() - t0) * 1e-6)

        for name, vals in (
            ("p82_update_is_probs_ms", probs_times),
            ("p85_update_precomputed_kw_ms", sig_kw_times),
            ("p85_update_from_signature_ms", sig_api_times),
        ):
            rows.append(
                {
                    "component": name,
                    "num_bins": int(num_bins),
                    "n_elements": int(chunk_elements),
                    "n_independent_seeds": len(seeds),
                    "total_samples": len(vals),
                    **summarize_ms(vals),
                }
            )

    # 2. Rolling latency MAD alternatives + StrategyRelevanceDriftDetector.observe_latency
    rng = np.random.default_rng(8500)
    lat_series = [float(x) for x in rng.uniform(0.11, 0.14, size=100)]
    np_times: List[float] = []
    py_sorted_times: List[float] = []
    py_stats_times: List[float] = []
    obs_lat_times: List[float] = []

    det_lat = StrategyRelevanceDriftDetector(num_bins=256, seed=1)
    for v in lat_series[:20]:
        det_lat.observe_latency(arm_id=1, observed_latency_ms=v)

    for _ in range(warmup_reps):
        dq_w: Deque[float] = deque(lat_series[:20], maxlen=20)
        for v in lat_series[20:40]:
            _med_mad_numpy(dq_w)
            compute_rolling_median_mad(dq_w)
            _med_mad_statistics(dq_w)
            det_lat.observe_latency(arm_id=1, observed_latency_ms=v)
            dq_w.append(v)

    for _ in range(measured_reps):
        dq: Deque[float] = deque(lat_series[:20], maxlen=20)
        for v in lat_series[20:]:
            t0 = time.perf_counter_ns()
            _med_mad_numpy(dq)
            np_times.append(float(time.perf_counter_ns() - t0) * 1e-6)

            t0 = time.perf_counter_ns()
            compute_rolling_median_mad(dq)
            py_sorted_times.append(float(time.perf_counter_ns() - t0) * 1e-6)

            t0 = time.perf_counter_ns()
            _med_mad_statistics(dq)
            py_stats_times.append(float(time.perf_counter_ns() - t0) * 1e-6)

            t0 = time.perf_counter_ns()
            det_lat.observe_latency(arm_id=1, observed_latency_ms=v)
            obs_lat_times.append(float(time.perf_counter_ns() - t0) * 1e-6)
            dq.append(v)

    for name, vals in (
        ("lat_window20_numpy_median_mad_ms", np_times),
        ("lat_window20_py_sorted_exact_ms", py_sorted_times),
        ("lat_window20_py_statistics_ms", py_stats_times),
        ("p85_detector_observe_latency_ms", obs_lat_times),
    ):
        rows.append(
            {
                "component": name,
                "num_bins": 20,  # window length marker
                "n_elements": 20,
                "n_independent_seeds": 1,
                "total_samples": len(vals),
                **summarize_ms(vals),
            }
        )

    return pd.DataFrame(rows)


def run_phase85_benchmarks(
    out_dir: Path = DEFAULT_OUT_DIR,
    seeds: Sequence[int] = HELD_OUT_SEEDS,
    workloads: Sequence[str] = ALL_WORKLOADS,
    chunk_elements: int = 2**20,
    chunks_per_stream: int = 16,
    gray_chunks_per_seed: int = 12,
    sample_size: int = DEFAULT_SUBSAMPLE_SIZE,
    warmup_reps: int = 1,
    measured_reps: int = 3,
) -> Dict[str, Any]:
    """Run reproducible Phase 8.5 benchmarks matching Phase 8.4 experimental setup."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware_and_gpu()
    cal = Seed1HybridCalibration()

    iso_df = benchmark_isolated_components_phase85(
        seeds=seeds,
        num_bins_list=(256, 12288),
        chunk_elements=chunk_elements,
        sample_size=sample_size,
        warmup_reps=warmup_reps,
        measured_reps=measured_reps,
    )
    iso_df.to_csv(out_dir / "phase8_5_isolated_components.csv", index=False)

    raw_rows: List[Dict[str, Any]] = []
    seed_rows: List[Dict[str, Any]] = []

    def _standard_kernel_sim(cid: int, arm: int) -> float:
        base = (0.12, 0.17, 0.21)[arm]
        return base + 0.0005 * float(cid % 3)

    scenarios: List[Tuple[str, int, Sequence[str]]] = [
        ("tier0_low_bins", 256, workloads),
        ("tier2_confident_high_bins", 12288, workloads),
        ("tier3_gray_zone", 12288, ("gray_zone",)),
    ]

    for tier_bucket, num_bins, wl_group in scenarios:
        for wl in wl_group:
            for sd in seeds:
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

                for mode_name, det_flag in (("detector_disabled", False), ("detector_enabled", True)):
                    ctrl = HybridStrategyAwareController(
                        num_bins=num_bins,
                        calibration=cal,
                        config=HybridControllerConfig(
                            sample_size=sample_size,
                            enable_drift_detector=det_flag,
                            tier0_probe_interval=50,
                        ),
                        seed=sd,
                    )
                    recs, cnts = _run_controller_stream(
                        ctrl=ctrl,
                        chunks=chunks,
                        warmup_reps=warmup_reps,
                        measured_reps=measured_reps,
                        simulated_kernel_ms_fn=_standard_kernel_sim,
                    )
                    for r in recs:
                        raw_rows.append(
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
                    df_r = pd.DataFrame(recs)
                    seed_rows.append(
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

    raw_df = pd.DataFrame(raw_rows)
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(out_dir / "phase8_5_per_seed_details.csv", index=False)

    # Summary by tier_bucket and mode (+ ALL_IN_TIER pooled per tier)
    summary_rows: List[Dict[str, Any]] = []
    for (tier_bucket, num_bins, wl, mode), grp in raw_df.groupby(
        ["tier_bucket", "num_bins", "workload", "mode"], sort=False
    ):
        summary_rows.append(
            {
                "tier_bucket": tier_bucket,
                "num_bins": int(num_bins),
                "n_elements": int(chunk_elements),
                "workload": wl,
                "mode": mode,
                "n_independent_seeds": int(grp["seed"].nunique()),
                "total_chunk_evals": int(len(grp)),
                "feat_extract_ms_median": float(grp["feat_extract_ms"].median()),
                "drift_check_ms_median": float(grp["drift_check_ms"].median()),
                "select_ms_median": float(grp["select_ms"].median()),
                "update_ms_median": float(grp["update_ms"].median()),
                "ext_select_ms_median": float(grp["ext_select_ms"].median()),
                "ext_feedback_ms_median": float(grp["ext_feedback_ms"].median()),
                "ext_total_ms_median": float(summarize_ms(grp["ext_total_ms"].to_numpy())["median_ms"]),
                "ext_total_ms_mean": float(summarize_ms(grp["ext_total_ms"].to_numpy())["mean_ms"]),
                "ext_total_ms_std": float(summarize_ms(grp["ext_total_ms"].to_numpy())["std_ms"]),
                "ext_total_ms_p95": float(summarize_ms(grp["ext_total_ms"].to_numpy())["p95_ms"]),
                "ext_total_ms_min": float(summarize_ms(grp["ext_total_ms"].to_numpy())["min_ms"]),
                "ext_total_ms_max": float(summarize_ms(grp["ext_total_ms"].to_numpy())["max_ms"]),
                "drift_detected_rate_pct": 100.0 * float(grp["drift_detected"].mean()),
                "strategy_relevant_rate_pct": 100.0 * float(grp["strategy_relevant_drift"].mean()),
            }
        )

    for (tier_bucket, num_bins, mode), grp in raw_df.groupby(
        ["tier_bucket", "num_bins", "mode"], sort=False
    ):
        tot_s = summarize_ms(grp["ext_total_ms"].to_numpy())
        summary_rows.append(
            {
                "tier_bucket": tier_bucket,
                "num_bins": int(num_bins),
                "n_elements": int(chunk_elements),
                "workload": "ALL_IN_TIER",
                "mode": mode,
                "n_independent_seeds": int(grp["seed"].nunique()),
                "total_chunk_evals": int(len(grp)),
                "feat_extract_ms_median": float(grp["feat_extract_ms"].median()),
                "drift_check_ms_median": float(grp["drift_check_ms"].median()),
                "select_ms_median": float(grp["select_ms"].median()),
                "update_ms_median": float(grp["update_ms"].median()),
                "ext_select_ms_median": float(grp["ext_select_ms"].median()),
                "ext_feedback_ms_median": float(grp["ext_feedback_ms"].median()),
                "ext_total_ms_median": tot_s["median_ms"],
                "ext_total_ms_mean": tot_s["mean_ms"],
                "ext_total_ms_std": tot_s["std_ms"],
                "ext_total_ms_p95": tot_s["p95_ms"],
                "ext_total_ms_min": tot_s["min_ms"],
                "ext_total_ms_max": tot_s["max_ms"],
                "drift_detected_rate_pct": 100.0 * float(grp["drift_detected"].mean()),
                "strategy_relevant_rate_pct": 100.0 * float(grp["strategy_relevant_drift"].mean()),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "phase8_5_controller_summary.csv", index=False)

    # Seed-clustered paired comparison:
    # (1) enabled - disabled within Phase 8.5
    # (2) Phase 8.5 - Phase 8.4 per_seed_details (loaded read-only if matching file exists)
    paired_rows: List[Dict[str, Any]] = []
    p84_seed_path = PHASE84_OUT_DIR / "phase8_4_per_seed_details.csv"
    p84_seed_df = pd.read_csv(p84_seed_path) if p84_seed_path.exists() else None

    for (tier_bucket, num_bins), grp in seed_df.groupby(["tier_bucket", "num_bins"], sort=False):
        by_seed_mode = grp.groupby(["seed", "mode"])[
            ["ext_total_ms_median", "ext_total_ms_mean", "drift_check_ms_median", "ext_feedback_ms_median"]
        ].mean().unstack("mode")
        common_seeds = sorted(by_seed_mode.index.tolist())
        diffs_med = [
            float(by_seed_mode.loc[s, ("ext_total_ms_median", "detector_enabled")] - by_seed_mode.loc[s, ("ext_total_ms_median", "detector_disabled")])
            for s in common_seeds
        ]
        ci_med = seed_clustered_bootstrap_ci(diffs_med)
        paired_rows.append(
            {
                "comparison": "p85_enabled_minus_p85_disabled",
                "tier_bucket": tier_bucket,
                "num_bins": int(num_bins),
                "n_independent_seeds": len(common_seeds),
                "baseline_median_ms": float(np.median([by_seed_mode.loc[s, ("ext_total_ms_median", "detector_disabled")] for s in common_seeds])),
                "target_median_ms": float(np.median([by_seed_mode.loc[s, ("ext_total_ms_median", "detector_enabled")] for s in common_seeds])),
                **ci_med,
                "per_seed_diffs_ms": json.dumps([round(x, 6) for x in diffs_med]),
            }
        )

        # Before vs After against Phase 8.4 per-seed baselines
        for mode_name in ("detector_enabled", "detector_disabled"):
            if p84_seed_df is not None:
                p84_sub = p84_seed_df[
                    (p84_seed_df["tier_bucket"] == tier_bucket)
                    & (p84_seed_df["num_bins"] == num_bins)
                    & (p84_seed_df["mode"] == mode_name)
                ]
                if not p84_sub.empty:
                    p84_by_seed = p84_sub.groupby("seed")["ext_total_ms_median"].mean()
                    p85_by_seed = grp[grp["mode"] == mode_name].groupby("seed")["ext_total_ms_median"].mean()
                    shared_s = sorted(set(p84_by_seed.index).intersection(p85_by_seed.index))
                    if shared_s:
                        diffs_p84 = [float(p85_by_seed.loc[s] - p84_by_seed.loc[s]) for s in shared_s]
                        ci_p84 = seed_clustered_bootstrap_ci(diffs_p84)
                        paired_rows.append(
                            {
                                "comparison": f"p85_{mode_name}_minus_p84_{mode_name}",
                                "tier_bucket": tier_bucket,
                                "num_bins": int(num_bins),
                                "n_independent_seeds": len(shared_s),
                                "baseline_median_ms": PHASE84_BASELINES_MS.get((tier_bucket, mode_name), float(p84_by_seed.loc[shared_s].median())),
                                "target_median_ms": float(p85_by_seed.loc[shared_s].median()),
                                **ci_p84,
                                "per_seed_diffs_ms": json.dumps([round(x, 6) for x in diffs_p84]),
                            }
                        )

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "phase8_5_paired_comparison.csv", index=False)

    metadata: Dict[str, Any] = {
        "phase": "8.5",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw,
        "configuration": {
            "seeds": list(seeds),
            "calibration_seed_excluded": 1,
            "workloads": list(workloads),
            "chunk_elements": int(chunk_elements),
            "chunks_per_stream": int(chunks_per_stream),
            "gray_chunks_per_seed": int(gray_chunks_per_seed),
            "sample_size": int(sample_size),
            "warmup_reps": int(warmup_reps),
            "measured_reps": int(measured_reps),
            "phase84_baselines_ms": {f"{k[0]}:{k[1]}": v for k, v in PHASE84_BASELINES_MS.items()},
        },
        "output_files": [
            "phase8_5_metadata.json",
            "phase8_5_isolated_components.csv",
            "phase8_5_per_seed_details.csv",
            "phase8_5_controller_summary.csv",
            "phase8_5_paired_comparison.csv",
        ],
    }
    with open(out_dir / "phase8_5_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    return metadata


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Phase 8.5 optimization benchmarks.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--seeds", type=int, nargs="+", default=list(HELD_OUT_SEEDS))
    p.add_argument("--chunk-elements", type=int, default=2**20)
    p.add_argument("--chunks-per-stream", type=int, default=16)
    p.add_argument("--gray-chunks-per-seed", type=int, default=12)
    p.add_argument("--warmup-reps", type=int, default=1)
    p.add_argument("--measured-reps", type=int, default=3)
    return p.parse_args(argv)


def main() -> None:
    args = _parse_args()
    meta = run_phase85_benchmarks(
        out_dir=args.out_dir,
        seeds=args.seeds,
        chunk_elements=args.chunk_elements,
        chunks_per_stream=args.chunks_per_stream,
        gray_chunks_per_seed=args.gray_chunks_per_seed,
        warmup_reps=args.warmup_reps,
        measured_reps=args.measured_reps,
    )
    print("Phase 8.5 benchmark complete:", json.dumps(meta["configuration"], indent=2))


if __name__ == "__main__":
    main()
