"""Phase 8.6 Feature Extraction Optimization Benchmark Suite.

Compares Phase 6/8.5 vs. Phase 8.6 CPU overhead for:
  1. Isolated feature extraction & JSD microbenchmarks (Phase 6 vs Phase 8.6).
  2. Integrated controller across Tier 0 (256 bins), Tier 2 (12,288 bins), and
     Tier 3 gray zone (12,288 bins) on held-out seeds 2..6 at N = 2^20.
  3. Seed-clustered paired comparisons against recorded Phase 8.5 and Phase 8.4
     per-seed baselines (read-only).

Strictly writes CSV/JSON outputs to ``experiments/results/phase8_6_optimization/``
without modifying F1-F6 or Phase 6-8.5 baselines.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    extract_collision_prob_only as p6_coll_only,
    fast_extract_subsample_features as p6_fast_sub,
    fast_jensen_shannon_divergence as p6_jsd,
)
from src.phase8_6_feature_extractor import (
    extract_collision_and_histogram as p86_coll_hist,
    extract_collision_prob_only as p86_coll_only,
    fast_extract_subsample_features as p86_fast_sub,
    fast_jensen_shannon_divergence as p86_jsd,
)

PHASE84_OUT_DIR: Path = Path(__file__).resolve().parent / "results" / "phase8_4_audit"
PHASE85_OUT_DIR: Path = Path(__file__).resolve().parent / "results" / "phase8_5_optimization"
DEFAULT_OUT_DIR: Path = Path(__file__).resolve().parent / "results" / "phase8_6_optimization"


def benchmark_isolated_feature_components(
    seeds: Sequence[int],
    num_bins_list: Sequence[int],
    chunk_elements: int,
    sample_size: int,
    warmup_reps: int,
    measured_reps: int,
) -> pd.DataFrame:
    """Benchmark Phase 6 vs Phase 8.6 isolated extraction and JSD primitives."""
    rows: List[Dict[str, Any]] = []

    for num_bins in num_bins_list:
        p6_coll_t: List[float] = []
        p86_coll_t: List[float] = []
        p6_sub_t: List[float] = []
        p86_sub_probs_t: List[float] = []
        p86_sub_hist_t: List[float] = []
        p6_jsd_t: List[float] = []
        p86_jsd_t: List[float] = []

        buf = np.zeros(num_bins, dtype=np.float64)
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

            for _ in range(warmup_reps):
                prev_p = None
                prev_h = None
                prev_e = 0.0
                for cid, ch in enumerate(chunks):
                    s = np.random.SeedSequence([sd, cid])
                    p6_coll_only(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=s)
                    p86_coll_only(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=s)
                    _, p_cur = p6_fast_sub(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=s, prev_probs=prev_p, include_freq_variance=False, probs_out=buf)
                    p86_fast_sub(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=s, prev_probs=None, include_freq_variance=False, probs_out=buf, return_probs=True)
                    f86, h_cur = p86_fast_sub(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=s, include_freq_variance=False, return_probs=False)
                    if prev_p is not None and prev_h is not None:
                        p6_jsd(prev_p, p_cur, already_normalized=True)
                        p86_jsd(prev_h, h_cur, is_counts=True, h_p_bits=prev_e, h_q_bits=float(f86["normalized_entropy"]) * float(np.log2(num_bins)), total_p=sample_size, total_q=sample_size)
                    prev_p = p_cur.copy()
                    prev_h = h_cur
                    prev_e = float(f86["normalized_entropy"]) * float(np.log2(num_bins))

            for _ in range(measured_reps):
                prev_p = None
                prev_h = None
                prev_e = 0.0
                for cid, ch in enumerate(chunks):
                    t0 = time.perf_counter_ns()
                    p6_coll_only(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=np.random.SeedSequence([sd, cid]))
                    p6_coll_t.append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    p86_coll_only(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=np.random.SeedSequence([sd, cid]))
                    p86_coll_t.append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    _, p_cur = p6_fast_sub(
                        ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=np.random.SeedSequence([sd, cid]),
                        prev_probs=None, include_freq_variance=False, probs_out=buf,
                    )
                    p6_sub_t.append(float(time.perf_counter_ns() - t0) * 1e-6)
                    p_copy = p_cur.copy()

                    t0 = time.perf_counter_ns()
                    p86_fast_sub(
                        ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=np.random.SeedSequence([sd, cid]),
                        prev_probs=None, include_freq_variance=False, probs_out=buf, return_probs=True,
                    )
                    p86_sub_probs_t.append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    f86, h_cur = p86_fast_sub(
                        ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=np.random.SeedSequence([sd, cid]),
                        include_freq_variance=False, return_probs=False,
                    )
                    p86_sub_hist_t.append(float(time.perf_counter_ns() - t0) * 1e-6)
                    c_e = float(f86["normalized_entropy"]) * float(np.log2(num_bins))

                    if prev_p is not None and prev_h is not None:
                        t0 = time.perf_counter_ns()
                        p6_jsd(prev_p, p_copy, already_normalized=True)
                        p6_jsd_t.append(float(time.perf_counter_ns() - t0) * 1e-6)

                        t0 = time.perf_counter_ns()
                        p86_jsd(
                            prev_h,
                            h_cur,
                            is_counts=True,
                            h_p_bits=prev_e,
                            h_q_bits=c_e,
                            total_p=sample_size,
                            total_q=sample_size,
                        )
                        p86_jsd_t.append(float(time.perf_counter_ns() - t0) * 1e-6)

                    prev_p = p_copy
                    prev_h = h_cur
                    prev_e = c_e

        for name, vals in (
            ("p6_extract_collision_prob_only_ms", p6_coll_t),
            ("p86_extract_collision_prob_only_ms", p86_coll_t),
            ("p6_fast_extract_subsample_probs_ms", p6_sub_t),
            ("p86_fast_extract_subsample_probs_ms", p86_sub_probs_t),
            ("p86_fast_extract_subsample_hist_only_ms", p86_sub_hist_t),
            ("p6_fast_jensen_shannon_divergence_ms", p6_jsd_t),
            ("p86_fast_jsd_hist_lut_ms", p86_jsd_t),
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

    return pd.DataFrame(rows)


def run_phase86_benchmarks(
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
    """Run reproducible Phase 8.6 benchmarks matching Phase 8.4/8.5 protocol."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware_and_gpu()
    cal = Seed1HybridCalibration()

    iso_df = benchmark_isolated_feature_components(
        seeds=seeds,
        num_bins_list=(256, 12288),
        chunk_elements=chunk_elements,
        sample_size=sample_size,
        warmup_reps=warmup_reps,
        measured_reps=measured_reps,
    )
    iso_df.to_csv(out_dir / "phase8_6_isolated_components.csv", index=False)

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
                            "ext_total_ms_p95": float(np.percentile(df_r["ext_total_ms"].to_numpy(), 95.0)),
                            **cnts,
                        }
                    )

    raw_df = pd.DataFrame(raw_rows)
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(out_dir / "phase8_6_per_seed_details.csv", index=False)

    summary_rows: List[Dict[str, Any]] = []
    for (tier_bucket, num_bins, wl, mode), grp in raw_df.groupby(
        ["tier_bucket", "num_bins", "workload", "mode"], sort=False
    ):
        tot_s = summarize_ms(grp["ext_total_ms"].to_numpy())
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

    pd.DataFrame(summary_rows).to_csv(out_dir / "phase8_6_controller_summary.csv", index=False)

    # Seed-clustered paired comparisons vs Phase 8.5 and Phase 8.4 (read-only)
    paired_rows: List[Dict[str, Any]] = []
    p84_seed_df = pd.read_csv(PHASE84_OUT_DIR / "phase8_4_per_seed_details.csv") if (PHASE84_OUT_DIR / "phase8_4_per_seed_details.csv").exists() else None
    p85_seed_df = pd.read_csv(PHASE85_OUT_DIR / "phase8_5_per_seed_details.csv") if (PHASE85_OUT_DIR / "phase8_5_per_seed_details.csv").exists() else None

    for (tier_bucket, num_bins), grp in seed_df.groupby(["tier_bucket", "num_bins"], sort=False):
        for ref_tag, ref_df in (("p85", p85_seed_df), ("p84", p84_seed_df)):
            if ref_df is None:
                continue
            for mode_name in ("detector_enabled", "detector_disabled"):
                ref_sub = ref_df[
                    (ref_df["tier_bucket"] == tier_bucket)
                    & (ref_df["num_bins"] == num_bins)
                    & (ref_df["mode"] == mode_name)
                ]
                if ref_sub.empty:
                    continue
                ref_by_seed = ref_sub.groupby("seed")["ext_total_ms_median"].mean()
                p86_by_seed = grp[grp["mode"] == mode_name].groupby("seed")["ext_total_ms_median"].mean()
                shared_s = sorted(set(ref_by_seed.index).intersection(p86_by_seed.index))
                if not shared_s:
                    continue
                diffs = [float(p86_by_seed.loc[s] - ref_by_seed.loc[s]) for s in shared_s]
                ci = seed_clustered_bootstrap_ci(diffs)
                paired_rows.append(
                    {
                        "comparison": f"p86_{mode_name}_minus_{ref_tag}_{mode_name}",
                        "tier_bucket": tier_bucket,
                        "num_bins": int(num_bins),
                        "n_independent_seeds": len(shared_s),
                        "baseline_median_ms": float(ref_by_seed.loc[shared_s].median()),
                        "target_median_ms": float(p86_by_seed.loc[shared_s].median()),
                        **ci,
                        "per_seed_diffs_ms": json.dumps([round(x, 6) for x in diffs]),
                    }
                )

    pd.DataFrame(paired_rows).to_csv(out_dir / "phase8_6_paired_comparison.csv", index=False)

    metadata: Dict[str, Any] = {
        "phase": "8.6",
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
        },
        "output_files": [
            "phase8_6_metadata.json",
            "phase8_6_isolated_components.csv",
            "phase8_6_per_seed_details.csv",
            "phase8_6_controller_summary.csv",
            "phase8_6_paired_comparison.csv",
        ],
    }
    with open(out_dir / "phase8_6_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    return metadata


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Phase 8.6 feature-extraction benchmarks.")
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
    meta = run_phase86_benchmarks(
        out_dir=args.out_dir,
        seeds=args.seeds,
        chunk_elements=args.chunk_elements,
        chunks_per_stream=args.chunks_per_stream,
        gray_chunks_per_seed=args.gray_chunks_per_seed,
        warmup_reps=args.warmup_reps,
        measured_reps=args.measured_reps,
    )
    print("Phase 8.6 benchmark complete:", json.dumps(meta["configuration"], indent=2))


if __name__ == "__main__":
    main()
