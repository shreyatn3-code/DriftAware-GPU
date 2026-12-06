"""Phase 8.7 Sampling & Histogram Construction Benchmark Suite.

Benchmarks Phase 8.6 vs. Phase 8.7 CPU overhead across:
  1. Isolated sampling + histogram primitives and hardware bottleneck floor breakdown.
  2. Integrated controller across Tier 0 (256 bins), Tier 2 (12,288 bins), and
     Tier 3 gray zone (12,288 bins) on held-out seeds 2..6 at N = 2^20.
  3. Seed-clustered paired comparisons with 95% bootstrap confidence intervals
     against recorded Phase 8.6 (and Phase 8.4) baselines.

Strictly writes CSV/JSON outputs to ``experiments/results/phase8_7_optimization/``
without modifying F1-F6 or Phase 6-8.6 artifacts.
"""

from __future__ import annotations

import argparse
import json
import math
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
from src.phase8_6_feature_extractor import (
    DEFAULT_SUBSAMPLE_SIZE,
    extract_collision_and_histogram as p86_coll_hist,
    fast_extract_subsample_features as p86_fast_sub,
)
from src.phase8_7_sampling_histogram import (
    _HLOG2H_LUT,
    sample_collision_and_hist_fast as p87_coll_hist,
    sample_histogram_and_stats_fast as p87_hist_stats,
)

PHASE84_OUT_DIR: Path = Path(__file__).resolve().parent / "results" / "phase8_4_audit"
PHASE86_OUT_DIR: Path = Path(__file__).resolve().parent / "results" / "phase8_6_optimization"
DEFAULT_OUT_DIR: Path = Path(__file__).resolve().parent / "results" / "phase8_7_optimization"


def benchmark_isolated_sampling_histogram(
    seeds: Sequence[int],
    num_bins_list: Sequence[int],
    chunk_elements: int,
    sample_size: int,
    warmup_reps: int,
    measured_reps: int,
) -> pd.DataFrame:
    """Benchmark Phase 8.6 vs Phase 8.7 isolated sampling+histogram & step floor."""
    rows: List[Dict[str, Any]] = []

    for num_bins in num_bins_list:
        p86_ch_t: List[float] = []
        p87_ch_t: List[float] = []
        p86_st_t: List[float] = []
        p87_st_t: List[float] = []
        inv_l2b = 1.0 / math.log2(float(num_bins))
        chunks_per_seed = 8

        # Stage breakdown on 12288 bins
        st_ss: List[float] = []
        st_rng: List[float] = []
        st_int: List[float] = []
        st_gath: List[float] = []
        st_bc: List[float] = []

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
                for cid, ch in enumerate(chunks):
                    s = np.random.SeedSequence([sd, cid])
                    p86_coll_hist(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=s)
                    p87_coll_hist(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=s)
                    p86_fast_sub(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=s, include_freq_variance=False, inv_log2_bins=inv_l2b, return_probs=False)
                    p87_hist_stats(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=s, inv_log2_bins=inv_l2b)

            for _ in range(measured_reps):
                for cid, ch in enumerate(chunks):
                    t0 = time.perf_counter_ns()
                    p86_coll_hist(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=np.random.SeedSequence([sd, cid]))
                    p86_ch_t.append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    p87_coll_hist(ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=np.random.SeedSequence([sd, cid]))
                    p87_ch_t.append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    p86_fast_sub(
                        ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=np.random.SeedSequence([sd, cid]),
                        include_freq_variance=False, inv_log2_bins=inv_l2b, return_probs=False,
                    )
                    p86_st_t.append(float(time.perf_counter_ns() - t0) * 1e-6)

                    t0 = time.perf_counter_ns()
                    p87_hist_stats(
                        ch, num_bins=num_bins, sample_size=sample_size, rng_or_seed=np.random.SeedSequence([sd, cid]),
                        inv_log2_bins=inv_l2b,
                    )
                    p87_st_t.append(float(time.perf_counter_ns() - t0) * 1e-6)

                    if num_bins == 12288:
                        ts0 = time.perf_counter_ns()
                        ss = np.random.SeedSequence([sd, cid])
                        ts1 = time.perf_counter_ns()
                        rng = np.random.default_rng(ss)
                        ts2 = time.perf_counter_ns()
                        idx = rng.integers(0, ch.size, size=sample_size, dtype=np.int64)
                        ts3 = time.perf_counter_ns()
                        sub = ch[idx]
                        ts4 = time.perf_counter_ns()
                        _ = np.bincount(sub, minlength=num_bins)
                        ts5 = time.perf_counter_ns()
                        st_ss.append(float(ts1 - ts0) * 1e-6)
                        st_rng.append(float(ts2 - ts1) * 1e-6)
                        st_int.append(float(ts3 - ts2) * 1e-6)
                        st_gath.append(float(ts4 - ts3) * 1e-6)
                        st_bc.append(float(ts5 - ts4) * 1e-6)

        for name, vals in (
            ("p86_coll_and_hist_ms", p86_ch_t),
            ("p87_sample_coll_and_hist_fast_ms", p87_ch_t),
            ("p86_extract_hist_only_ms", p86_st_t),
            ("p87_sample_hist_and_stats_fast_ms", p87_st_t),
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
        if num_bins == 12288:
            for name, vals in (
                ("stage_floor_seed_sequence_ms", st_ss),
                ("stage_floor_default_rng_ms", st_rng),
                ("stage_floor_rng_integers_ms", st_int),
                ("stage_floor_cold_gather_ms", st_gath),
                ("stage_floor_np_bincount_ms", st_bc),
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


def run_phase87_benchmarks(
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
    """Run reproducible Phase 8.7 benchmarks matching Phase 8.4/8.6 protocol."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware_and_gpu()
    cal = Seed1HybridCalibration()

    iso_df = benchmark_isolated_sampling_histogram(
        seeds=seeds,
        num_bins_list=(256, 12288),
        chunk_elements=chunk_elements,
        sample_size=sample_size,
        warmup_reps=warmup_reps,
        measured_reps=measured_reps,
    )
    iso_df.to_csv(out_dir / "phase8_7_isolated_components.csv", index=False)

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
    seed_df.to_csv(out_dir / "phase8_7_per_seed_details.csv", index=False)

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

    pd.DataFrame(summary_rows).to_csv(out_dir / "phase8_7_controller_summary.csv", index=False)

    paired_rows: List[Dict[str, Any]] = []
    p86_seed_df = pd.read_csv(PHASE86_OUT_DIR / "phase8_6_per_seed_details.csv") if (PHASE86_OUT_DIR / "phase8_6_per_seed_details.csv").exists() else None
    p84_seed_df = pd.read_csv(PHASE84_OUT_DIR / "phase8_4_per_seed_details.csv") if (PHASE84_OUT_DIR / "phase8_4_per_seed_details.csv").exists() else None

    for (tier_bucket, num_bins), grp in seed_df.groupby(["tier_bucket", "num_bins"], sort=False):
        for ref_tag, ref_df in (("p86", p86_seed_df), ("p84", p84_seed_df)):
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
                p87_by_seed = grp[grp["mode"] == mode_name].groupby("seed")["ext_total_ms_median"].mean()
                shared_s = sorted(set(ref_by_seed.index).intersection(p87_by_seed.index))
                if not shared_s:
                    continue
                diffs = [float(p87_by_seed.loc[s] - ref_by_seed.loc[s]) for s in shared_s]
                ci = seed_clustered_bootstrap_ci(diffs)
                paired_rows.append(
                    {
                        "comparison": f"p87_{mode_name}_minus_{ref_tag}_{mode_name}",
                        "tier_bucket": tier_bucket,
                        "num_bins": int(num_bins),
                        "n_independent_seeds": len(shared_s),
                        "baseline_median_ms": float(ref_by_seed.loc[shared_s].median()),
                        "target_median_ms": float(p87_by_seed.loc[shared_s].median()),
                        **ci,
                        "per_seed_diffs_ms": json.dumps([round(x, 6) for x in diffs]),
                    }
                )

    pd.DataFrame(paired_rows).to_csv(out_dir / "phase8_7_paired_comparison.csv", index=False)

    metadata: Dict[str, Any] = {
        "phase": "8.7",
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
            "phase8_7_metadata.json",
            "phase8_7_isolated_components.csv",
            "phase8_7_per_seed_details.csv",
            "phase8_7_controller_summary.csv",
            "phase8_7_paired_comparison.csv",
        ],
    }
    with open(out_dir / "phase8_7_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    return metadata


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Phase 8.7 sampling & histogram benchmarks.")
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
    meta = run_phase87_benchmarks(
        out_dir=args.out_dir,
        seeds=args.seeds,
        chunk_elements=args.chunk_elements,
        chunks_per_stream=args.chunks_per_stream,
        gray_chunks_per_seed=args.gray_chunks_per_seed,
        warmup_reps=args.warmup_reps,
        measured_reps=args.measured_reps,
    )
    print("Phase 8.7 benchmark complete:", json.dumps(meta["configuration"], indent=2))


if __name__ == "__main__":
    main()
