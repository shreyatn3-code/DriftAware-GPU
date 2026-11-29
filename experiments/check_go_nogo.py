"""Stage E -> F GO/NO-GO gate validator for Colab raw GPU timing CSVs.

Validates every ``gpu_timings_*.csv`` file (refusing on missing columns, NaNs,
or ``correct == False``), then reports per-(workload, size, num_bins, seed):
  - Best arm per chunk (lowest ``kernel_ms_median``)
  - Margin over second-best arm and whether IQRs overlap
  - Whether the winning arm varies across workloads or phases

If a single arm wins everywhere, prints a plain NO-GO verdict and proposes
sweeping ``num_bins`` (e.g. 256 vs 4096) as a between-experiment factor.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RAW_RESULTS_DIR
from src.cuda_harness import validate_raw_timing_df


def _iqr_intervals_overlap(med_a: float, iqr_a: float, med_b: float, iqr_b: float) -> bool:
    """Approximate symmetric IQR interval overlap check: [med - iqr/2, med + iqr/2]."""
    lo_a, hi_a = med_a - 0.5 * iqr_a, med_a + 0.5 * iqr_a
    lo_b, hi_b = med_b - 0.5 * iqr_b, med_b + 0.5 * iqr_b
    return max(lo_a, lo_b) <= min(hi_a, hi_b)


def analyze_go_nogo(raw_dir: Path = RAW_RESULTS_DIR) -> Dict[str, Any]:
    """Validate raw timing CSVs and evaluate whether best arm varies across conditions."""
    raw_dir = Path(raw_dir)
    timing_files = sorted(raw_dir.glob("gpu_timings_*.csv"))
    if not timing_files:
        raise FileNotFoundError(f"No gpu_timings_*.csv files found in {raw_dir}.")

    frames: List[pd.DataFrame] = []
    for path in timing_files:
        df = pd.read_csv(path)
        ok, errs = validate_raw_timing_df(df)
        if not ok:
            raise ValueError(f"Schema/correctness validation failed for {path.name}: {errs}")
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)

    group_cols = ["workload", "n_elements", "num_bins", "seed"]
    summaries: List[Dict[str, Any]] = []
    all_chunk_best_arms: set[int] = set()

    for (workload, n_elem, num_bins, seed), gdf in all_df.groupby(group_cols, sort=True):
        chunk_winners: List[int] = []
        margins_ms: List[float] = []
        overlaps: List[bool] = []

        for _, cdf in gdf.groupby("chunk_id", sort=True):
            ordered = cdf.sort_values("kernel_ms_median", ascending=True).reset_index(drop=True)
            if len(ordered) < 2:
                raise ValueError(
                    f"Expected >= 2 arms per chunk in {workload} chunk {cdf['chunk_id'].iloc[0]}."
                )
            best = ordered.iloc[0]
            second = ordered.iloc[1]
            best_arm = int(best["arm"])
            chunk_winners.append(best_arm)
            all_chunk_best_arms.add(best_arm)
            margins_ms.append(float(second["kernel_ms_median"] - best["kernel_ms_median"]))
            overlaps.append(
                _iqr_intervals_overlap(
                    float(best["kernel_ms_median"]),
                    float(best["kernel_ms_iqr"]),
                    float(second["kernel_ms_median"]),
                    float(second["kernel_ms_iqr"]),
                )
            )

        counts = {arm: int(chunk_winners.count(arm)) for arm in sorted(set(chunk_winners))}
        majority_arm = max(counts, key=lambda a: counts[a])
        summaries.append(
            {
                "workload": str(workload),
                "n_elements": int(n_elem),
                "num_bins": int(num_bins),
                "seed": int(seed),
                "num_chunks": len(chunk_winners),
                "unique_best_arms": sorted(counts.keys()),
                "arm_win_counts": counts,
                "majority_arm": int(majority_arm),
                "mean_margin_ms": float(np.mean(margins_ms)),
                "median_margin_ms": float(np.median(margins_ms)),
                "frac_iqr_overlap": float(np.mean(overlaps)),
            }
        )

    best_arm_varies = len(all_chunk_best_arms) > 1
    verdict = "GO" if best_arm_varies else "NO-GO"
    proposal = (
        None
        if best_arm_varies
        else (
            f"Single arm (Arm {next(iter(all_chunk_best_arms))}) achieved the lowest median "
            "kernel time across every chunk, workload, and phase. Adaptive per-chunk switching "
            "cannot beat that static arm on these configurations. Propose sweeping num_bins "
            "(e.g., 256 vs 4096) as a between-experiment factor to expose shared-memory/atomic "
            "regime crossovers before proceeding to Stage F."
        )
    )

    return {
        "verdict": verdict,
        "best_arm_varies": best_arm_varies,
        "observed_winning_arms": sorted(all_chunk_best_arms),
        "files_validated": len(timing_files),
        "groups": summaries,
        "proposal": proposal,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate raw GPU CSVs and run Stage E GO/NO-GO gate.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_RESULTS_DIR)
    args = parser.parse_args(argv)

    result = analyze_go_nogo(raw_dir=args.raw_dir)
    print(f"Validated {result['files_validated']} timing CSV(s). Verdict: {result['verdict']}")
    print(f"Observed chunk-level winning arms: {result['observed_winning_arms']}")
    for g in result["groups"]:
        print(
            f"  [{g['workload']} | n={g['n_elements']} | bins={g['num_bins']} | seed={g['seed']}] "
            f"majority=Arm {g['majority_arm']} | wins={g['arm_win_counts']} | "
            f"median_margin={g['median_margin_ms']:.4f} ms | iqr_overlap={g['frac_iqr_overlap']:.1%}"
        )
    if result["proposal"] is not None:
        print(f"\nPROPOSAL (no silent changes made): {result['proposal']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
