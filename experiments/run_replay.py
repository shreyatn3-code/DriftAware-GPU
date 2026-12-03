"""Stage F trace-driven replay and ablation runner on real Colab T4 CSVs.

Train/Test Split:
    All hyperparameters (alpha, JSD threshold, rule-based cutoffs, sample-once k,
    and drift-hook parameters) are tuned on **seed 1 ONLY**.
    All reported numbers are evaluated on **seed 2 ONLY**.

Replay Limitation:
    Trace-driven replay excludes real runtime strategy-switching costs.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adaptive_controller import (
    ALL_TIE_BREAK_ORDERS,
    TunedSeed1Params,
    bootstrap_mean_ci,
    build_chunk_records,
    evaluate_policy_stream,
    load_colab_host_overhead,
    load_validated_setting_data,
    tune_on_seed1,
)
from src.config import (
    EXPERIMENT_WORKLOADS,
    PROCESSED_RESULTS_DIR,
    RAW_RESULTS_DIR,
    ensure_project_directories,
)

SETTINGS: Dict[str, Tuple[int, ...]] = {
    "bins_256_at_2p20": (256,),
    "bins_12288_at_2p20": (12288,),
    "pooled_all_bins_at_2p20": (256, 4096, 8192, 12288),
}

REPLAY_SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)


def _compute_sched_delay(flags: Sequence[Tuple[int, bool]]) -> Dict[str, Any]:
    """Compute detection delay at scheduled_dynamic boundaries (10, 20, 30); delay=0 is by construction."""
    if not flags:
        return {"delays": [], "false_positives": 0}
    flag_map = {cid: fl for cid, fl in flags}
    boundaries = (10, 20, 30)
    delays = []
    for b in boundaries:
        found = None
        for offset in range(0, 10):
            if flag_map.get(b + offset, False):
                found = offset
                break
        delays.append(found if found is not None else -1)
    fp = sum(1 for cid, fl in flags if fl and cid not in boundaries and cid > 0)
    return {"delays": delays, "false_positives": fp}


def _aggregate_runs(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate metrics across replay seeds x tie-break orders with 95% bootstrap CIs."""
    cum_m, cum_lo, cum_hi = bootstrap_mean_ci([r["cum_time_ms"] for r in runs])
    ro_m, ro_lo, ro_hi = bootstrap_mean_ci([r["regret_vs_oracle_ms"] for r in runs])
    rb_m, rb_lo, rb_hi = bootstrap_mean_ci([r["regret_vs_best_fixed_ms"] for r in runs])
    ac_m, ac_lo, ac_hi = bootstrap_mean_ci([r["selection_accuracy_pct"] for r in runs])
    return {
        "cum_time_ms_mean": cum_m,
        "cum_time_ms_ci95_low": cum_lo,
        "cum_time_ms_ci95_high": cum_hi,
        "regret_vs_oracle_ms_mean": ro_m,
        "regret_vs_oracle_ci95_low": ro_lo,
        "regret_vs_oracle_ci95_high": ro_hi,
        "regret_vs_best_fixed_ms_mean": rb_m,
        "regret_vs_best_fixed_ci95_low": rb_lo,
        "regret_vs_best_fixed_ci95_high": rb_hi,
        "accuracy_pct_mean": ac_m,
        "accuracy_pct_ci95_low": ac_lo,
        "accuracy_pct_ci95_high": ac_hi,
        "oracle_total_ms": float(np.mean([r["oracle_total_ms"] for r in runs])),
        "best_fixed_total_ms": float(np.mean([r["best_fixed_total_ms"] for r in runs])),
        "best_fixed_arm": int(runs[0]["best_fixed_arm"]),
    }


def run_all_replay_experiments(
    raw_dir: Path = RAW_RESULTS_DIR,
    processed_dir: Path = PROCESSED_RESULTS_DIR,
) -> Dict[str, pd.DataFrame]:
    """Execute Step F2 and Step F3 evaluations (tuned on seed 1 ONLY, evaluated on seed 2 ONLY)."""
    ensure_project_directories()
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    overhead = load_colab_host_overhead(raw_dir)

    main_rows: List[Dict[str, Any]] = []
    ablation_rows: List[Dict[str, Any]] = []
    tuning_rows: List[Dict[str, Any]] = []

    for setting_name, bins_tuple in SETTINGS.items():
        df_s1, _ = load_validated_setting_data(
            bins_tuple, chunk_size=2**20, workloads=EXPERIMENT_WORKLOADS, seed=1, raw_dir=raw_dir
        )
        df_s2, rep_s2 = load_validated_setting_data(
            bins_tuple, chunk_size=2**20, workloads=EXPERIMENT_WORKLOADS, seed=2, raw_dir=raw_dir
        )
        rec_s1 = build_chunk_records(df_s1, EXPERIMENT_WORKLOADS, bins_tuple, seed=1)
        rec_s2 = build_chunk_records(df_s2, EXPERIMENT_WORKLOADS, bins_tuple, seed=2)

        tuned = tune_on_seed1(rec_s1, overhead)
        sched_info = _compute_sched_delay(
            evaluate_policy_stream(
                "driftaware_full",
                rec_s2,
                repeat_lookup=None,
                timing_mode="median_only",
                overhead_dict=overhead,
                tuned=tuned,
            )["drift_flags_sched"]
        )
        tuning_rows.append(
            {
                "setting": setting_name,
                "tuned_on_seed": 1,
                "evaluated_on_seed": 2,
                **tuned.__dict__,
                "sched_delays_by_construction": str(sched_info["delays"]),
                "sched_false_positives": sched_info["false_positives"],
            }
        )

        # Evaluate controllers across timing_mode x (kernel_only vs e2e_with_colab_overhead)
        configs = [
            ("static_0", "static_0", False, 1, False, False),
            ("static_1", "static_1", False, 1, False, False),
            ("static_2", "static_2", False, 1, False, False),
            ("sample_once", "sample_once", False, 1, False, False),
            ("rule_based", "rule_based", False, 1, False, False),
            ("driftaware_full_curr", "driftaware_full", False, 1, True, True),
            ("driftaware_full_lagged", "driftaware_full", True, 1, True, True),
            ("driftaware_no_hook_curr", "driftaware_no_hook", False, 1, False, False),
            ("driftaware_amort_N5", "driftaware_full", False, 5, True, True),
            ("driftaware_amort_N10", "driftaware_full", False, 10, True, True),
            ("oracle_hindsight", "oracle", False, 1, False, False),
        ]

        for timing_mode in ("repeat_sampled", "median_only"):
            for eval_scope, charge_oh in (("kernel_only", False), ("e2e_with_colab_cpu", True)):
                for label, pol, lagged, interval, e_boost, e_decay in configs:
                    runs = []
                    is_stoch = pol.startswith("driftaware") or timing_mode == "repeat_sampled"
                    orders = ALL_TIE_BREAK_ORDERS if pol.startswith("driftaware") else ((0, 1, 2),)
                    seeds = REPLAY_SEEDS if is_stoch else (0,)
                    for r_seed in seeds:
                        for tb in orders:
                            runs.append(
                                evaluate_policy_stream(
                                    policy=pol,
                                    records=rec_s2,
                                    repeat_lookup=rep_s2 if timing_mode == "repeat_sampled" else None,
                                    timing_mode=timing_mode,
                                    overhead_dict=overhead,
                                    tuned=tuned,
                                    replay_seed=r_seed,
                                    tie_break_order=tb,
                                    lagged=lagged,
                                    decision_interval=interval,
                                    enable_alpha_boost=e_boost,
                                    enable_decay=e_decay,
                                    charge_overhead=charge_oh,
                                )
                            )
                    agg = _aggregate_runs(runs)
                    main_rows.append(
                        {
                            "setting": setting_name,
                            "split": "tuned_seed1_eval_seed2",
                            "timing_mode": timing_mode,
                            "eval_scope": eval_scope,
                            "controller": label,
                            "n_runs": len(runs),
                            "beats_best_fixed": agg["regret_vs_best_fixed_ms_mean"] < 0.0,
                            **agg,
                        }
                    )

        # Step F3 Ablations on seed 2 (repeat_sampled, kernel_only and e2e)
        ablation_specs = [
            ("full", "driftaware_full", True, True),
            ("no_alpha_boost", "driftaware_no_boost", False, True),
            ("no_decay", "driftaware_no_decay", True, False),
            ("no_drift_hook", "driftaware_no_hook", False, False),
            ("rule_based", "rule_based", False, False),
            ("sample_once", "sample_once", False, False),
        ]
        for eval_scope, charge_oh in (("kernel_only", False), ("e2e_with_colab_cpu", True)):
            for ab_name, pol, e_boost, e_decay in ablation_specs:
                runs = []
                orders = ALL_TIE_BREAK_ORDERS if pol.startswith("driftaware") else ((0, 1, 2),)
                for r_seed in REPLAY_SEEDS:
                    for tb in orders:
                        runs.append(
                            evaluate_policy_stream(
                                policy=pol,
                                records=rec_s2,
                                repeat_lookup=rep_s2,
                                timing_mode="repeat_sampled",
                                overhead_dict=overhead,
                                tuned=tuned,
                                replay_seed=r_seed,
                                tie_break_order=tb,
                                lagged=False,
                                decision_interval=1,
                                enable_alpha_boost=e_boost,
                                enable_decay=e_decay,
                                charge_overhead=charge_oh,
                            )
                        )
                agg = _aggregate_runs(runs)
                ablation_rows.append(
                    {
                        "setting": setting_name,
                        "split": "tuned_seed1_eval_seed2",
                        "timing_mode": "repeat_sampled",
                        "eval_scope": eval_scope,
                        "ablation": ab_name,
                        "n_runs": len(runs),
                        **agg,
                    }
                )

    main_df = pd.DataFrame(main_rows)
    ablation_df = pd.DataFrame(ablation_rows)
    tuning_df = pd.DataFrame(tuning_rows)

    main_df.to_csv(processed_dir / "replay_main_results.csv", index=False)
    ablation_df.to_csv(processed_dir / "replay_ablations.csv", index=False)
    tuning_df.to_csv(processed_dir / "replay_seed1_tuning_params.csv", index=False)

    return {
        "main": main_df,
        "ablations": ablation_df,
        "tuning": tuning_df,
    }


def main() -> None:
    out = run_all_replay_experiments()
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)

    print("=== SEED 1 TUNING PARAMETERS & SEED 2 DRIFT DELAY (delay=0 is by construction) ===")
    print(out["tuning"].to_string(index=False))

    print("\n=== STEP F2: REPLAY RESULTS (Tuned on seed=1 ONLY; Evaluated on seed=2 ONLY) ===")
    cols = [
        "setting",
        "timing_mode",
        "eval_scope",
        "controller",
        "cum_time_ms_mean",
        "regret_vs_oracle_ms_mean",
        "regret_vs_best_fixed_ms_mean",
        "accuracy_pct_mean",
        "beats_best_fixed",
    ]
    print(out["main"][out["main"]["timing_mode"] == "repeat_sampled"][cols].to_string(index=False))

    print("\n=== STEP F3: ABLATIONS ON SEED 2 (repeat_sampled) ===")
    ab_cols = [
        "setting",
        "eval_scope",
        "ablation",
        "cum_time_ms_mean",
        "regret_vs_oracle_ms_mean",
        "regret_vs_best_fixed_ms_mean",
        "accuracy_pct_mean",
    ]
    print(out["ablations"][ab_cols].to_string(index=False))


if __name__ == "__main__":
    main()
