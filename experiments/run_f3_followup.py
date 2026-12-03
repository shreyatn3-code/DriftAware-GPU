"""F3 Follow-up: Separate Drift-Hook Ablations, Exploratory Frozen-Seed1 LinUCB, and CI Comparisons.

Strict preservation:
  - Does NOT modify controller implementations or seed-1 tuned parameters.
  - Does NOT overwrite any existing F2 or F3 files.
  - Saves new outputs separately in ``experiments/results/f3_ablation_seed2/``:
      * ablation_hooks_split.csv
      * exploratory_frozen_seed1_linucb.csv
      * f3_ci_comparisons.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_f3_ablation import (
    F3_OUT_DIR,
    REPLAY_SEEDS,
    SETTINGS,
    load_frozen_seed1_params,
)
from src.adaptive_controller import (
    ALL_TIE_BREAK_ORDERS,
    CONTEXT_DIM_6D,
    TunedSeed1Params,
    bootstrap_mean_ci,
    build_chunk_records,
    build_replay_context_6d,
    load_colab_host_overhead,
    load_validated_setting_data,
)
from src.config import EXPERIMENT_WORKLOADS, RAW_RESULTS_DIR
from src.linucb import DisjointLinUCB, RewardNormalizer


def _ci_overlap(lo1: float, hi1: float, lo2: float, hi2: float) -> bool:
    """Return True iff two intervals [lo1, hi1] and [lo2, hi2] overlap."""
    return max(lo1, lo2) <= min(hi1, hi2)


def _run_linucb_variant_on_records(
    records: Sequence[Mapping[str, Any]],
    repeat_lookup: Mapping[Tuple[str, int, int, int, int], np.ndarray],
    overhead: Mapping[str, float],
    tuned: TunedSeed1Params,
    replay_seed: int,
    tie_break_order: Tuple[int, int, int],
    enable_alpha_boost: bool,
    enable_decay: bool,
    charge_overhead: bool,
    pretrained_bandit: DisjointLinUCB | None = None,
    freeze_updates: bool = False,
) -> Dict[str, Any]:
    """Run a LinUCB variant on seed-2 records (either online or frozen pretrained)."""
    rng = np.random.default_rng(replay_seed)

    if pretrained_bandit is not None:
        bandit = pretrained_bandit
        reward_norm = None
    else:
        bandit = DisjointLinUCB(
            num_arms=3,
            context_dim=CONTEXT_DIM_6D,
            alpha=tuned.linucb_alpha,
            reg_lambda=1.0,
            standardize=True,
            enable_alpha_boost=enable_alpha_boost,
            alpha_boost_factor=tuned.alpha_boost_factor,
            alpha_boost_chunks=tuned.alpha_boost_chunks,
            enable_decay=enable_decay,
            decay_gamma=tuned.decay_gamma,
            decay_cooldown_chunks=tuned.decay_cooldown_chunks,
            tie_break_order=tie_break_order,
        )
        reward_norm = RewardNormalizer(use_running_bounds=True)

    chosen_arms: List[int] = []
    oracle_arms: List[int] = []
    step_times_ms: List[float] = []
    arm_totals_ms = np.zeros(3, dtype=np.float64)
    total_cpu_oh = 0.0
    drift_events = 0

    for rec in records:
        wl = str(rec["workload"])
        nb = int(rec["num_bins"])
        sd = int(rec["seed"])
        cid = int(rec["chunk_id"])

        k_arms = np.array(
            [float(rng.choice(repeat_lookup[(wl, nb, sd, cid, a)])) for a in (0, 1, 2)],
            dtype=np.float64,
        )
        e_arms = rec["e2e_medians"] + (k_arms - rec["kernel_medians"])

        thresh = tuned.jsd_thresholds_by_bins.get(nb, tuned.jsd_threshold)
        use_jsd = (enable_alpha_boost or enable_decay) and not freeze_updates
        drift_flag = (float(rec["jsd_prev"]) > thresh) if use_jsd else False
        if drift_flag:
            drift_events += 1

        ctx_vec = build_replay_context_6d(rec)
        arm, _ = bandit.select_arm(ctx_vec, drift_flag=drift_flag)

        cpu_oh_ms = 0.0
        if charge_overhead:
            if freeze_updates:
                cpu_oh_ms = float(overhead["feat_extract_ms_colab"] + overhead["select_ms_colab"])
            else:
                cpu_oh_ms = float(overhead["total_decision_ms_colab"])

        obs_k_ms = float(k_arms[arm])
        obs_e_ms = float(e_arms[arm]) + cpu_oh_ms
        obs_ms = obs_e_ms if charge_overhead else obs_k_ms

        if not freeze_updates:
            assert reward_norm is not None
            reward = reward_norm.compute_reward(
                kernel_ms=obs_k_ms,
                decision_overhead_ms=cpu_oh_ms,
            )
            bandit.update(arm, reward, context=ctx_vec)

        total_cpu_oh += cpu_oh_ms
        step_times_ms.append(obs_ms)
        arm_totals_ms += e_arms if charge_overhead else k_arms
        chosen_arms.append(arm)
        oracle_arms.append(int(np.argmin(k_arms)))

    switches = sum(1 for i in range(1, len(chosen_arms)) if chosen_arms[i] != chosen_arms[i - 1])
    cum_time = float(np.sum(step_times_ms))
    best_fixed_total = float(np.min(arm_totals_ms))
    return {
        "cum_time_ms": cum_time,
        "best_fixed_ms": best_fixed_total,
        "regret_vs_best_fixed_ms": cum_time - best_fixed_total,
        "accuracy_pct": 100.0 * float(np.mean([c == o for c, o in zip(chosen_arms, oracle_arms)])),
        "strategy_switches": int(switches),
        "drift_events": int(drift_events),
        "controller_overhead_ms": float(total_cpu_oh),
    }


def _pretrain_linucb_on_seed1(
    seed1_records: Sequence[Mapping[str, Any]],
    overhead: Mapping[str, float],
    tuned: TunedSeed1Params,
    tie_break_order: Tuple[int, int, int],
    charge_overhead: bool,
) -> DisjointLinUCB:
    """Train DisjointLinUCB on seed-1 trace only, then return it for frozen seed-2 eval."""
    bandit = DisjointLinUCB(
        num_arms=3,
        context_dim=CONTEXT_DIM_6D,
        alpha=tuned.linucb_alpha,
        reg_lambda=1.0,
        standardize=True,
        enable_alpha_boost=True,
        alpha_boost_factor=tuned.alpha_boost_factor,
        alpha_boost_chunks=tuned.alpha_boost_chunks,
        enable_decay=True,
        decay_gamma=tuned.decay_gamma,
        decay_cooldown_chunks=tuned.decay_cooldown_chunks,
        tie_break_order=tie_break_order,
    )
    reward_norm = RewardNormalizer(use_running_bounds=True)

    for rec in seed1_records:
        nb = int(rec["num_bins"])
        thresh = tuned.jsd_thresholds_by_bins.get(nb, tuned.jsd_threshold)
        drift_flag = float(rec["jsd_prev"]) > thresh
        ctx_vec = build_replay_context_6d(rec)
        arm, _ = bandit.select_arm(ctx_vec, drift_flag=drift_flag)
        obs_k_ms = float(rec["kernel_medians"][arm])
        cpu_oh_ms = float(overhead["total_decision_ms_colab"]) if charge_overhead else 0.0
        reward = reward_norm.compute_reward(kernel_ms=obs_k_ms, decision_overhead_ms=cpu_oh_ms)
        bandit.update(arm, reward, context=ctx_vec)

    # Freeze for seed-2 evaluation: disable drift hooks so A_a, b_a, standardizer stay fixed
    bandit.enable_alpha_boost = False
    bandit.enable_decay = False
    return bandit


def run_followup(
    raw_dir: Path = RAW_RESULTS_DIR,
    out_dir: Path = F3_OUT_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Task 2 (split hook ablations), Task 3 (exploratory frozen seed-1), and Task 4 (CI overlaps)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tuned_map = load_frozen_seed1_params()
    overhead = load_colab_host_overhead(raw_dir)

    hook_specs = (
        ("full_driftaware", True, True),
        ("no_alpha_boost", False, True),
        ("no_decay", True, False),
        ("no_hooks", False, False),
    )

    hook_rows: List[Dict[str, Any]] = []
    frozen_rows: List[Dict[str, Any]] = []

    for setting_name, bins_tuple in SETTINGS.items():
        tuned = tuned_map[setting_name]
        df_s1, _ = load_validated_setting_data(
            bins_tuple, chunk_size=2**20, workloads=EXPERIMENT_WORKLOADS, seed=1, raw_dir=raw_dir
        )
        df_s2, rep_s2 = load_validated_setting_data(
            bins_tuple, chunk_size=2**20, workloads=EXPERIMENT_WORKLOADS, seed=2, raw_dir=raw_dir
        )
        rec_s1 = build_chunk_records(df_s1, EXPERIMENT_WORKLOADS, bins_tuple, seed=1)
        rec_s2 = build_chunk_records(df_s2, EXPERIMENT_WORKLOADS, bins_tuple, seed=2)

        for eval_scope, charge_oh in (("kernel_only", False), ("e2e_with_colab_cpu", True)):
            # Task 2: separate drift-hook ablations
            for vname, e_boost, e_decay in hook_specs:
                runs = []
                for r_seed in REPLAY_SEEDS:
                    for tb in ALL_TIE_BREAK_ORDERS:
                        runs.append(
                            _run_linucb_variant_on_records(
                                records=rec_s2,
                                repeat_lookup=rep_s2,
                                overhead=overhead,
                                tuned=tuned,
                                replay_seed=r_seed,
                                tie_break_order=tb,
                                enable_alpha_boost=e_boost,
                                enable_decay=e_decay,
                                charge_overhead=charge_oh,
                            )
                        )
                ct_m, ct_lo, ct_hi = bootstrap_mean_ci([r["cum_time_ms"] for r in runs])
                rg_m, rg_lo, rg_hi = bootstrap_mean_ci([r["regret_vs_best_fixed_ms"] for r in runs])
                ac_m, ac_lo, ac_hi = bootstrap_mean_ci([r["accuracy_pct"] for r in runs])
                hook_rows.append(
                    {
                        "setting": setting_name,
                        "split": "tuned_seed1_eval_seed2",
                        "eval_scope": eval_scope,
                        "variant": vname,
                        "enable_alpha_boost": e_boost,
                        "enable_decay": e_decay,
                        "n_runs": len(runs),
                        "cum_time_ms_mean": ct_m,
                        "cum_time_ms_ci95_low": ct_lo,
                        "cum_time_ms_ci95_high": ct_hi,
                        "best_fixed_ms": float(np.mean([r["best_fixed_ms"] for r in runs])),
                        "regret_vs_best_fixed_ms_mean": rg_m,
                        "regret_vs_best_fixed_ci95_low": rg_lo,
                        "regret_vs_best_fixed_ci95_high": rg_hi,
                        "accuracy_pct_mean": ac_m,
                        "accuracy_pct_ci95_low": ac_lo,
                        "accuracy_pct_ci95_high": ac_hi,
                        "strategy_switches_mean": float(np.mean([r["strategy_switches"] for r in runs])),
                        "drift_events_mean": float(np.mean([r["drift_events"] for r in runs])),
                    }
                )

            # Task 3: Exploratory frozen LinUCB pretrained on seed 1 ONLY, frozen on seed 2
            f_runs = []
            for r_seed in REPLAY_SEEDS:
                for tb in ALL_TIE_BREAK_ORDERS:
                    pretrained = _pretrain_linucb_on_seed1(
                        seed1_records=rec_s1,
                        overhead=overhead,
                        tuned=tuned,
                        tie_break_order=tb,
                        charge_overhead=charge_oh,
                    )
                    f_runs.append(
                        _run_linucb_variant_on_records(
                            records=rec_s2,
                            repeat_lookup=rep_s2,
                            overhead=overhead,
                            tuned=tuned,
                            replay_seed=r_seed,
                            tie_break_order=tb,
                            enable_alpha_boost=False,
                            enable_decay=False,
                            charge_overhead=charge_oh,
                            pretrained_bandit=pretrained,
                            freeze_updates=True,
                        )
                    )
            ct_m, ct_lo, ct_hi = bootstrap_mean_ci([r["cum_time_ms"] for r in f_runs])
            rg_m, rg_lo, rg_hi = bootstrap_mean_ci([r["regret_vs_best_fixed_ms"] for r in f_runs])
            ac_m, ac_lo, ac_hi = bootstrap_mean_ci([r["accuracy_pct"] for r in f_runs])
            frozen_rows.append(
                {
                    "setting": setting_name,
                    "label": "exploratory_defined_post_hoc",
                    "split": "pretrained_seed1_frozen_eval_seed2",
                    "eval_scope": eval_scope,
                    "variant": "frozen_seed1_linucb",
                    "n_runs": len(f_runs),
                    "cum_time_ms_mean": ct_m,
                    "cum_time_ms_ci95_low": ct_lo,
                    "cum_time_ms_ci95_high": ct_hi,
                    "best_fixed_ms": float(np.mean([r["best_fixed_ms"] for r in f_runs])),
                    "regret_vs_best_fixed_ms_mean": rg_m,
                    "regret_vs_best_fixed_ci95_low": rg_lo,
                    "regret_vs_best_fixed_ci95_high": rg_hi,
                    "accuracy_pct_mean": ac_m,
                    "accuracy_pct_ci95_low": ac_lo,
                    "accuracy_pct_ci95_high": ac_hi,
                    "strategy_switches_mean": float(np.mean([r["strategy_switches"] for r in f_runs])),
                    "controller_overhead_ms": float(np.mean([r["controller_overhead_ms"] for r in f_runs])),
                }
            )

    hooks_df = pd.DataFrame(hook_rows)
    frozen_df = pd.DataFrame(frozen_rows)

    # Task 4: Pairwise CI overlap comparisons across F3 & hook-split variants
    f3_summary = pd.read_csv(out_dir / "ablation_summary.csv")
    combined_map: Dict[Tuple[str, str, str], Mapping[str, Any]] = {}
    for _, r in f3_summary.iterrows():
        combined_map[(str(r["setting"]), str(r["eval_scope"]), str(r["variant"]))] = r.to_dict()
    for _, r in hooks_df.iterrows():
        combined_map[(str(r["setting"]), str(r["eval_scope"]), str(r["variant"]))] = r.to_dict()

    pairs = [
        ("full_driftaware", "no_hooks"),
        ("full_driftaware", "no_alpha_boost"),
        ("full_driftaware", "no_decay"),
        ("no_alpha_boost", "no_decay"),
        ("full_driftaware", "no_linucb"),
        ("full_driftaware", "no_runtime_feedback"),
    ]
    ci_rows: List[Dict[str, Any]] = []
    for setting_name in SETTINGS:
        for eval_scope in ("kernel_only", "e2e_with_colab_cpu"):
            for va, vb in pairs:
                ra = combined_map[(setting_name, eval_scope, va)]
                rb = combined_map[(setting_name, eval_scope, vb)]
                ov_time = _ci_overlap(
                    float(ra["cum_time_ms_ci95_low"]),
                    float(ra["cum_time_ms_ci95_high"]),
                    float(rb["cum_time_ms_ci95_low"]),
                    float(rb["cum_time_ms_ci95_high"]),
                )
                ov_acc = _ci_overlap(
                    float(ra["accuracy_pct_ci95_low"]),
                    float(ra["accuracy_pct_ci95_high"]),
                    float(rb["accuracy_pct_ci95_low"]),
                    float(rb["accuracy_pct_ci95_high"]),
                )
                ci_rows.append(
                    {
                        "setting": setting_name,
                        "eval_scope": eval_scope,
                        "variant_a": va,
                        "variant_b": vb,
                        "mean_a_ms": float(ra["cum_time_ms_mean"]),
                        "ci95_a_ms": f"[{ra['cum_time_ms_ci95_low']:.3f}, {ra['cum_time_ms_ci95_high']:.3f}]",
                        "mean_b_ms": float(rb["cum_time_ms_mean"]),
                        "ci95_b_ms": f"[{rb['cum_time_ms_ci95_low']:.3f}, {rb['cum_time_ms_ci95_high']:.3f}]",
                        "time_ci_overlap": ov_time,
                        "acc_a_pct": float(ra["accuracy_pct_mean"]),
                        "acc_b_pct": float(rb["accuracy_pct_mean"]),
                        "acc_ci_overlap": ov_acc,
                    }
                )
    ci_df = pd.DataFrame(ci_rows)

    hooks_df.to_csv(out_dir / "ablation_hooks_split.csv", index=False)
    frozen_df.to_csv(out_dir / "exploratory_frozen_seed1_linucb.csv", index=False)
    ci_df.to_csv(out_dir / "f3_ci_comparisons.csv", index=False)
    return hooks_df, frozen_df, ci_df


def main() -> None:
    hooks_df, frozen_df, ci_df = run_followup()
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 240)

    print("=== TASK 2: SEPARATE DRIFT-HOOK ABLATIONS (Seed 2, Frozen Seed-1 Params) ===")
    h_cols = [
        "setting", "eval_scope", "variant", "cum_time_ms_mean",
        "cum_time_ms_ci95_low", "cum_time_ms_ci95_high",
        "regret_vs_best_fixed_ms_mean", "accuracy_pct_mean",
    ]
    print(hooks_df[h_cols].to_string(index=False))

    print("\n=== TASK 3: EXPLORATORY FROZEN SEED-1 LINUCB (Post-hoc, Seed 2 Eval, No Online Updates) ===")
    f_cols = [
        "setting", "eval_scope", "cum_time_ms_mean",
        "cum_time_ms_ci95_low", "cum_time_ms_ci95_high",
        "regret_vs_best_fixed_ms_mean", "accuracy_pct_mean", "strategy_switches_mean",
    ]
    print(frozen_df[f_cols].to_string(index=False))

    print("\n=== TASK 4: 95% BOOTSTRAP CI OVERLAP COMPARISONS ===")
    print(ci_df.to_string(index=False))


if __name__ == "__main__":
    main()
