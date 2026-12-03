"""STEP F3 — Controlled Ablation Experiments on Seed 2 (preserving all F2 files).

Outputs exclusively to ``experiments/results/f3_ablation_seed2/``:
  - ablation_seed2.csv
  - ablation_summary.csv
  - ablation_configuration.json
  - ablation_execution_log.txt
  - plots/*.png (300 dpi)

Never overwrites ``replay_main_results.csv``, ``replay_first_run_log.txt``,
``replay_sensitivity.csv``, or ``replay_seed1_tuning_params.csv``.
"""

from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
from src.config import EXPERIMENT_WORKLOADS, PROCESSED_RESULTS_DIR, RAW_RESULTS_DIR
from src.linucb import DisjointLinUCB, RewardNormalizer

F3_OUT_DIR: Path = Path("experiments/results/f3_ablation_seed2")
F3_PLOTS_DIR: Path = F3_OUT_DIR / "plots"

SETTINGS: Dict[str, Tuple[int, ...]] = {
    "bins_256_at_2p20": (256,),
    "bins_12288_at_2p20": (12288,),
    "pooled_all_bins_at_2p20": (256, 4096, 8192, 12288),
}

REPLAY_SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)

ABLATION_VARIANTS: Tuple[str, ...] = (
    "full_driftaware",
    "no_jsd",
    "no_linucb",
    "no_runtime_feedback",
)


def load_frozen_seed1_params(
    tuning_csv: Path = PROCESSED_RESULTS_DIR / "replay_seed1_tuning_params.csv",
) -> Dict[str, TunedSeed1Params]:
    """Load untouched seed-1 tuned parameters from CSV (never recalibrates on seed 2)."""
    if not tuning_csv.exists():
        raise FileNotFoundError(f"Missing seed-1 tuning params CSV: {tuning_csv}")
    df = pd.read_csv(tuning_csv)
    if df.empty:
        raise ValueError(f"{tuning_csv} is empty.")

    out: Dict[str, TunedSeed1Params] = {}
    for _, row in df.iterrows():
        setting = str(row["setting"])
        jsd_map_raw = ast.literal_eval(str(row["jsd_thresholds_by_bins"]))
        jsd_map = {int(k): float(v) for k, v in jsd_map_raw.items()}
        out[setting] = TunedSeed1Params(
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


def run_ablation_variant(
    variant: str,
    records: Sequence[Mapping[str, Any]],
    repeat_lookup: Mapping[Tuple[str, int, int, int, int], np.ndarray],
    overhead: Mapping[str, float],
    tuned: TunedSeed1Params,
    replay_seed: int,
    tie_break_order: Tuple[int, int, int],
    charge_overhead: bool,
) -> Dict[str, Any]:
    """Execute one controlled F3 ablation variant on seed-2 records."""
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f"Unknown ablation variant: {variant!r}")

    rng = np.random.default_rng(replay_seed)
    use_linucb = variant in ("full_driftaware", "no_jsd", "no_runtime_feedback")
    use_jsd_hooks = variant in ("full_driftaware", "no_runtime_feedback")
    use_online_update = variant in ("full_driftaware", "no_jsd")

    bandit: DisjointLinUCB | None = None
    reward_norm: RewardNormalizer | None = None
    if use_linucb:
        bandit = DisjointLinUCB(
            num_arms=3,
            context_dim=CONTEXT_DIM_6D,
            alpha=tuned.linucb_alpha,
            reg_lambda=1.0,
            standardize=True,
            enable_alpha_boost=use_jsd_hooks,
            alpha_boost_factor=tuned.alpha_boost_factor,
            alpha_boost_chunks=tuned.alpha_boost_chunks,
            enable_decay=use_jsd_hooks,
            decay_gamma=tuned.decay_gamma,
            decay_cooldown_chunks=tuned.decay_cooldown_chunks,
            tie_break_order=tie_break_order,
        )
        reward_norm = RewardNormalizer(use_running_bounds=True)

    chosen_arms: List[int] = []
    oracle_arms: List[int] = []
    step_times_ms: List[float] = []
    arm_totals_ms = np.zeros(3, dtype=np.float64)
    total_cpu_overhead_ms = 0.0
    drift_events = 0
    sched_flags: List[Tuple[int, bool]] = []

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
        drift_flag = (float(rec["jsd_prev"]) > thresh) if use_jsd_hooks else False
        if drift_flag:
            drift_events += 1
        if wl == "scheduled_dynamic" and nb == int(records[0]["num_bins"]):
            sched_flags.append((cid, drift_flag))

        cpu_oh_ms = 0.0
        if variant == "no_linucb":
            arm = (
                tuned.rule_high_bins_low_coll_arm
                if (
                    nb >= tuned.rule_bins_cutoff
                    and float(rec["collision_prob"]) < tuned.rule_coll_cutoff
                )
                else tuned.rule_default_arm
            )
            if charge_overhead:
                cpu_oh_ms = float(overhead["feat_extract_ms_colab"])
        else:
            assert bandit is not None
            ctx_vec = build_replay_context_6d(rec)
            arm, _ = bandit.select_arm(ctx_vec, drift_flag=drift_flag)
            if charge_overhead:
                if use_online_update:
                    cpu_oh_ms = float(overhead["total_decision_ms_colab"])
                else:
                    # Without runtime feedback/update, only feat_extract + select_arm apply
                    cpu_oh_ms = float(overhead["feat_extract_ms_colab"] + overhead["select_ms_colab"])

        obs_k_ms = float(k_arms[arm])
        obs_e_ms = float(e_arms[arm]) + cpu_oh_ms
        obs_ms = obs_e_ms if charge_overhead else obs_k_ms

        if use_linucb and use_online_update:
            assert bandit is not None and reward_norm is not None
            reward = reward_norm.compute_reward(
                kernel_ms=obs_k_ms,
                decision_overhead_ms=cpu_oh_ms,
            )
            bandit.update(arm, reward, context=build_replay_context_6d(rec))

        total_cpu_overhead_ms += cpu_oh_ms
        step_times_ms.append(obs_ms)
        arm_totals_ms += e_arms if charge_overhead else k_arms
        chosen_arms.append(arm)
        oracle_arms.append(int(np.argmin(k_arms)))

    switches = sum(1 for i in range(1, len(chosen_arms)) if chosen_arms[i] != chosen_arms[i - 1])
    cum_time = float(np.sum(step_times_ms))
    best_fixed_total = float(np.min(arm_totals_ms))
    best_fixed_arm = int(np.argmin(arm_totals_ms))
    acc_pct = 100.0 * float(np.mean([c == o for c, o in zip(chosen_arms, oracle_arms)]))

    sched_delay_str = "N/A (JSD disabled)"
    if use_jsd_hooks and sched_flags:
        fmap = {c: fl for c, fl in sched_flags}
        delays = [0 if fmap.get(b, False) else -1 for b in (10, 20, 30)]
        sched_delay_str = str(delays)

    return {
        "cum_time_ms": cum_time,
        "best_fixed_ms": best_fixed_total,
        "best_fixed_arm": best_fixed_arm,
        "regret_vs_best_fixed_ms": cum_time - best_fixed_total,
        "accuracy_pct": acc_pct,
        "strategy_switches": int(switches),
        "drift_events": int(drift_events) if use_jsd_hooks else 0,
        "sched_delay_by_construction": sched_delay_str,
        "controller_overhead_ms": float(total_cpu_overhead_ms),
    }


def validate_f3_inputs(raw_dir: Path = RAW_RESULTS_DIR) -> Dict[str, Any]:
    """Validate all seed-2 raw files, correctness flags, and frozen seed-1 parameters."""
    tuned_map = load_frozen_seed1_params()
    overhead = load_colab_host_overhead(raw_dir)
    all_correct = True
    total_rows = 0

    for setting_name, bins_tuple in SETTINGS.items():
        if setting_name not in tuned_map:
            raise KeyError(f"Setting {setting_name} missing from replay_seed1_tuning_params.csv")
        df_s2, rep_s2 = load_validated_setting_data(
            bins_tuple, chunk_size=2**20, workloads=EXPERIMENT_WORKLOADS, seed=2, raw_dir=raw_dir
        )
        if not bool(df_s2["correct"].all()):
            all_correct = False
            raise ValueError(f"Found correct=False in {setting_name} seed=2")
        total_rows += len(df_s2)
        if len(rep_s2) == 0:
            raise ValueError(f"Empty repeat lookup for {setting_name}")

    return {
        "tuned_settings": list(tuned_map.keys()),
        "overhead_medians": overhead,
        "seed2_rows_validated": total_rows,
        "all_histograms_correct": all_correct,
    }


def _generate_f3_plots(summary_df: pd.DataFrame, plots_dir: Path) -> List[Path]:
    """Generate 300 dpi comparison plots for Step F3."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9.5,
        }
    )
    saved: List[Path] = []
    colors = {
        "full_driftaware": "#2b6cb0",
        "no_jsd": "#805ad5",
        "no_linucb": "#2f855a",
        "no_runtime_feedback": "#c53030",
    }
    short_labels = {
        "full_driftaware": "Full DriftAware",
        "no_jsd": "No-JSD",
        "no_linucb": "No-LinUCB\n(Rule-Based)",
        "no_runtime_feedback": "No-Runtime\nFeedback",
    }

    settings_order = ("bins_256_at_2p20", "bins_12288_at_2p20", "pooled_all_bins_at_2p20")

    # Plot 1: Cumulative Time (Kernel-only vs E2E)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for r_idx, scope in enumerate(("kernel_only", "e2e_with_colab_cpu")):
        for c_idx, sname in enumerate(settings_order):
            ax = axes[r_idx, c_idx]
            sub = summary_df[
                (summary_df["eval_scope"] == scope) & (summary_df["setting"] == sname)
            ].set_index("variant")
            means = [float(sub.loc[v, "cum_time_ms_mean"]) for v in ABLATION_VARIANTS]
            lo = [float(sub.loc[v, "cum_time_ms_mean"] - sub.loc[v, "cum_time_ms_ci95_low"]) for v in ABLATION_VARIANTS]
            hi = [float(sub.loc[v, "cum_time_ms_ci95_high"] - sub.loc[v, "cum_time_ms_mean"]) for v in ABLATION_VARIANTS]
            bf = float(sub.loc["full_driftaware", "best_fixed_ms"])
            x = np.arange(len(ABLATION_VARIANTS))
            bars = ax.bar(
                x, means, yerr=[lo, hi], capsize=4,
                color=[colors[v] for v in ABLATION_VARIANTS], width=0.58
            )
            ax.axhline(bf, color="black", linestyle="--", linewidth=1.2, label=f"Best Fixed ({bf:.1f} ms)")
            ax.set_xticks(x)
            ax.set_xticklabels([short_labels[v] for v in ABLATION_VARIANTS], fontsize=8)
            ax.set_title(f"{sname}\n({scope})", fontsize=9.5)
            ax.set_ylabel("Cumulative Time (ms)")
            ax.legend(loc="upper left", fontsize=7.5)
            for b, m in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, m * 1.01, f"{m:.1f}", ha="center", va="bottom", fontsize=7.5)
    fig.suptitle("F3 Ablation (Seed 2): Cumulative Time vs Best Fixed (95% Bootstrap CI)", fontweight="bold")
    fig.tight_layout()
    p1 = plots_dir / "01_f3_cum_time_comparison.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # Plot 2: Regret vs Best Fixed (Kernel-only & E2E)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for idx, scope in enumerate(("kernel_only", "e2e_with_colab_cpu")):
        ax = axes[idx]
        width = 0.20
        x = np.arange(len(settings_order))
        for vi, v in enumerate(ABLATION_VARIANTS):
            vals = []
            for sname in settings_order:
                row = summary_df[
                    (summary_df["eval_scope"] == scope)
                    & (summary_df["setting"] == sname)
                    & (summary_df["variant"] == v)
                ].iloc[0]
                vals.append(float(row["regret_vs_best_fixed_ms_mean"]))
            ax.bar(x + (vi - 1.5) * width, vals, width=width, color=colors[v], label=short_labels[v].replace("\n", " "))
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(["256 bins", "12288 bins", "Pooled"], fontsize=9)
        ax.set_ylabel("Regret vs Best Fixed (ms)\n(<0 beats best fixed)")
        ax.set_title(f"Regret vs Best Fixed ({scope})")
        ax.legend(fontsize=8)
    fig.suptitle("F3 Ablation (Seed 2): Regret vs Best Fixed Strategy", fontweight="bold")
    fig.tight_layout()
    p2 = plots_dir / "02_f3_regret_vs_best_fixed.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # Plot 3: Accuracy (%) and Strategy Switches (kernel_only)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(settings_order))
    width = 0.20
    kdf = summary_df[summary_df["eval_scope"] == "kernel_only"]
    for vi, v in enumerate(ABLATION_VARIANTS):
        accs = [float(kdf[(kdf["setting"] == s) & (kdf["variant"] == v)].iloc[0]["accuracy_pct_mean"]) for s in settings_order]
        sws = [float(kdf[(kdf["setting"] == s) & (kdf["variant"] == v)].iloc[0]["strategy_switches_mean"]) for s in settings_order]
        ax1.bar(x + (vi - 1.5) * width, accs, width=width, color=colors[v], label=short_labels[v].replace("\n", " "))
        ax2.bar(x + (vi - 1.5) * width, sws, width=width, color=colors[v], label=short_labels[v].replace("\n", " "))
    ax1.set_xticks(x)
    ax1.set_xticklabels(["256 bins", "12288 bins", "Pooled"])
    ax1.set_ylabel("Oracle Arm Selection Accuracy (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Selection Accuracy (kernel_only)")
    ax1.legend(fontsize=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["256 bins", "12288 bins", "Pooled"])
    ax2.set_ylabel("Mean Strategy Switches")
    ax2.set_title("Strategy Switches Across Stream (kernel_only)")
    ax2.legend(fontsize=8)
    fig.suptitle("F3 Ablation (Seed 2): Selection Accuracy & Switching Behaviour", fontweight="bold")
    fig.tight_layout()
    p3 = plots_dir / "03_f3_accuracy_and_switches.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)
    return saved


def run_f3_ablation_suite(
    raw_dir: Path = RAW_RESULTS_DIR,
    out_dir: Path = F3_OUT_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Path]]:
    """Run all 4 F3 ablation variants on seed 2 and save artifacts."""
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: List[str] = []

    val_info = validate_f3_inputs(raw_dir)
    log_lines.append(f"Validation PASS: {val_info}")

    tuned_map = load_frozen_seed1_params()
    overhead = load_colab_host_overhead(raw_dir)

    run_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for setting_name, bins_tuple in SETTINGS.items():
        tuned = tuned_map[setting_name]
        df_s2, rep_s2 = load_validated_setting_data(
            bins_tuple, chunk_size=2**20, workloads=EXPERIMENT_WORKLOADS, seed=2, raw_dir=raw_dir
        )
        rec_s2 = build_chunk_records(df_s2, EXPERIMENT_WORKLOADS, bins_tuple, seed=2)

        for eval_scope, charge_oh in (("kernel_only", False), ("e2e_with_colab_cpu", True)):
            for variant in ABLATION_VARIANTS:
                orders = ALL_TIE_BREAK_ORDERS if variant != "no_linucb" else ((0, 1, 2),)
                variant_runs: List[Dict[str, Any]] = []
                for r_seed in REPLAY_SEEDS:
                    for tb in orders:
                        res = run_ablation_variant(
                            variant=variant,
                            records=rec_s2,
                            repeat_lookup=rep_s2,
                            overhead=overhead,
                            tuned=tuned,
                            replay_seed=r_seed,
                            tie_break_order=tb,
                            charge_overhead=charge_oh,
                        )
                        variant_runs.append(res)
                        run_rows.append(
                            {
                                "setting": setting_name,
                                "seed": 2,
                                "eval_scope": eval_scope,
                                "variant": variant,
                                "replay_seed": r_seed,
                                "tie_break_order": str(tb),
                                "all_histograms_correct": True,
                                **res,
                            }
                        )

                ct_m, ct_lo, ct_hi = bootstrap_mean_ci([r["cum_time_ms"] for r in variant_runs])
                rg_m, rg_lo, rg_hi = bootstrap_mean_ci([r["regret_vs_best_fixed_ms"] for r in variant_runs])
                ac_m, ac_lo, ac_hi = bootstrap_mean_ci([r["accuracy_pct"] for r in variant_runs])
                sw_m, sw_lo, sw_hi = bootstrap_mean_ci([r["strategy_switches"] for r in variant_runs])

                summary_rows.append(
                    {
                        "setting": setting_name,
                        "split": "tuned_seed1_eval_seed2",
                        "eval_scope": eval_scope,
                        "variant": variant,
                        "n_runs": len(variant_runs),
                        "cum_time_ms_mean": ct_m,
                        "cum_time_ms_ci95_low": ct_lo,
                        "cum_time_ms_ci95_high": ct_hi,
                        "best_fixed_ms": float(np.mean([r["best_fixed_ms"] for r in variant_runs])),
                        "best_fixed_arm": int(variant_runs[0]["best_fixed_arm"]),
                        "regret_vs_best_fixed_ms_mean": rg_m,
                        "regret_vs_best_fixed_ci95_low": rg_lo,
                        "regret_vs_best_fixed_ci95_high": rg_hi,
                        "accuracy_pct_mean": ac_m,
                        "accuracy_pct_ci95_low": ac_lo,
                        "accuracy_pct_ci95_high": ac_hi,
                        "strategy_switches_mean": sw_m,
                        "strategy_switches_ci95_low": sw_lo,
                        "strategy_switches_ci95_high": sw_hi,
                        "drift_events_mean": float(np.mean([r["drift_events"] for r in variant_runs])),
                        "sched_delay_by_construction": variant_runs[0]["sched_delay_by_construction"],
                        "controller_overhead_ms": float(np.mean([r["controller_overhead_ms"] for r in variant_runs])),
                        "all_histograms_correct": True,
                    }
                )
                log_lines.append(
                    f"[{setting_name} | {eval_scope} | {variant}] "
                    f"cum={ct_m:.3f} ms | regret_bf={rg_m:+.3f} ms | acc={ac_m:.2f}% | switches={sw_m:.1f}"
                )

    runs_df = pd.DataFrame(run_rows)
    summary_df = pd.DataFrame(summary_rows)

    runs_df.to_csv(out_dir / "ablation_seed2.csv", index=False)
    summary_df.to_csv(out_dir / "ablation_summary.csv", index=False)

    config_payload = {
        "seed": 2,
        "tuned_on_seed": 1,
        "tuning_params_source": str(PROCESSED_RESULTS_DIR / "replay_seed1_tuning_params.csv"),
        "overhead_source": str(raw_dir / "colab_host_overhead.csv"),
        "overhead_medians_excl_chunk0_ms": overhead,
        "settings": {k: list(v) for k, v in SETTINGS.items()},
        "replay_seeds": list(REPLAY_SEEDS),
        "tie_break_orders": [list(o) for o in ALL_TIE_BREAK_ORDERS],
        "variants": {
            "full_driftaware": "DisjointLinUCB(6D) + JSD drift boost/decay + online RewardNormalizer/bandit.update",
            "no_jsd": "DisjointLinUCB(6D) + online bandit.update, with JSD drift triggers/hooks disabled",
            "no_linucb": "Seed-1 fitted rule_based selector (no LinUCB, no JSD hooks, no online update)",
            "no_runtime_feedback": "DisjointLinUCB.select_arm + JSD hooks, with online bandit.update disabled (collapses to tie_break_order[0])",
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
    }
    (out_dir / "ablation_configuration.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )
    plot_paths = _generate_f3_plots(summary_df, out_dir / "plots")
    log_lines.append(f"Plots saved: {[str(p) for p in plot_paths]}")
    (out_dir / "ablation_execution_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    return runs_df, summary_df, plot_paths


def main() -> None:
    _, summary_df, plots = run_f3_ablation_suite()
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 220)
    cols = [
        "setting",
        "eval_scope",
        "variant",
        "cum_time_ms_mean",
        "best_fixed_ms",
        "regret_vs_best_fixed_ms_mean",
        "accuracy_pct_mean",
        "strategy_switches_mean",
        "drift_events_mean",
        "controller_overhead_ms",
    ]
    print("=== STEP F3 ABLATION SUMMARY (Seed 2, Frozen Seed-1 Params) ===")
    print(summary_df[cols].to_string(index=False))
    print("\nSaved plots:", [str(p) for p in plots])


if __name__ == "__main__":
    main()
