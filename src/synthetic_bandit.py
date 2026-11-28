"""Controlled SYNTHETIC contextual bandit verification for DisjointLinUCB.

IMPORTANT:
    All timings, rewards, and regrets in this module are strictly SYNTHETIC
    (generated from controlled mathematical payoff models for algorithm
    verification). They are NOT GPU measurements and must never be cited as
    CUDA hardware performance.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PLOTS_DIR, ensure_project_directories
from src.linucb import DisjointLinUCB, RewardNormalizer


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> Tuple[float, float, float]:
    """Compute sample mean and percentile bootstrap CI across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if arr.size <= 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    low = float(np.quantile(boot_means, alpha))
    high = float(np.quantile(boot_means, 1.0 - alpha))
    return mean_val, low, high


def _synthetic_phase_context_and_means(
    phase: int,
    is_boundary: bool,
    rng: np.random.Generator,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Generate a SYNTHETIC context dict and expected arm latencies (ms) for a phase.

    - Phase 0 (low collision):    Arm 0 optimal (~1.00 ms vs 1.85, 2.70)
    - Phase 1 (medium collision): Arm 1 optimal (~1.10 ms vs 2.10, 1.85)
    - Phase 2 (high collision):   Arm 2 optimal (~1.20 ms vs 3.80, 2.20)
    """
    if phase == 0:
        coll = float(np.clip(0.005 + rng.normal(0.0, 0.001), 0.001, 0.03))
        ent = float(np.clip(0.99 + rng.normal(0.0, 0.005), 0.90, 1.0))
        max_b = float(np.clip(0.006 + rng.normal(0.0, 0.001), 0.002, 0.03))
        means = np.array([1.00, 1.85, 2.70], dtype=np.float64)
    elif phase == 1:
        coll = float(np.clip(0.08 + rng.normal(0.0, 0.008), 0.04, 0.13))
        ent = float(np.clip(0.76 + rng.normal(0.0, 0.015), 0.65, 0.85))
        max_b = float(np.clip(0.15 + rng.normal(0.0, 0.015), 0.08, 0.25))
        means = np.array([2.10, 1.10, 1.85], dtype=np.float64)
    else:
        coll = float(np.clip(0.26 + rng.normal(0.0, 0.015), 0.18, 0.45))
        ent = float(np.clip(0.45 + rng.normal(0.0, 0.020), 0.30, 0.60))
        max_b = float(np.clip(0.42 + rng.normal(0.0, 0.025), 0.28, 0.65))
        means = np.array([3.80, 2.20, 1.20], dtype=np.float64)

    jsd = float(np.clip(0.28 + rng.normal(0.0, 0.01), 0.18, 0.50)) if is_boundary else float(
        np.clip(0.004 + abs(rng.normal(0.0, 0.002)), 0.0, 0.03)
    )
    ctx = {
        "collision_prob": coll,
        "normalized_entropy": ent,
        "max_bin_share": max_b,
        "jsd_prev": jsd,
    }
    return ctx, means


def _generate_synthetic_stream(
    num_chunks: int,
    seed: int,
    noise_std: float = 0.06,
    constant_drift: bool = False,
) -> Tuple[List[Dict[str, float]], List[np.ndarray], List[bool]]:
    """Create a deterministic SYNTHETIC stream of contexts, noisy timings, and drift flags."""
    rng = np.random.default_rng(seed)
    contexts: List[Dict[str, float]] = []
    timings: List[np.ndarray] = []
    drift_flags: List[bool] = []

    if constant_drift:
        # Rotating-like scenario: context cycles across low/mid/high collision every few chunks,
        # and drift triggers on ~95% of chunks after chunk 0.
        for t in range(num_chunks):
            phase = (t // 3) % 3
            ctx, means = _synthetic_phase_context_and_means(phase, is_boundary=(t > 0), rng=rng)
            if t > 0:
                ctx["jsd_prev"] = float(np.clip(0.35 + rng.normal(0.0, 0.04), 0.15, 0.80))
            obs = np.maximum(0.05, means + rng.normal(0.0, noise_std, size=3))
            contexts.append(ctx)
            timings.append(obs)
            drift_flags.append(t > 0 and (rng.random() < 0.95))
        return contexts, timings, drift_flags

    # 3-phase abrupt regime change: equal thirds (0 -> 1 -> 2)
    p1 = num_chunks // 3
    p2 = 2 * (num_chunks // 3)
    boundaries = {p1, p2}
    for t in range(num_chunks):
        phase = 0 if t < p1 else (1 if t < p2 else 2)
        is_b = t in boundaries
        ctx, means = _synthetic_phase_context_and_means(phase, is_boundary=is_b, rng=rng)
        obs = np.maximum(0.05, means + rng.normal(0.0, noise_std, size=3))
        contexts.append(ctx)
        timings.append(obs)
        drift_flags.append(is_b)
    return contexts, timings, drift_flags


def _adaptation_delay(chosen: Sequence[int], optimal: Sequence[int], boundary: int, window: int = 5) -> int:
    """Chunks after ``boundary`` until ``window`` consecutive/rolling choices hit >=80% accuracy."""
    for offset in range(0, len(chosen) - boundary - window + 1):
        start = boundary + offset
        hits = sum(1 for i in range(start, start + window) if chosen[i] == optimal[i])
        if hits >= int(0.8 * window):
            return offset
    return len(chosen) - boundary


def _run_controller_on_stream(
    policy: str,
    contexts: Sequence[Dict[str, float]],
    timings: Sequence[np.ndarray],
    drift_flags: Sequence[bool],
    seed: int,
    lagged: bool = False,
    decision_overhead_ms: float = 0.0,
    decay_cooldown_chunks: int = 0,
) -> Dict[str, Any]:
    """Run one policy over a SYNTHETIC stream using strictly bandit feedback."""
    n = len(contexts)
    regrets = np.zeros(n, dtype=np.float64)
    chosen_arms: List[int] = []
    optimal_arms: List[int] = []
    total_latencies: List[float] = []

    rng = np.random.default_rng(seed + 9999)
    reward_norm = RewardNormalizer(use_running_bounds=True)

    bandit: Optional[DisjointLinUCB] = None
    if policy == "linucb_drift":
        bandit = DisjointLinUCB(
            alpha=0.8,
            reg_lambda=1.0,
            standardize=True,
            enable_alpha_boost=True,
            alpha_boost_factor=2.5,
            alpha_boost_chunks=6,
            enable_decay=True,
            decay_gamma=0.45,
            decay_cooldown_chunks=decay_cooldown_chunks,  # explicit: 0 = unlimited, 15 = default safe
        )
    elif policy == "linucb_no_hook":
        bandit = DisjointLinUCB(
            alpha=0.8,
            reg_lambda=1.0,
            standardize=True,
            enable_alpha_boost=False,
            enable_decay=False,
        )

    prior_ctx: Dict[str, float] = {
        "collision_prob": 1.0 / 256.0,
        "normalized_entropy": 1.0,
        "max_bin_share": 1.0 / 256.0,
        "jsd_prev": 0.0,
    }

    for t in range(n):
        ctx_in = prior_ctx if (lagged and t == 0) else (contexts[t - 1] if lagged else contexts[t])
        d_flag = False if (lagged and t == 0) else (drift_flags[t - 1] if lagged else drift_flags[t])

        if bandit is not None:
            arm, _ = bandit.select_arm(ctx_in, drift_flag=d_flag)
            obs_kernel_ms = float(timings[t][arm])
            reward = reward_norm.compute_reward(
                obs_kernel_ms, decision_overhead_ms=decision_overhead_ms
            )
            bandit.update(arm, reward, context=ctx_in)
        elif policy == "rule_based":
            c = ctx_in["collision_prob"]
            arm = 0 if c < 0.04 else (1 if c < 0.15 else 2)
        elif policy == "random":
            arm = int(rng.integers(0, 3))
        elif policy.startswith("static_"):
            arm = int(policy.split("_")[1])
        else:
            raise ValueError(f"Unknown policy '{policy}'.")

        best_arm = int(np.argmin(timings[t]))
        best_ms = float(timings[t][best_arm])
        chosen_ms = float(timings[t][arm]) + (
            0.0 if policy.startswith("static_") else decision_overhead_ms
        )
        # Regret measured in ms relative to oracle kernel latency
        regrets[t] = max(0.0, chosen_ms - best_ms)
        chosen_arms.append(arm)
        optimal_arms.append(best_arm)
        total_latencies.append(chosen_ms)

    cum_regret = np.cumsum(regrets)
    return {
        "cum_regret": cum_regret,
        "final_regret": float(cum_regret[-1]),
        "total_latency_ms": float(np.sum(total_latencies)),
        "chosen_arms": chosen_arms,
        "optimal_arms": optimal_arms,
    }


def run_synthetic_suite(
    num_seeds: int = 30,
    num_chunks: int = 300,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """Run all SYNTHETIC verification experiments and optionally save 300 dpi plot."""
    policies = ("linucb_drift", "linucb_no_hook", "rule_based", "random")
    regret_curves: Dict[str, np.ndarray] = {p: np.zeros((num_seeds, num_chunks)) for p in policies}
    final_regrets: Dict[str, List[float]] = {p: [] for p in policies}
    delays_p1: Dict[str, List[int]] = {p: [] for p in policies}
    delays_p2: Dict[str, List[int]] = {p: [] for p in policies}

    lagged_regrets: List[float] = []
    b1 = num_chunks // 3
    b2 = 2 * (num_chunks // 3)

    for s in range(num_seeds):
        contexts, timings, dflags = _generate_synthetic_stream(num_chunks=num_chunks, seed=100 + s)
        for p in policies:
            res = _run_controller_on_stream(p, contexts, timings, dflags, seed=s)
            regret_curves[p][s] = res["cum_regret"]
            final_regrets[p].append(res["final_regret"])
            delays_p1[p].append(_adaptation_delay(res["chosen_arms"], res["optimal_arms"], b1))
            delays_p2[p].append(_adaptation_delay(res["chosen_arms"], res["optimal_arms"], b2))

        res_lag = _run_controller_on_stream(
            "linucb_drift", contexts, timings, dflags, seed=s, lagged=True
        )
        lagged_regrets.append(res_lag["final_regret"])

    # Constant-drift scenario (200 chunks, drift fires ~95% of chunks)
    const_policies = ("no_decay", "decay_cooldown_0", "decay_cooldown_15")
    const_regrets: Dict[str, List[float]] = {k: [] for k in const_policies}
    for s in range(num_seeds):
        c_ctx, c_tim, c_df = _generate_synthetic_stream(
            num_chunks=200, seed=500 + s, constant_drift=True
        )
        # "no_decay" uses linucb_no_hook (enable_decay=False, enable_alpha_boost=False).
        # Both "decay_cooldown_*" variants use linucb_drift which enables both mechanisms;
        # decay_cooldown_chunks=0 means unlimited frequency (erase on nearly every chunk).
        const_regrets["no_decay"].append(
            _run_controller_on_stream("linucb_no_hook", c_ctx, c_tim, c_df, seed=s)["final_regret"]
        )
        const_regrets["decay_cooldown_0"].append(
            _run_controller_on_stream(
                "linucb_drift", c_ctx, c_tim, c_df, seed=s, decay_cooldown_chunks=0
            )["final_regret"]
        )
        const_regrets["decay_cooldown_15"].append(
            _run_controller_on_stream(
                "linucb_drift", c_ctx, c_tim, c_df, seed=s, decay_cooldown_chunks=15
            )["final_regret"]
        )

    # Cost-aware overhead test across 3 explicit regimes
    overhead_results: Dict[str, Dict[str, float]] = {}
    for oh_ms in (0.0, 1.2, 3.0):
        lin_lats = []
        static_best_lats = []
        for s in range(num_seeds):
            contexts, timings, dflags = _generate_synthetic_stream(num_chunks=num_chunks, seed=100 + s)
            res_l = _run_controller_on_stream(
                "linucb_drift", contexts, timings, dflags, seed=s, decision_overhead_ms=oh_ms
            )
            lin_lats.append(res_l["total_latency_ms"])
            static_totals = [
                _run_controller_on_stream(f"static_{arm}", contexts, timings, dflags, seed=s)[
                    "total_latency_ms"
                ]
                for arm in range(3)
            ]
            static_best_lats.append(min(static_totals))
        overhead_results[f"overhead_{oh_ms}ms"] = {
            "linucb_mean_total_ms": float(np.mean(lin_lats)),
            "best_static_mean_total_ms": float(np.mean(static_best_lats)),
        }

    summary: Dict[str, Any] = {
        "label": "SYNTHETIC_NOT_GPU",
        "num_seeds": num_seeds,
        "num_chunks": num_chunks,
        "abrupt_switch": {
            p: {
                "mean_final_regret_ms": bootstrap_mean_ci(final_regrets[p])[0],
                "ci95_low": bootstrap_mean_ci(final_regrets[p])[1],
                "ci95_high": bootstrap_mean_ci(final_regrets[p])[2],
                "mean_delay_switch1": float(np.mean(delays_p1[p])),
                "mean_delay_switch2": float(np.mean(delays_p2[p])),
            }
            for p in policies
        },
        "lagged_vs_current": {
            "current_mean_ci": bootstrap_mean_ci(final_regrets["linucb_drift"]),
            "lagged_mean_ci": bootstrap_mean_ci(lagged_regrets),
            "lag_regret_cost_ms": float(
                np.mean(lagged_regrets) - np.mean(final_regrets["linucb_drift"])
            ),
            # True when 95% bootstrap CIs overlap; difference is NOT a finding if True.
            "ci_overlap": bool(
                bootstrap_mean_ci(lagged_regrets)[1]
                <= bootstrap_mean_ci(final_regrets["linucb_drift"])[2]
                and bootstrap_mean_ci(final_regrets["linucb_drift"])[1]
                <= bootstrap_mean_ci(lagged_regrets)[2]
            ),
        },
        "constant_drift": {
            k: bootstrap_mean_ci(const_regrets[k]) for k in const_policies
        },
        "overhead_regimes": overhead_results,
    }

    if save_plot:
        ensure_project_directories()
        plot_path = PLOTS_DIR / "05_synthetic_linucb_regret.png"
        _plot_synthetic_results(regret_curves, summary, b1, b2, plot_path)
        summary["plot_path"] = plot_path

    return summary


def _plot_synthetic_results(
    regret_curves: Dict[str, np.ndarray],
    summary: Dict[str, Any],
    b1: int,
    b2: int,
    plot_path: Path,
) -> None:
    """Save 300 dpi two-panel SYNTHETIC verification figure."""
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    colors = {
        "linucb_drift": "#2f855a",
        "linucb_no_hook": "#2b6cb0",
        "rule_based": "#dd6b20",
        "random": "#c53030",
    }
    labels = {
        "linucb_drift": "LinUCB + Drift Hook",
        "linucb_no_hook": "LinUCB (No Drift Hook)",
        "rule_based": "Rule-Based",
        "random": "Random",
    }

    x = np.arange(regret_curves["linucb_drift"].shape[1])
    for policy in ("linucb_drift", "linucb_no_hook", "rule_based", "random"):
        mat = regret_curves[policy]
        mean_curve = np.mean(mat, axis=0)
        # Per-step 95% normal/bootstrap CI across seeds
        se = np.std(mat, axis=0, ddof=1) / np.sqrt(mat.shape[0])
        ax1.plot(x, mean_curve, color=colors[policy], linewidth=2.0, label=labels[policy])
        ax1.fill_between(
            x,
            mean_curve - 1.96 * se,
            mean_curve + 1.96 * se,
            color=colors[policy],
            alpha=0.15,
        )

    ax1.axvline(b1, color="black", linestyle="--", linewidth=1.1, label="Phase Switches (100, 200)")
    ax1.axvline(b2, color="black", linestyle="--", linewidth=1.1)
    ax1.set_title("SYNTHETIC Abrupt Regime-Switch Regret (30 Seeds, 95% CI)")
    ax1.set_xlabel("Chunk Index")
    ax1.set_ylabel("Cumulative Regret (ms, SYNTHETIC)")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel B: Constant drift decay cooldown + lagged vs current final regret bars
    cd = summary["constant_drift"]
    lag = summary["lagged_vs_current"]
    bar_labels = [
        "Const. Drift\nNo Decay",
        "Const. Drift\nDecay cd=0",
        "Const. Drift\nDecay cd=15",
        "Abrupt Switch\nCurrent Ctx",
        "Abrupt Switch\nLagged Ctx",
    ]
    bar_stats = [
        cd["no_decay"],
        cd["decay_cooldown_0"],
        cd["decay_cooldown_15"],
        lag["current_mean_ci"],
        lag["lagged_mean_ci"],
    ]
    means = [s[0] for s in bar_stats]
    yerr_low = [s[0] - s[1] for s in bar_stats]
    yerr_high = [s[2] - s[0] for s in bar_stats]
    bar_colors = ["#2b6cb0", "#c53030", "#2f855a", "#2f855a", "#805ad5"]

    bx = np.arange(len(bar_labels))
    bars = ax2.bar(bx, means, yerr=[yerr_low, yerr_high], capsize=4, color=bar_colors, width=0.58)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(bar_labels, fontsize=8.5)
    ax2.set_ylabel("Final Cumulative Regret (ms, SYNTHETIC)")
    ax2.set_title("SYNTHETIC Ablations: Constant-Drift Cooldown & Lagged Context (95% CI)")
    for b, m in zip(bars, means):
        ax2.text(b.get_x() + b.get_width() / 2, m + 3.0, f"{m:.1f}", ha="center", fontsize=8.5)

    fig.suptitle(
        "Stage D SYNTHETIC Bandit Verification (Not GPU Timings)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """CLI entry point for controlled SYNTHETIC LinUCB verification."""
    summary = run_synthetic_suite(num_seeds=30, num_chunks=300, save_plot=True)
    print("=== SYNTHETIC Verification (NOT GPU Timings) | 30 seeds, 300 chunks ===")
    print("\n1. Abrupt Switch Cumulative Regret (ms) & Adaptation Delay (chunks):")
    for p, stats in summary["abrupt_switch"].items():
        print(
            f"  {p:15s}: mean={stats['mean_final_regret_ms']:7.2f} ms "
            f"[{stats['ci95_low']:6.2f}, {stats['ci95_high']:6.2f}] | "
            f"delay_sw1={stats['mean_delay_switch1']:.2f}, delay_sw2={stats['mean_delay_switch2']:.2f}"
        )

    print("\n2. Constant Drift Scenario (200 chunks, ~95% drift flags):")
    for k, (m, lo, hi) in summary["constant_drift"].items():
        print(f"  {k:18s}: mean={m:7.2f} ms [{lo:6.2f}, {hi:6.2f}]")

    print("\n3. Lagged vs Current Context (Abrupt Switch):")
    cur = summary["lagged_vs_current"]["current_mean_ci"]
    lag = summary["lagged_vs_current"]["lagged_mean_ci"]
    ci_overlap = summary["lagged_vs_current"]["ci_overlap"]
    print(f"  Current context: {cur[0]:.2f} ms [{cur[1]:.2f}, {cur[2]:.2f}]")
    print(f"  Lagged context : {lag[0]:.2f} ms [{lag[1]:.2f}, {lag[2]:.2f}]")
    print(f"  Regret cost of lagging: {summary['lagged_vs_current']['lag_regret_cost_ms']:+.2f} ms")
    if ci_overlap:
        print("  95% bootstrap CIs OVERLAP — the difference is NOT a finding (noise).")
    else:
        print("  95% bootstrap CIs do NOT overlap — the difference is statistically detectable.")

    print("\n4. Cost-Aware End-to-End Overhead Regimes (300 chunks):")
    for name, vals in summary["overhead_regimes"].items():
        print(
            f"  {name:16s}: LinUCB={vals['linucb_mean_total_ms']:7.2f} ms | "
            f"Best Static (0 overhead)={vals['best_static_mean_total_ms']:7.2f} ms"
        )

    print(f"\nSaved SYNTHETIC plot: {summary['plot_path']} ({summary['plot_path'].stat().st_size} B)")


if __name__ == "__main__":
    main()
