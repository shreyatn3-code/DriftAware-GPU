"""Adaptive controllers, seed-1-only tuning, and bandit-feedback replay engine.

Replay Limitation:
    Trace-driven replay evaluates per-chunk decisions using measured Colab T4
    timings from ``experiments/results/raw/``. It excludes any real runtime
    strategy-switching cost (such as workspace/buffer reallocation or instruction
    cache coldness when switching arms between consecutive chunks).

Host Overhead Policy:
    End-to-end (``e2e``) evaluations add Colab-host CPU decision overhead from
    ``colab_host_overhead.csv`` (medians after dropping ``chunk_id == 0`` warm-up
    outlier), labeled as **Colab-host CPU time**.
"""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RAW_RESULTS_DIR
from src.cuda_harness import (
    build_raw_output_paths,
    validate_raw_repeat_df,
    validate_raw_timing_df,
)
from src.linucb import DisjointLinUCB, RewardNormalizer

CONTEXT_DIM_6D: int = 6
ALL_TIE_BREAK_ORDERS: Tuple[Tuple[int, int, int], ...] = tuple(
    itertools.permutations((0, 1, 2))
)


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> Tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` via percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if arr.size <= 1 or float(np.ptp(arr)) == 0.0:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    return (
        mean_val,
        float(np.quantile(boot_means, alpha)),
        float(np.quantile(boot_means, 1.0 - alpha)),
    )


def load_colab_host_overhead(raw_dir: Path = RAW_RESULTS_DIR) -> Dict[str, float]:
    """Load Colab-host CPU decision overhead medians after dropping ``chunk_id == 0``."""
    oh_path = Path(raw_dir) / "colab_host_overhead.csv"
    if not oh_path.exists():
        raise FileNotFoundError(f"Missing {oh_path}")
    df = pd.read_csv(oh_path)
    if df.empty or df.isna().any().any():
        raise ValueError(f"Invalid or NaN values in {oh_path}")
    steady = df[df["chunk_id"] != 0]
    if steady.empty:
        raise ValueError("colab_host_overhead.csv has no rows after dropping chunk_id == 0.")
    return {
        "feat_extract_ms_colab": float(steady["feat_extract_ms_colab"].median()),
        "select_ms_colab": float(steady["select_ms_colab"].median()),
        "update_ms_colab": float(steady["update_ms_colab"].median()),
        "total_decision_ms_colab": float(steady["total_decision_ms_colab"].median()),
    }


def load_validated_setting_data(
    num_bins_list: Sequence[int],
    chunk_size: int,
    workloads: Sequence[str],
    seed: int,
    raw_dir: Path = RAW_RESULTS_DIR,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, int, int, int, int], np.ndarray]]:
    """Load and validate raw timing & repeat CSVs for a given ``seed``."""
    timing_frames: List[pd.DataFrame] = []
    repeat_lookup: Dict[Tuple[str, int, int, int, int], np.ndarray] = {}

    for nb in num_bins_list:
        for wl in workloads:
            tp, rp = build_raw_output_paths(wl, chunk_size, nb, seed, raw_dir=raw_dir)
            if not tp.exists() or not rp.exists():
                raise FileNotFoundError(f"Missing raw CSV pair: {tp.name}, {rp.name}")
            tdf = pd.read_csv(tp)
            rdf = pd.read_csv(rp)
            ok_t, err_t = validate_raw_timing_df(tdf)
            ok_r, err_r = validate_raw_repeat_df(rdf)
            if not ok_t:
                raise ValueError(f"Timing validation failed for {tp.name}: {err_t}")
            if not ok_r:
                raise ValueError(f"Repeat validation failed for {rp.name}: {err_r}")
            timing_frames.append(tdf)

            for (cid, arm), grp in rdf.groupby(["chunk_id", "arm"], sort=False):
                repeat_lookup[(wl, int(nb), int(seed), int(cid), int(arm))] = (
                    grp.sort_values("repeat_idx")["kernel_ms"].to_numpy(dtype=np.float64)
                )

    combined = pd.concat(timing_frames, ignore_index=True)
    return combined, repeat_lookup


def build_replay_context_6d(row: Mapping[str, Any]) -> np.ndarray:
    """Build 6D raw context ``[1, collision_prob, norm_entropy, max_bin_share, jsd_prev, log2(num_bins)]``."""
    return np.array(
        [
            1.0,
            float(row["collision_prob"]),
            float(row["norm_entropy"]),
            float(row["max_bin_share"]),
            float(row["jsd_prev"]),
            float(np.log2(float(row["num_bins"]))),
        ],
        dtype=np.float64,
    )


def build_chunk_records(
    timing_df: pd.DataFrame,
    workloads: Sequence[str],
    num_bins_list: Sequence[int],
    seed: int,
) -> List[Dict[str, Any]]:
    """Build ordered per-chunk records with all 3 arms' timings and chunk features."""
    records: List[Dict[str, Any]] = []
    for nb in num_bins_list:
        for wl in workloads:
            sub = timing_df[
                (timing_df["workload"] == wl)
                & (timing_df["num_bins"] == nb)
                & (timing_df["seed"] == seed)
            ]
            for cid, cdf in sub.groupby("chunk_id", sort=True):
                by_arm = cdf.set_index("arm")
                if not all(a in by_arm.index for a in (0, 1, 2)):
                    raise ValueError(f"Missing arm in {wl} bins={nb} seed={seed} chunk={cid}")
                first = by_arm.loc[0]
                k_med = np.array(
                    [float(by_arm.loc[a, "kernel_ms_median"]) for a in (0, 1, 2)],
                    dtype=np.float64,
                )
                e_med = np.array(
                    [float(by_arm.loc[a, "e2e_ms_median"]) for a in (0, 1, 2)],
                    dtype=np.float64,
                )
                records.append(
                    {
                        "workload": str(wl),
                        "num_bins": int(nb),
                        "seed": int(seed),
                        "chunk_id": int(cid),
                        "collision_prob": float(first["collision_prob"]),
                        "norm_entropy": float(first["norm_entropy"]),
                        "max_bin_share": float(first["max_bin_share"]),
                        "jsd_prev": float(first["jsd_prev"]),
                        "kernel_medians": k_med,
                        "e2e_medians": e_med,
                        "oracle_arm": int(np.argmin(k_med)),
                    }
                )
    return records


@dataclass(frozen=True)
class TunedSeed1Params:
    """Parameters tuned strictly on seed 1 data."""

    jsd_threshold: float
    jsd_thresholds_by_bins: Dict[int, float]
    sample_once_k: int
    rule_bins_cutoff: int
    rule_coll_cutoff: float
    rule_high_bins_low_coll_arm: int
    rule_default_arm: int
    linucb_alpha: float
    alpha_boost_factor: float
    alpha_boost_chunks: int
    decay_gamma: float
    decay_cooldown_chunks: int


def calibrate_jsd_threshold_from_seed1(seed1_records: Sequence[Dict[str, Any]]) -> float:
    """Calibrate JSD threshold from seed-1 scheduled_dynamic boundary vs stationary chunks."""
    sched = [r for r in seed1_records if r["workload"] == "scheduled_dynamic"]
    if not sched:
        return 0.097082
    boundaries = {10, 20, 30}
    stationary = [r["jsd_prev"] for r in sched if r["chunk_id"] not in boundaries and r["chunk_id"] > 0]
    trans = [r["jsd_prev"] for r in sched if r["chunk_id"] in boundaries]
    if not stationary or not trans:
        return 0.097082
    return 0.5 * (float(max(stationary)) + float(min(trans)))


def calibrate_jsd_thresholds_by_bins_from_seed1(
    seed1_records: Sequence[Dict[str, Any]],
) -> Dict[int, float]:
    """Calibrate per-num_bins JSD thresholds from seed-1 scheduled_dynamic ONLY."""
    by_bins: Dict[int, List[Dict[str, Any]]] = {}
    for r in seed1_records:
        by_bins.setdefault(int(r["num_bins"]), []).append(r)
    return {
        nb: calibrate_jsd_threshold_from_seed1(recs)
        for nb, recs in sorted(by_bins.items())
    }


def fit_rule_based_on_seed1(seed1_records: Sequence[Dict[str, Any]]) -> Tuple[int, float, int, int]:
    """Fit ``(bins_cutoff, coll_cutoff, high_bins_low_coll_arm, default_arm)`` on seed 1 ONLY."""
    bins_vals = sorted({int(r["num_bins"]) for r in seed1_records})
    coll_vals = np.array(sorted({float(r["collision_prob"]) for r in seed1_records}), dtype=np.float64)
    if coll_vals.size > 1:
        midpoints = 0.5 * (coll_vals[:-1] + coll_vals[1:])
        quant_cands = np.quantile(coll_vals, np.linspace(0.01, 0.99, 99))
        coll_candidates = sorted(set(quant_cands.tolist() + midpoints[:30].tolist()))
    else:
        coll_candidates = [float(coll_vals[0])]

    best_score = float("inf")
    best_params = (bins_vals[-1], 0.05, 0, 1)

    for b_cut in bins_vals + [bins_vals[-1] + 1]:
        for c_cut in coll_candidates:
            for low_arm in (0, 1, 2):
                for def_arm in (0, 1, 2):
                    total_ms = 0.0
                    for r in seed1_records:
                        arm = (
                            low_arm
                            if (r["num_bins"] >= b_cut and r["collision_prob"] < c_cut)
                            else def_arm
                        )
                        total_ms += float(r["kernel_medians"][arm])
                    if total_ms < best_score:
                        best_score = total_ms
                        best_params = (int(b_cut), float(c_cut), int(low_arm), int(def_arm))
    return best_params


def evaluate_policy_stream(
    policy: str,
    records: Sequence[Dict[str, Any]],
    repeat_lookup: Optional[Dict[Tuple[str, int, int, int, int], np.ndarray]],
    timing_mode: str,
    overhead_dict: Mapping[str, float],
    tuned: TunedSeed1Params,
    replay_seed: int = 0,
    tie_break_order: Tuple[int, int, int] = (0, 1, 2),
    lagged: bool = False,
    decision_interval: int = 1,
    enable_alpha_boost: bool = True,
    enable_decay: bool = True,
    charge_overhead: bool = False,
) -> Dict[str, Any]:
    """Replay one controller on ``records`` with strictly bandit feedback."""
    if timing_mode not in ("repeat_sampled", "median_only"):
        raise ValueError(f"Unsupported timing_mode {timing_mode!r}.")
    if decision_interval < 1:
        raise ValueError("decision_interval must be >= 1.")

    rng = np.random.default_rng(replay_seed)
    n = len(records)

    chosen_arms: List[int] = []
    oracle_arms: List[int] = []
    step_times_ms: List[float] = []
    oracle_times_ms: List[float] = []
    arm_totals_ms = np.zeros(3, dtype=np.float64)
    drift_flags_sched: List[Tuple[int, bool]] = []

    bandit: Optional[DisjointLinUCB] = None
    reward_norm: Optional[RewardNormalizer] = None
    if policy.startswith("driftaware"):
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

    sample_obs: Dict[int, List[float]] = {0: [], 1: [], 2: []}
    frozen_arm: Optional[int] = None
    held_arm: int = 0

    for t, rec in enumerate(records):
        wl = rec["workload"]
        nb = rec["num_bins"]
        sd = rec["seed"]
        cid = rec["chunk_id"]

        # Precompute sampled/median kernel & e2e timings for ALL arms only for accounting;
        # controllers ONLY receive the chosen arm's latency after selecting.
        if timing_mode == "repeat_sampled" and repeat_lookup is not None:
            k_arms = np.array(
                [
                    float(rng.choice(repeat_lookup[(wl, nb, sd, cid, a)]))
                    for a in (0, 1, 2)
                ],
                dtype=np.float64,
            )
            e_arms = rec["e2e_medians"] + (k_arms - rec["kernel_medians"])
        else:
            k_arms = rec["kernel_medians"]
            e_arms = rec["e2e_medians"]

        # Context source (current vs lagged) — lagged uses strictly t-1 features
        if lagged:
            if cid == 0 or t == 0 or records[t - 1]["workload"] != wl or records[t - 1]["num_bins"] != nb:
                feat_src: Mapping[str, Any] = {
                    "collision_prob": 1.0 / float(nb),
                    "norm_entropy": 1.0,
                    "max_bin_share": 1.0 / float(nb),
                    "jsd_prev": 0.0,
                    "num_bins": nb,
                }
            else:
                feat_src = records[t - 1]
        else:
            feat_src = rec

        jsd_val = float(feat_src["jsd_prev"])
        thresh = tuned.jsd_thresholds_by_bins.get(nb, tuned.jsd_threshold)
        drift_flag = jsd_val > thresh
        if wl == "scheduled_dynamic" and nb == records[0]["num_bins"]:
            drift_flags_sched.append((cid, drift_flag))

        is_decision_step = (t % decision_interval) == 0
        cpu_overhead_ms = 0.0

        if policy in ("static_0", "static_1", "static_2"):
            arm = int(policy.split("_")[1])
        elif policy == "oracle":
            arm = int(np.argmin(k_arms))
        elif policy == "sample_once":
            if t < tuned.sample_once_k:
                arm = t % 3
            else:
                if frozen_arm is None:
                    means = [float(np.mean(sample_obs[a])) if sample_obs[a] else float("inf") for a in (0, 1, 2)]
                    frozen_arm = int(np.argmin(means))
                arm = frozen_arm
        elif policy == "rule_based":
            if is_decision_step:
                held_arm = (
                    tuned.rule_high_bins_low_coll_arm
                    if (nb >= tuned.rule_bins_cutoff and float(feat_src["collision_prob"]) < tuned.rule_coll_cutoff)
                    else tuned.rule_default_arm
                )
                if charge_overhead:
                    cpu_overhead_ms = float(overhead_dict["feat_extract_ms_colab"])
            arm = held_arm
        elif policy.startswith("driftaware"):
            assert bandit is not None and reward_norm is not None
            if is_decision_step:
                ctx_vec = build_replay_context_6d(feat_src)
                held_arm, _ = bandit.select_arm(ctx_vec, drift_flag=drift_flag)
                if charge_overhead:
                    cpu_overhead_ms = float(overhead_dict["total_decision_ms_colab"])
            arm = held_arm
        else:
            raise ValueError(f"Unknown policy {policy!r}.")

        # Bandit feedback: observe ONLY chosen arm's latency
        obs_k_ms = float(k_arms[arm])
        obs_e_ms = float(e_arms[arm]) + cpu_overhead_ms
        obs_ms = obs_e_ms if charge_overhead else obs_k_ms

        if policy == "sample_once" and t < tuned.sample_once_k:
            sample_obs[arm].append(obs_ms)

        if policy.startswith("driftaware") and is_decision_step:
            assert bandit is not None and reward_norm is not None
            reward = reward_norm.compute_reward(
                kernel_ms=obs_k_ms,
                decision_overhead_ms=cpu_overhead_ms,
            )
            bandit.update(arm, reward, context=build_replay_context_6d(feat_src))

        step_times_ms.append(obs_ms)
        oracle_times_ms.append(float(np.min(e_arms if charge_overhead else k_arms)))
        arm_totals_ms += (e_arms if charge_overhead else k_arms)
        chosen_arms.append(arm)
        oracle_arms.append(int(np.argmin(k_arms)))

    cum_time = float(np.sum(step_times_ms))
    oracle_total = float(np.sum(oracle_times_ms))
    best_fixed_total = float(np.min(arm_totals_ms))
    best_fixed_arm = int(np.argmin(arm_totals_ms))
    accuracy_pct = 100.0 * float(np.mean([c == o for c, o in zip(chosen_arms, oracle_arms)]))

    return {
        "cum_time_ms": cum_time,
        "oracle_total_ms": oracle_total,
        "best_fixed_total_ms": best_fixed_total,
        "best_fixed_arm": best_fixed_arm,
        "regret_vs_oracle_ms": cum_time - oracle_total,
        "regret_vs_best_fixed_ms": cum_time - best_fixed_total,
        "selection_accuracy_pct": accuracy_pct,
        "drift_flags_sched": drift_flags_sched,
    }


def tune_on_seed1(
    seed1_records: Sequence[Dict[str, Any]],
    overhead_dict: Mapping[str, float],
) -> TunedSeed1Params:
    """Tune all hyperparameters on seed 1 ONLY (never inspects seed 2)."""
    jsd_thresh = calibrate_jsd_threshold_from_seed1(seed1_records)
    jsd_by_bins = calibrate_jsd_thresholds_by_bins_from_seed1(seed1_records)
    b_cut, c_cut, low_arm, def_arm = fit_rule_based_on_seed1(seed1_records)

    best_k = 6
    best_k_time = float("inf")
    base_params = TunedSeed1Params(
        jsd_threshold=jsd_thresh,
        jsd_thresholds_by_bins=jsd_by_bins,
        sample_once_k=6,
        rule_bins_cutoff=b_cut,
        rule_coll_cutoff=c_cut,
        rule_high_bins_low_coll_arm=low_arm,
        rule_default_arm=def_arm,
        linucb_alpha=0.8,
        alpha_boost_factor=2.0,
        alpha_boost_chunks=5,
        decay_gamma=0.5,
        decay_cooldown_chunks=15,
    )
    for k in (3, 6, 9, 12):
        res_k = evaluate_policy_stream(
            "sample_once",
            seed1_records,
            repeat_lookup=None,
            timing_mode="median_only",
            overhead_dict=overhead_dict,
            tuned=TunedSeed1Params(**{**base_params.__dict__, "sample_once_k": k}),
            charge_overhead=False,
        )
        if res_k["cum_time_ms"] < best_k_time:
            best_k_time = res_k["cum_time_ms"]
            best_k = k

    best_lin = (0.8, 2.0, 5, 0.5, 15)
    best_lin_time = float("inf")
    for alpha in (0.25, 0.5, 0.8, 1.2):
        for boost_f in (1.5, 2.5):
            for gamma in (0.5, 0.7):
                cand = TunedSeed1Params(
                    jsd_threshold=jsd_thresh,
                    jsd_thresholds_by_bins=jsd_by_bins,
                    sample_once_k=best_k,
                    rule_bins_cutoff=b_cut,
                    rule_coll_cutoff=c_cut,
                    rule_high_bins_low_coll_arm=low_arm,
                    rule_default_arm=def_arm,
                    linucb_alpha=alpha,
                    alpha_boost_factor=boost_f,
                    alpha_boost_chunks=5,
                    decay_gamma=gamma,
                    decay_cooldown_chunks=15,
                )
                res_l = evaluate_policy_stream(
                    "driftaware_full",
                    seed1_records,
                    repeat_lookup=None,
                    timing_mode="median_only",
                    overhead_dict=overhead_dict,
                    tuned=cand,
                    replay_seed=1,
                    charge_overhead=False,
                )
                if res_l["cum_time_ms"] < best_lin_time:
                    best_lin_time = res_l["cum_time_ms"]
                    best_lin = (alpha, boost_f, 5, gamma, 15)

    return TunedSeed1Params(
        jsd_threshold=jsd_thresh,
        jsd_thresholds_by_bins=jsd_by_bins,
        sample_once_k=best_k,
        rule_bins_cutoff=b_cut,
        rule_coll_cutoff=c_cut,
        rule_high_bins_low_coll_arm=low_arm,
        rule_default_arm=def_arm,
        linucb_alpha=best_lin[0],
        alpha_boost_factor=best_lin[1],
        alpha_boost_chunks=best_lin[2],
        decay_gamma=best_lin[3],
        decay_cooldown_chunks=best_lin[4],
    )
