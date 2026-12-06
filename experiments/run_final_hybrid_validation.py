"""Final Hybrid Controller Trace-Replay Validation (Held-Out Seed 2 ONLY).

Evaluates ``HybridStrategyAwareController`` (with ``enable_drift_detector=False``
and ``enable_drift_detector=True``) against F2/F3 baselines (``static_1``,
``rule_based``, ``driftaware_full_curr``, ``oracle_hindsight``) on identical
held-out ``seed=2`` Tesla T4 traces (``N = 2^20``).

Strict Scientific Guardrails:
  1. All parameters are strictly calibrated on ``seed=1`` ONLY (reusing
     ``replay_seed1_tuning_params.csv`` and ``Seed1HybridCalibration``).
     Zero parameters are inspected or tuned on ``seed=2``.
  2. Evaluates both ``precomputed_features`` replay (exact trace feature
     parity with F2/F3) and ``raw_chunk`` replay (emulating live
     ``select_for_chunk`` subsampling on ``seed=2`` chunks).
  3. Preserves strict causal, zero-future-leakage ordering and separates
     ``kernel_only`` GPU trace metrics from local host CPU overhead (no
     GPU or E2E speedup claims from trace replay).
  4. Saves outputs exclusively under ``experiments/results/final_hybrid_validation/``.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_f3_ablation import load_frozen_seed1_params
from experiments.run_replay import REPLAY_SEEDS, SETTINGS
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
from src.config import (
    EXPERIMENT_CHUNK_ELEMENTS,
    EXPERIMENT_NUM_CHUNKS,
    EXPERIMENT_SEED_TEST,
    EXPERIMENT_WORKLOADS,
    PROCESSED_RESULTS_DIR,
    RAW_RESULTS_DIR,
    RESULTS_DIR,
)
from src.data_generator import generate_chunks
from src.hybrid_strategy_aware_controller import (
    HybridControllerConfig,
    HybridDecisionResult,
    HybridStrategyAwareController,
    Seed1HybridCalibration,
)
from src.linucb import DisjointLinUCB, RewardNormalizer

FINAL_VAL_DIR: Path = RESULTS_DIR / "final_hybrid_validation"


def count_switches(chosen_arms: Sequence[int]) -> int:
    """Return total arm-to-arm transitions along a sequential decision stream."""
    if len(chosen_arms) <= 1:
        return 0
    return sum(1 for i in range(1, len(chosen_arms)) if chosen_arms[i] != chosen_arms[i - 1])


def sample_stream_latencies(
    records: Sequence[Mapping[str, Any]],
    repeat_lookup: Optional[Mapping[Tuple[str, int, int, int, int], np.ndarray]],
    timing_mode: str,
    replay_seed: int,
) -> np.ndarray:
    """Draw ``(T, 3)`` per-chunk arm latencies identically to ``evaluate_policy_stream``."""
    if timing_mode not in ("repeat_sampled", "median_only"):
        raise ValueError(f"Unsupported timing_mode {timing_mode!r}.")
    rng = np.random.default_rng(replay_seed)
    t_len = len(records)
    k_mat = np.empty((t_len, 3), dtype=np.float64)
    for idx, rec in enumerate(records):
        if timing_mode == "repeat_sampled" and repeat_lookup is not None:
            wl = str(rec["workload"])
            nb = int(rec["num_bins"])
            sd = int(rec["seed"])
            cid = int(rec["chunk_id"])
            k_mat[idx, 0] = float(rng.choice(repeat_lookup[(wl, nb, sd, cid, 0)]))
            k_mat[idx, 1] = float(rng.choice(repeat_lookup[(wl, nb, sd, cid, 1)]))
            k_mat[idx, 2] = float(rng.choice(repeat_lookup[(wl, nb, sd, cid, 2)]))
        else:
            k_mat[idx, :] = np.asarray(rec["kernel_medians"], dtype=np.float64)
    return k_mat


def _baseline_run_from_k_mat(
    policy: str,
    records: Sequence[Mapping[str, Any]],
    k_mat: np.ndarray,
    tuned: TunedSeed1Params,
    tie_break_order: Tuple[int, int, int],
) -> Dict[str, Any]:
    """Run baseline policy with identical pre-sampled ``k_mat`` and track per-chunk outputs."""
    t_len = len(records)
    chosen_arms: List[int] = []
    oracle_arms: List[int] = []
    step_times_ms: List[float] = []
    oracle_times_ms: List[float] = []
    drift_count = 0
    bandit_select_count = 0
    bandit_update_count = 0

    bandit: Optional[DisjointLinUCB] = None
    reward_norm: Optional[RewardNormalizer] = None
    if policy == "driftaware_full_curr":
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

    for idx in range(t_len):
        rec = records[idx]
        nb = int(rec["num_bins"])
        k_arms = k_mat[idx]
        oracle_arm = int(np.argmin(k_arms))
        thresh = tuned.jsd_thresholds_by_bins.get(nb, tuned.jsd_threshold)
        drift_flag = float(rec["jsd_prev"]) > thresh

        if policy == "static_1":
            arm = 1
        elif policy == "oracle_hindsight":
            arm = oracle_arm
        elif policy == "rule_based":
            arm = (
                tuned.rule_high_bins_low_coll_arm
                if (nb >= tuned.rule_bins_cutoff and float(rec["collision_prob"]) < tuned.rule_coll_cutoff)
                else tuned.rule_default_arm
            )
        elif policy == "driftaware_full_curr":
            assert bandit is not None and reward_norm is not None
            if drift_flag:
                drift_count += 1
            ctx_vec = build_replay_context_6d(rec)
            arm, _ = bandit.select_arm(ctx_vec, drift_flag=drift_flag)
            bandit_select_count += 1
            reward = reward_norm.compute_reward(kernel_ms=float(k_arms[arm]), decision_overhead_ms=0.0)
            bandit.update(arm, reward, context=ctx_vec)
            bandit_update_count += 1
        else:
            raise ValueError(f"Unsupported baseline policy {policy!r}.")

        chosen_arms.append(arm)
        oracle_arms.append(oracle_arm)
        step_times_ms.append(float(k_arms[arm]))
        oracle_times_ms.append(float(k_arms[oracle_arm]))

    arm_totals = np.sum(k_mat, axis=0)
    best_fixed_total = float(np.min(arm_totals))
    best_fixed_arm = int(np.argmin(arm_totals))
    cum_time = float(np.sum(step_times_ms))
    oracle_total = float(np.sum(oracle_times_ms))
    acc_pct = 100.0 * float(np.mean([c == o for c, o in zip(chosen_arms, oracle_arms)]))

    return {
        "chosen_arms": chosen_arms,
        "oracle_arms": oracle_arms,
        "step_times_ms": step_times_ms,
        "oracle_times_ms": oracle_times_ms,
        "tier_used": [-1] * t_len,
        "cum_time_ms": cum_time,
        "oracle_total_ms": oracle_total,
        "best_fixed_total_ms": best_fixed_total,
        "best_fixed_arm": best_fixed_arm,
        "regret_vs_oracle_ms": cum_time - oracle_total,
        "regret_vs_best_fixed_ms": cum_time - best_fixed_total,
        "accuracy_pct": acc_pct,
        "switches": count_switches(chosen_arms),
        "drift_count": drift_count,
        "relevant_drift_count": drift_count if policy == "driftaware_full_curr" else 0,
        "latency_anomaly_count": 0,
        "bandit_select_count": bandit_select_count,
        "bandit_update_count": bandit_update_count,
        "tier0_count": 0,
        "tier2_count": t_len if policy == "rule_based" else 0,
        "tier3_count": t_len if policy == "driftaware_full_curr" else 0,
        "arm0_count": sum(1 for a in chosen_arms if a == 0),
        "arm1_count": sum(1 for a in chosen_arms if a == 1),
        "arm2_count": sum(1 for a in chosen_arms if a == 2),
        "tier0_reversed_any": False,
        "arm2_unmasked_any": False,
        "overhead_rows": [],
    }


def _hybrid_run_from_k_mat(
    records: Sequence[Mapping[str, Any]],
    k_mat: np.ndarray,
    enable_drift_detector: bool,
    tie_break_order: Tuple[int, int, int],
    input_mode: str,
    raw_chunks: Optional[Sequence[np.ndarray]] = None,
    calibration: Optional[Seed1HybridCalibration] = None,
    controller_seed: int = 0,
) -> Dict[str, Any]:
    """Run ``HybridStrategyAwareController`` on single-bin or pooled trace stream."""
    if input_mode not in ("precomputed_features", "raw_chunk"):
        raise ValueError(f"Unsupported input_mode {input_mode!r}.")
    if input_mode == "raw_chunk" and raw_chunks is None:
        raise ValueError("raw_chunks required when input_mode == 'raw_chunk'.")

    cal = calibration or Seed1HybridCalibration()
    cfg = HybridControllerConfig(
        enable_drift_detector=enable_drift_detector,
        tie_break_order=tie_break_order,
    )
    controllers: Dict[int, HybridStrategyAwareController] = {}

    chosen_arms: List[int] = []
    oracle_arms: List[int] = []
    step_times_ms: List[float] = []
    oracle_times_ms: List[float] = []
    tier_used_list: List[int] = []
    overhead_rows: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        nb = int(rec["num_bins"])
        ctrl = controllers.get(nb)
        if ctrl is None:
            ctrl = HybridStrategyAwareController(
                num_bins=nb,
                calibration=cal,
                config=cfg,
                seed=controller_seed,
            )
            controllers[nb] = ctrl

        t0 = time.perf_counter_ns()
        if input_mode == "raw_chunk":
            assert raw_chunks is not None
            dec: HybridDecisionResult = ctrl.select_for_chunk(raw_chunks[idx])
        else:
            dec = ctrl.select_from_precomputed_features(dict(rec))
        k_arms = k_mat[idx]
        oracle_arm = int(np.argmin(k_arms))
        exec_arm = int(dec.executed_arm if dec.executed_arm is not None else dec.chosen_arm)
        upd_ms = ctrl.observe_feedback(dec, float(k_arms[exec_arm]), cpu_overhead_ms=0.0)
        end_to_end_cpu_ctrl_ms = float(time.perf_counter_ns() - t0) * 1e-6

        chosen_arms.append(dec.chosen_arm)
        oracle_arms.append(oracle_arm)
        step_times_ms.append(float(k_arms[exec_arm]))
        oracle_times_ms.append(float(k_arms[oracle_arm]))
        tier_used_list.append(int(dec.tier_used))
        overhead_rows.append(
            {
                "num_bins": nb,
                "workload": str(rec["workload"]),
                "chunk_id": int(rec["chunk_id"]),
                "tier_used": int(dec.tier_used),
                "decision_reason": dec.decision_reason,
                "feat_extract_ms": float(dec.feat_extract_ms),
                "drift_check_ms": float(dec.drift_check_ms),
                "select_ms": float(dec.select_ms),
                "update_ms": float(upd_ms),
                "total_controller_ms": float(dec.total_controller_ms + upd_ms),
                "wall_step_ms": end_to_end_cpu_ctrl_ms,
            }
        )

    arm_totals = np.sum(k_mat, axis=0)
    best_fixed_total = float(np.min(arm_totals))
    best_fixed_arm = int(np.argmin(arm_totals))
    cum_time = float(np.sum(step_times_ms))
    oracle_total = float(np.sum(oracle_times_ms))
    acc_pct = 100.0 * float(np.mean([c == o for c, o in zip(chosen_arms, oracle_arms)]))

    return {
        "chosen_arms": chosen_arms,
        "oracle_arms": oracle_arms,
        "step_times_ms": step_times_ms,
        "oracle_times_ms": oracle_times_ms,
        "tier_used": tier_used_list,
        "cum_time_ms": cum_time,
        "oracle_total_ms": oracle_total,
        "best_fixed_total_ms": best_fixed_total,
        "best_fixed_arm": best_fixed_arm,
        "regret_vs_oracle_ms": cum_time - oracle_total,
        "regret_vs_best_fixed_ms": cum_time - best_fixed_total,
        "accuracy_pct": acc_pct,
        "switches": count_switches(chosen_arms),
        "drift_count": sum(c.drift_detected_count for c in controllers.values()),
        "relevant_drift_count": sum(c.strategy_relevant_drift_count for c in controllers.values()),
        "latency_anomaly_count": sum(c.latency_anomaly_count for c in controllers.values()),
        "bandit_select_count": sum(c.bandit_select_count for c in controllers.values()),
        "bandit_update_count": sum(c.bandit_update_count for c in controllers.values()),
        "tier0_count": sum(1 for t in tier_used_list if t == 0),
        "tier2_count": sum(1 for t in tier_used_list if t == 2),
        "tier3_count": sum(1 for t in tier_used_list if t == 3),
        "arm0_count": sum(1 for a in chosen_arms if a == 0),
        "arm1_count": sum(1 for a in chosen_arms if a == 1),
        "arm2_count": sum(1 for a in chosen_arms if a == 2),
        "tier0_reversed_any": any(c.tier0_bypass_reversed for c in controllers.values()),
        "arm2_unmasked_any": any(c.arm2_mask_reversed for c in controllers.values()),
        "overhead_rows": overhead_rows,
    }


def _generate_seed2_raw_chunks_by_nb(
    num_bins: int,
    workloads: Sequence[str] = EXPERIMENT_WORKLOADS,
    chunk_elements: int = EXPERIMENT_CHUNK_ELEMENTS,
    num_chunks: int = EXPERIMENT_NUM_CHUNKS,
    seed: int = EXPERIMENT_SEED_TEST,
) -> List[np.ndarray]:
    """Deterministically regenerate raw ``seed=2`` chunks matching ``build_chunk_records`` order."""
    chunks: List[np.ndarray] = []
    for wl in workloads:
        for _, arr in generate_chunks(
            workload=wl,
            chunk_elements=chunk_elements,
            num_chunks=num_chunks,
            num_bins=num_bins,
            seed=seed,
        ):
            chunks.append(arr)
    return chunks


def _aggregate_group(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute mean, std, median, and 95% bootstrap CI over run metrics."""
    out: Dict[str, Any] = {
        "n_runs": int(len(df)),
        "oracle_total_ms": float(df["oracle_total_ms"].mean()),
        "best_fixed_total_ms": float(df["best_fixed_total_ms"].mean()),
        "best_fixed_arm": int(df["best_fixed_arm"].iloc[0]),
    }
    metric_cols = [
        "cum_time_ms",
        "regret_vs_oracle_ms",
        "regret_vs_best_fixed_ms",
        "accuracy_pct",
        "switches",
        "drift_count",
        "relevant_drift_count",
        "latency_anomaly_count",
        "bandit_select_count",
        "tier0_count",
        "tier2_count",
        "tier3_count",
        "host_controller_total_ms",
        "host_controller_mean_ms_per_chunk",
    ]
    for col in metric_cols:
        vals = df[col].to_numpy(dtype=np.float64)
        mean_v, ci_lo, ci_hi = bootstrap_mean_ci(vals, n_boot=1000, seed=0, ci=0.95)
        out[f"{col}_mean"] = mean_v
        out[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[f"{col}_median"] = float(np.median(vals))
        out[f"{col}_ci95_low"] = ci_lo
        out[f"{col}_ci95_high"] = ci_hi
    out["beats_best_fixed"] = bool(out["regret_vs_best_fixed_ms_mean"] < 0.0)
    return out


def run_final_hybrid_validation(
    raw_dir: Path = RAW_RESULTS_DIR,
    processed_dir: Path = PROCESSED_RESULTS_DIR,
    out_dir: Path = FINAL_VAL_DIR,
    include_raw_chunks: bool = True,
    settings_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Execute held-out seed-2 trace-replay validation and save outputs under ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_seed1 = load_frozen_seed1_params(Path(processed_dir) / "replay_seed1_tuning_params.csv")
    colab_oh = load_colab_host_overhead(raw_dir)
    hybrid_cal = Seed1HybridCalibration()

    active_settings = (
        {k: SETTINGS[k] for k in settings_filter} if settings_filter is not None else SETTINGS
    )

    # Cache deterministic seed=2 chunks only for needed num_bins cleanly
    raw_cache_by_nb: Dict[int, List[np.ndarray]] = {}
    if include_raw_chunks:
        needed_bins = sorted({int(nb) for bt in active_settings.values() for nb in bt})
        for nb in needed_bins:
            raw_cache_by_nb[nb] = _generate_seed2_raw_chunks_by_nb(num_bins=nb)

    run_rows: List[Dict[str, Any]] = []
    per_wl_rows: List[Dict[str, Any]] = []
    overhead_collect: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    for setting_name, bins_tuple in active_settings.items():
        df_s2, rep_s2 = load_validated_setting_data(
            bins_tuple,
            chunk_size=EXPERIMENT_CHUNK_ELEMENTS,
            workloads=EXPERIMENT_WORKLOADS,
            seed=EXPERIMENT_SEED_TEST,
            raw_dir=raw_dir,
        )
        rec_s2 = build_chunk_records(df_s2, EXPERIMENT_WORKLOADS, bins_tuple, seed=EXPERIMENT_SEED_TEST)
        tuned = frozen_seed1[setting_name]

        raw_stream: Optional[List[np.ndarray]] = None
        if include_raw_chunks:
            raw_stream = []
            for nb in bins_tuple:
                raw_stream.extend(raw_cache_by_nb[int(nb)])
            assert len(raw_stream) == len(rec_s2)

        for timing_mode in ("repeat_sampled", "median_only"):
            seeds = REPLAY_SEEDS if timing_mode == "repeat_sampled" else (0,)
            k_mats = {
                r_seed: sample_stream_latencies(rec_s2, rep_s2, timing_mode, r_seed)
                for r_seed in seeds
            }

            # Evaluate baselines + hybrid precomputed + hybrid raw_chunk across unified (r_seed, tb)
            eval_specs: List[Tuple[str, str]] = [
                ("precomputed_features", "static_1"),
                ("precomputed_features", "rule_based"),
                ("precomputed_features", "driftaware_full_curr"),
                ("precomputed_features", "oracle_hindsight"),
                ("precomputed_features", "hybrid_det_off"),
                ("precomputed_features", "hybrid_det_on"),
            ]
            if include_raw_chunks:
                eval_specs.extend(
                    [
                        ("raw_chunk", "hybrid_det_off"),
                        ("raw_chunk", "hybrid_det_on"),
                    ]
                )

            for input_mode, ctrl_name in eval_specs:
                orders = ALL_TIE_BREAK_ORDERS if (
                    ctrl_name == "driftaware_full_curr" or ctrl_name.startswith("hybrid_")
                ) else ((0, 1, 2),)
                for r_seed in seeds:
                    k_mat = k_mats[r_seed]
                    for tb in orders:
                        if ctrl_name.startswith("hybrid_"):
                            det_on = ctrl_name == "hybrid_det_on"
                            res = _hybrid_run_from_k_mat(
                                records=rec_s2,
                                k_mat=k_mat,
                                enable_drift_detector=det_on,
                                tie_break_order=tb,
                                input_mode=input_mode,
                                raw_chunks=raw_stream if input_mode == "raw_chunk" else None,
                                calibration=hybrid_cal,
                                controller_seed=int(r_seed),
                            )
                            if (
                                input_mode == "raw_chunk"
                                and timing_mode == "repeat_sampled"
                                and res["overhead_rows"]
                            ):
                                overhead_collect.setdefault((setting_name, ctrl_name), []).extend(
                                    res["overhead_rows"]
                                )
                        else:
                            res = _baseline_run_from_k_mat(
                                policy=ctrl_name,
                                records=rec_s2,
                                k_mat=k_mat,
                                tuned=tuned,
                                tie_break_order=tb,
                            )

                        oh_rows = res["overhead_rows"]
                        host_tot = float(sum(r["total_controller_ms"] for r in oh_rows)) if oh_rows else 0.0
                        host_mean = host_tot / float(len(rec_s2)) if oh_rows else 0.0
                        run_rows.append(
                            {
                                "setting": setting_name,
                                "split": "tuned_seed1_eval_seed2",
                                "timing_mode": timing_mode,
                                "input_mode": input_mode,
                                "controller": ctrl_name,
                                "replay_seed": int(r_seed),
                                "tie_break_order": str(tb),
                                "num_chunks": len(rec_s2),
                                "cum_time_ms": res["cum_time_ms"],
                                "oracle_total_ms": res["oracle_total_ms"],
                                "best_fixed_total_ms": res["best_fixed_total_ms"],
                                "best_fixed_arm": res["best_fixed_arm"],
                                "regret_vs_oracle_ms": res["regret_vs_oracle_ms"],
                                "regret_vs_best_fixed_ms": res["regret_vs_best_fixed_ms"],
                                "accuracy_pct": res["accuracy_pct"],
                                "switches": res["switches"],
                                "drift_count": res["drift_count"],
                                "relevant_drift_count": res["relevant_drift_count"],
                                "latency_anomaly_count": res["latency_anomaly_count"],
                                "bandit_select_count": res["bandit_select_count"],
                                "bandit_update_count": res["bandit_update_count"],
                                "tier0_count": res["tier0_count"],
                                "tier2_count": res["tier2_count"],
                                "tier3_count": res["tier3_count"],
                                "arm0_count": res["arm0_count"],
                                "arm1_count": res["arm1_count"],
                                "arm2_count": res["arm2_count"],
                                "tier0_reversed_any": res["tier0_reversed_any"],
                                "arm2_unmasked_any": res["arm2_unmasked_any"],
                                "host_controller_total_ms": host_tot,
                                "host_controller_mean_ms_per_chunk": host_mean,
                                "kernel_provenance": "seed2_tesla_t4_trace",
                                "host_overhead_provenance": (
                                    "local_windows_cpu_host" if input_mode == "raw_chunk" else "precomputed_feature_path"
                                ),
                            }
                        )

                        # Record per-workload metrics on repeat_sampled for single-bin settings
                        if timing_mode == "repeat_sampled" and len(bins_tuple) == 1:
                            for wl in EXPERIMENT_WORKLOADS:
                                idxs = [i for i, r in enumerate(rec_s2) if r["workload"] == wl]
                                c_sub = [res["chosen_arms"][i] for i in idxs]
                                o_sub = [res["oracle_arms"][i] for i in idxs]
                                t_sub = [res["step_times_ms"][i] for i in idxs]
                                o_t_sub = [res["oracle_times_ms"][i] for i in idxs]
                                s1_sub = [float(k_mat[i, 1]) for i in idxs]
                                per_wl_rows.append(
                                    {
                                        "setting": setting_name,
                                        "workload": wl,
                                        "input_mode": input_mode,
                                        "controller": ctrl_name,
                                        "replay_seed": int(r_seed),
                                        "tie_break_order": str(tb),
                                        "cum_time_ms": float(sum(t_sub)),
                                        "oracle_total_ms": float(sum(o_t_sub)),
                                        "static_1_ms": float(sum(s1_sub)),
                                        "regret_vs_oracle_ms": float(sum(t_sub) - sum(o_t_sub)),
                                        "regret_vs_static1_ms": float(sum(t_sub) - sum(s1_sub)),
                                        "accuracy_pct": 100.0 * float(np.mean([a == b for a, b in zip(c_sub, o_sub)])),
                                        "switches": count_switches(c_sub),
                                    }
                                )

    runs_df = pd.DataFrame(run_rows)

    # Aggregated summary table
    summary_rows: List[Dict[str, Any]] = []
    for (setting_name, timing_mode, input_mode, ctrl_name), grp in runs_df.groupby(
        ["setting", "timing_mode", "input_mode", "controller"], sort=False
    ):
        summary_rows.append(
            {
                "setting": setting_name,
                "timing_mode": timing_mode,
                "input_mode": input_mode,
                "controller": ctrl_name,
                **_aggregate_group(grp),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    # Exact paired comparisons over the 30 shared (replay_seed, tie_break_order) keys
    paired_rows: List[Dict[str, Any]] = []
    rep_df = runs_df[runs_df["timing_mode"] == "repeat_sampled"]
    for setting_name in active_settings:
        sub_s = rep_df[rep_df["setting"] == setting_name]
        for input_mode, cand_ctrl in (
            ("precomputed_features", "hybrid_det_off"),
            ("precomputed_features", "hybrid_det_on"),
            ("raw_chunk", "hybrid_det_off"),
            ("raw_chunk", "hybrid_det_on"),
        ):
            cand = sub_s[(sub_s["input_mode"] == input_mode) & (sub_s["controller"] == cand_ctrl)]
            if cand.empty:
                continue
            for base_ctrl in ("static_1", "rule_based", "driftaware_full_curr"):
                base = sub_s[
                    (sub_s["input_mode"] == "precomputed_features")
                    & (sub_s["controller"] == base_ctrl)
                ]
                if base_ctrl == "driftaware_full_curr":
                    merged = cand.merge(
                        base,
                        on=["replay_seed", "tie_break_order"],
                        suffixes=("_cand", "_base"),
                    )
                else:
                    merged = cand.merge(
                        base.drop(columns=["tie_break_order"]),
                        on=["replay_seed"],
                        suffixes=("_cand", "_base"),
                    )
                for metric in ("cum_time_ms", "regret_vs_oracle_ms", "accuracy_pct", "switches"):
                    diffs = (
                        merged[f"{metric}_cand"].to_numpy(dtype=np.float64)
                        - merged[f"{metric}_base"].to_numpy(dtype=np.float64)
                    )
                    m_d, lo_d, hi_d = bootstrap_mean_ci(diffs, n_boot=1000, seed=0, ci=0.95)
                    paired_rows.append(
                        {
                            "setting": setting_name,
                            "input_mode": input_mode,
                            "candidate": cand_ctrl,
                            "baseline": base_ctrl,
                            "metric": metric,
                            "n_pairs": int(len(diffs)),
                            "diff_mean": m_d,
                            "diff_ci95_low": lo_d,
                            "diff_ci95_high": hi_d,
                            "excludes_zero": bool(lo_d > 0.0 or hi_d < 0.0),
                        }
                    )
    paired_df = pd.DataFrame(paired_rows)

    # Per-workload summary
    wl_raw_df = pd.DataFrame(per_wl_rows)
    wl_sum_rows: List[Dict[str, Any]] = []
    if not wl_raw_df.empty:
        for (setting_name, wl, input_mode, ctrl_name), grp in wl_raw_df.groupby(
            ["setting", "workload", "input_mode", "controller"], sort=False
        ):
            cm, clo, chi = bootstrap_mean_ci(grp["cum_time_ms"].to_numpy(np.float64))
            rm, rlo, rhi = bootstrap_mean_ci(grp["regret_vs_static1_ms"].to_numpy(np.float64))
            am, alo, ahi = bootstrap_mean_ci(grp["accuracy_pct"].to_numpy(np.float64))
            sm, slo, shi = bootstrap_mean_ci(grp["switches"].to_numpy(np.float64))
            wl_sum_rows.append(
                {
                    "setting": setting_name,
                    "workload": wl,
                    "input_mode": input_mode,
                    "controller": ctrl_name,
                    "n_runs": int(len(grp)),
                    "cum_time_ms_mean": cm,
                    "cum_time_ms_ci95_low": clo,
                    "cum_time_ms_ci95_high": chi,
                    "regret_vs_static1_ms_mean": rm,
                    "regret_vs_static1_ci95_low": rlo,
                    "regret_vs_static1_ci95_high": rhi,
                    "accuracy_pct_mean": am,
                    "accuracy_pct_ci95_low": alo,
                    "accuracy_pct_ci95_high": ahi,
                    "switches_mean": sm,
                    "switches_ci95_low": slo,
                    "switches_ci95_high": shi,
                }
            )
    wl_sum_df = pd.DataFrame(wl_sum_rows)

    # Host overhead summary by (setting, controller, tier_used), dropping cold chunk 0 per workload
    oh_sum_rows: List[Dict[str, Any]] = []
    for (setting_name, ctrl_name), rows in overhead_collect.items():
        odf = pd.DataFrame(rows)
        steady = odf[odf["chunk_id"] > 0]
        for tier_label, tdf in [("ALL", steady)] + [
            (f"TIER_{int(t)}", grp) for t, grp in sorted(steady.groupby("tier_used"))
        ]:
            if tdf.empty:
                continue
            tot = tdf["total_controller_ms"].to_numpy(dtype=np.float64)
            feat = tdf["feat_extract_ms"].to_numpy(dtype=np.float64)
            drft = tdf["drift_check_ms"].to_numpy(dtype=np.float64)
            sel = tdf["select_ms"].to_numpy(dtype=np.float64)
            upd = tdf["update_ms"].to_numpy(dtype=np.float64)
            oh_sum_rows.append(
                {
                    "setting": setting_name,
                    "controller": ctrl_name,
                    "tier_bucket": tier_label,
                    "chunk_observations": int(len(tdf)),
                    "total_ms_mean": float(np.mean(tot)),
                    "total_ms_median": float(np.median(tot)),
                    "total_ms_p95": float(np.quantile(tot, 0.95)),
                    "feat_ms_median": float(np.median(feat)),
                    "drift_ms_median": float(np.median(drft)),
                    "select_ms_median": float(np.median(sel)),
                    "update_ms_median": float(np.median(upd)),
                    "provenance": "local_windows_cpu_host_steady_state",
                }
            )
    oh_df = pd.DataFrame(oh_sum_rows)

    runs_df.to_csv(out_dir / "final_hybrid_validation_runs.csv", index=False)
    summary_df.to_csv(out_dir / "final_hybrid_validation_summary.csv", index=False)
    paired_df.to_csv(out_dir / "final_hybrid_validation_paired.csv", index=False)
    wl_sum_df.to_csv(out_dir / "final_hybrid_validation_per_workload.csv", index=False)
    oh_df.to_csv(out_dir / "final_hybrid_validation_overhead.csv", index=False)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "live_gpu_executed": False,
        "nvidia_gpu_available": False,
        "nvidia_smi_path": shutil.which("nvidia-smi"),
        "nvcc_path": shutil.which("nvcc"),
        "measurement_scope": "trace_driven_replay_seed2_with_local_host_cpu_timing",
        "replay_limitation": "Trace-driven replay excludes real CUDA strategy-switching overhead and H2D/D2H runtime interaction.",
        "seed_calibration_provenance": {
            "tuned_on_seed": 1,
            "evaluated_on_seed": EXPERIMENT_SEED_TEST,
            "hybrid_calibration": hybrid_cal.__dict__,
            "colab_host_overhead_reference_ms": colab_oh,
        },
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "output_files": [
            "final_hybrid_validation_runs.csv",
            "final_hybrid_validation_summary.csv",
            "final_hybrid_validation_paired.csv",
            "final_hybrid_validation_per_workload.csv",
            "final_hybrid_validation_overhead.csv",
            "final_hybrid_validation_metadata.json",
        ],
    }
    (out_dir / "final_hybrid_validation_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    return {
        "runs": runs_df,
        "summary": summary_df,
        "paired": paired_df,
        "per_workload": wl_sum_df,
        "overhead": oh_df,
        "metadata": meta,
    }


def main() -> None:
    t0 = time.perf_counter()
    res = run_final_hybrid_validation(include_raw_chunks=True)
    elapsed = time.perf_counter() - t0
    print(f"Final hybrid trace-replay validation finished in {elapsed:.2f}s")
    sub = res["summary"][res["summary"]["timing_mode"] == "repeat_sampled"]
    cols = [
        "setting",
        "input_mode",
        "controller",
        "cum_time_ms_mean",
        "regret_vs_best_fixed_ms_mean",
        "regret_vs_oracle_ms_mean",
        "accuracy_pct_mean",
        "switches_mean",
        "host_controller_total_ms_mean",
    ]
    print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
