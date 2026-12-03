"""Overhead-aware adaptive controller with decision gating and live streaming support.

Combines the Phase 6 optimized modules (``optimized_feature_extractor``,
``optimized_linucb``, ``optimized_drift_detector``) with configurable decision
gating mechanisms so host decision overhead and switching hysteresis can be
benchmarked cleanly without modifying any F1-F6 baseline files.

Strict safeguards:
  - Uses strictly causal past/current observations (never touches future chunks
    or unchosen arms' counterfactual latencies).
  - Never fabricates CUDA switching latency; ``estimated_switch_cost_ms`` is
    strictly an explicit configurable model parameter until measured live on GPU.
  - Exposes granular nanosecond-resolution CPU timing via ``time.perf_counter_ns()``.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adaptive_controller import CONTEXT_DIM_6D, TunedSeed1Params, build_replay_context_6d
from src.optimized_drift_detector import OptimizedJSDDriftDetector
from src.optimized_feature_extractor import (
    DEFAULT_SUBSAMPLE_SIZE,
    OptimizedChunkFeatureExtractor,
    extract_collision_prob_only,
)
from src.optimized_linucb import OptimizedDisjointLinUCB, RewardNormalizer


@dataclass(frozen=True)
class OverheadAwareConfig:
    """Configuration for experimental Phase 6 overhead-aware controllers.

    Attributes:
        variant: Controller mode: ``"opt_exact"`` (no gating, exact baseline
            LinUCB parity), ``"opt_gated"`` (LinUCB + overhead-aware decision
            gating), or ``"opt_rule_fast"`` (collision-only seed-1 rule with
            optional low-bin bypass).
        sample_size: Subsample size for CPU feature extraction (default ``2**14``).
        decision_interval: Maximum reuse interval (chunks) when workload appears
            stable and no drift is detected (``1`` disables reuse).
        max_reuse_chunks: Hard upper cap on consecutive reused chunks before
            forced reconsideration (prevents indefinite stale reuse).
        min_expected_benefit_margin: Minimum score/utility advantage over
            ``current_arm`` required before switching away (hysteresis guard).
        estimated_switch_cost_ms: Assumed CUDA switching penalty (ms) used to
            penalize reward / raise switch bar when non-zero; explicitly a
            configurable parameter, not a measured GPU counter.
        hysteresis_margin: Additional tie/oscillation margin added on top of
            switch cost penalty when evaluating a candidate switch.
        enable_low_bins_bypass: When True and ``num_bins < skip_if_bins_below``,
            immediately returns ``default_arm`` without feature extraction
            (must be calibrated strictly on tuning seed 1).
        skip_if_bins_below: Bin cutoff calibrated strictly on seed 1 (e.g.
            ``rule_bins_cutoff = 12288``).
        default_arm: Fallback/default arm for low-bin regime bypass (``1``).
        drift_reconsider: Immediately break decision reuse when JSD drift fires.
        use_fast_collision_only_when_reused: When True, skips full entropy/JSD
            on reuse steps and checks cheap collision shift only if needed.
        max_uncertainty_for_skip: Optional UCB uncertainty ceiling below which
            redundant ``update()`` calls can be skipped (``None`` disables).
    """

    variant: str = "opt_gated"
    sample_size: int = DEFAULT_SUBSAMPLE_SIZE
    decision_interval: int = 4
    max_reuse_chunks: int = 8
    min_expected_benefit_margin: float = 0.02
    estimated_switch_cost_ms: float = 0.005
    hysteresis_margin: float = 0.02
    enable_low_bins_bypass: bool = True
    skip_if_bins_below: Optional[int] = None
    default_arm: int = 1
    drift_reconsider: bool = True
    use_fast_collision_only_when_reused: bool = False
    max_uncertainty_for_skip: Optional[float] = None


@dataclass(frozen=True)
class StepDecisionResult:
    """Detailed per-chunk controller decision and nanosecond-derived timings."""

    chosen_arm: int
    reused_decision: bool
    bypassed_low_bins: bool
    drift_flag: bool
    switch_suppressed_by_hysteresis: bool
    feat_extract_ms: float
    jsd_ms: float
    ctx_ms: float
    select_ms: float
    update_ms: float
    total_controller_ms: float
    margin: float
    max_bonus: float


class OverheadAwareController:
    """Live streaming overhead-aware controller operating on raw integer chunks."""

    def __init__(
        self,
        num_bins: int,
        tuned: TunedSeed1Params,
        config: Optional[OverheadAwareConfig] = None,
        tie_break_order: Tuple[int, int, int] = (0, 1, 2),
        seed: Optional[int] = None,
    ) -> None:
        self.num_bins = int(num_bins)
        self.tuned = tuned
        self.config = config or OverheadAwareConfig()
        if self.config.variant not in ("opt_exact", "opt_gated", "opt_rule_fast"):
            raise ValueError(f"Unsupported variant {self.config.variant!r}.")

        self.seed = seed
        self._jsd_threshold = tuned.jsd_thresholds_by_bins.get(
            self.num_bins, tuned.jsd_threshold
        )
        self._low_bins_cutoff = (
            self.config.skip_if_bins_below
            if self.config.skip_if_bins_below is not None
            else tuned.rule_bins_cutoff
        )

        self.extractor = OptimizedChunkFeatureExtractor(
            num_bins=self.num_bins,
            mode="current",
            sample_size=self.config.sample_size,
            seed=seed,
            include_freq_variance=False,
        )
        self.detector = OptimizedJSDDriftDetector(
            num_bins=self.num_bins,
            threshold=self._jsd_threshold,
            ref_window_size=5,
            mode="prev",
            reset_on_drift=True,
        )
        self.bandit = OptimizedDisjointLinUCB(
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
        self.reward_norm = RewardNormalizer(use_running_bounds=True)

        self._ctx_buf = np.empty(CONTEXT_DIM_6D, dtype=np.float64)
        self._ctx_buf[0] = 1.0
        self._ctx_buf[5] = float(np.log2(float(self.num_bins)))

        self._held_arm: Optional[int] = None
        self._reuse_streak: int = 0
        self._chunk_idx: int = 0
        self._last_margin: float = 0.0
        self._last_max_bonus: float = 0.0
        self._last_coll_prob: Optional[float] = None
        self._last_decision_used_bandit: bool = False

    def reset(self) -> None:
        self.extractor.reset()
        self.detector.reset()
        self.bandit.reset()
        self.reward_norm.reset()
        self._held_arm = None
        self._reuse_streak = 0
        self._chunk_idx = 0
        self._last_margin = 0.0
        self._last_max_bonus = 0.0
        self._last_coll_prob = None
        self._last_decision_used_bandit = False

    def select_for_chunk(self, chunk: np.ndarray) -> StepDecisionResult:
        """Choose an arm for ``chunk`` and measure per-stage CPU overhead cleanly."""
        cfg = self.config

        # 1. Low-bin single-winner bypass (for gated / rule_fast when calibrated on seed 1)
        if (
            cfg.variant in ("opt_gated", "opt_rule_fast")
            and cfg.enable_low_bins_bypass
            and self.num_bins < self._low_bins_cutoff
        ):
            t0 = time.perf_counter_ns()
            chosen = int(self.tuned.rule_default_arm)
            self._held_arm = chosen
            self._last_decision_used_bandit = False
            self._chunk_idx += 1
            sel_ms = float(time.perf_counter_ns() - t0) * 1e-6
            return StepDecisionResult(
                chosen_arm=chosen,
                reused_decision=False,
                bypassed_low_bins=True,
                drift_flag=False,
                switch_suppressed_by_hysteresis=False,
                feat_extract_ms=0.0,
                jsd_ms=0.0,
                ctx_ms=0.0,
                select_ms=sel_ms,
                update_ms=0.0,
                total_controller_ms=sel_ms,
                margin=0.0,
                max_bonus=0.0,
            )

        # 2. Fast collision-only rule path
        if cfg.variant == "opt_rule_fast":
            tf0 = time.perf_counter_ns()
            step_seed = (
                int(self.seed) * 10000 + self._chunk_idx
                if self.seed is not None
                else None
            )
            coll = extract_collision_prob_only(
                chunk,
                num_bins=self.num_bins,
                sample_size=cfg.sample_size,
                rng_or_seed=step_seed,
            )
            feat_ms = float(time.perf_counter_ns() - tf0) * 1e-6
            ts0 = time.perf_counter_ns()
            chosen = (
                int(self.tuned.rule_high_bins_low_coll_arm)
                if (self.num_bins >= self.tuned.rule_bins_cutoff and coll < self.tuned.rule_coll_cutoff)
                else int(self.tuned.rule_default_arm)
            )
            self._held_arm = chosen
            self._last_coll_prob = coll
            self._last_decision_used_bandit = False
            self._chunk_idx += 1
            sel_ms = float(time.perf_counter_ns() - ts0) * 1e-6
            return StepDecisionResult(
                chosen_arm=chosen,
                reused_decision=False,
                bypassed_low_bins=False,
                drift_flag=False,
                switch_suppressed_by_hysteresis=False,
                feat_extract_ms=feat_ms,
                jsd_ms=0.0,
                ctx_ms=0.0,
                select_ms=sel_ms,
                update_ms=0.0,
                total_controller_ms=feat_ms + sel_ms,
                margin=0.0,
                max_bonus=0.0,
            )

        # 3. Gated decision reuse when within reuse window (opt_gated)
        eff_limit = min(cfg.decision_interval, cfg.max_reuse_chunks)
        if (
            cfg.variant == "opt_gated"
            and self._held_arm is not None
            and self._reuse_streak < max(0, eff_limit - 1)
        ):
            t_reuse0 = time.perf_counter_ns()
            drift_triggered = False
            feat_ms = 0.0
            if cfg.use_fast_collision_only_when_reused and self._last_coll_prob is not None:
                step_seed = (
                    int(self.seed) * 10000 + self._chunk_idx
                    if self.seed is not None
                    else None
                )
                coll_now = extract_collision_prob_only(
                    chunk,
                    num_bins=self.num_bins,
                    sample_size=cfg.sample_size,
                    rng_or_seed=step_seed,
                )
                feat_ms = float(time.perf_counter_ns() - t_reuse0) * 1e-6
                abs_jump = abs(coll_now - self._last_coll_prob)
                rel_jump = abs_jump / max(self._last_coll_prob, 1e-6)
                if rel_jump > 0.50 or abs_jump > 0.02:
                    drift_triggered = True
                    self._last_coll_prob = coll_now

            if not drift_triggered:
                self._reuse_streak += 1
                self._last_decision_used_bandit = False
                self._chunk_idx += 1
                tot_ms = float(time.perf_counter_ns() - t_reuse0) * 1e-6
                return StepDecisionResult(
                    chosen_arm=self._held_arm,
                    reused_decision=True,
                    bypassed_low_bins=False,
                    drift_flag=False,
                    switch_suppressed_by_hysteresis=False,
                    feat_extract_ms=feat_ms,
                    jsd_ms=0.0,
                    ctx_ms=0.0,
                    select_ms=max(0.0, tot_ms - feat_ms),
                    update_ms=0.0,
                    total_controller_ms=tot_ms,
                    margin=self._last_margin,
                    max_bonus=self._last_max_bonus,
                )

        # 4. Full optimized telemetry + LinUCB selection
        tf0 = time.perf_counter_ns()
        feats, probs = self.extractor.extract(chunk)
        feat_ms = float(time.perf_counter_ns() - tf0) * 1e-6
        self._last_coll_prob = feats["collision_prob"]

        tj0 = time.perf_counter_ns()
        drift_res = self.detector.update(probs, is_probs=True)
        drift_flag = bool(drift_res.drift_flag)
        jsd_ms = float(time.perf_counter_ns() - tj0) * 1e-6

        tc0 = time.perf_counter_ns()
        self._ctx_buf[1] = feats["collision_prob"]
        self._ctx_buf[2] = feats["normalized_entropy"]
        self._ctx_buf[3] = feats["max_bin_share"]
        self._ctx_buf[4] = feats["jsd_prev"]
        ctx_ms = float(time.perf_counter_ns() - tc0) * 1e-6

        ts0 = time.perf_counter_ns()
        cand_arm, margin, max_bonus, _ = self.bandit.select_arm_fast(
            self._ctx_buf, drift_flag=drift_flag
        )
        suppressed = False
        chosen = cand_arm
        if (
            cfg.variant == "opt_gated"
            and self._held_arm is not None
            and cand_arm != self._held_arm
            and not (cfg.drift_reconsider and drift_flag)
        ):
            # Compare score advantage against hysteresis + switch penalty bar
            scores = self.bandit._scores_buf
            advantage = scores[cand_arm] - scores[self._held_arm]
            required_bar = cfg.min_expected_benefit_margin + cfg.hysteresis_margin + (
                0.01 * cfg.estimated_switch_cost_ms if cfg.estimated_switch_cost_ms > 0.0 else 0.0
            )
            if advantage < required_bar:
                chosen = self._held_arm
                suppressed = True

        self._held_arm = chosen
        self._reuse_streak = 0
        self._last_margin = margin
        self._last_max_bonus = max_bonus
        self._last_decision_used_bandit = True
        self._chunk_idx += 1
        select_ms = float(time.perf_counter_ns() - ts0) * 1e-6

        return StepDecisionResult(
            chosen_arm=chosen,
            reused_decision=False,
            bypassed_low_bins=False,
            drift_flag=drift_flag,
            switch_suppressed_by_hysteresis=suppressed,
            feat_extract_ms=feat_ms,
            jsd_ms=jsd_ms,
            ctx_ms=ctx_ms,
            select_ms=select_ms,
            update_ms=0.0,
            total_controller_ms=feat_ms + jsd_ms + ctx_ms + select_ms,
            margin=margin,
            max_bonus=max_bonus,
        )

    def observe_feedback(
        self,
        decision: StepDecisionResult,
        kernel_ms: float,
        cpu_overhead_ms: float = 0.0,
    ) -> float:
        """Update bandit with observed chosen-arm latency; returns measured update_ms."""
        if self.config.variant == "opt_rule_fast" or not self._last_decision_used_bandit:
            return 0.0
        if (
            self.config.max_uncertainty_for_skip is not None
            and not decision.drift_flag
            and decision.max_bonus < self.config.max_uncertainty_for_skip
            and self.bandit._step_idx > 10
        ):
            return 0.0

        t0 = time.perf_counter_ns()
        reward = self.reward_norm.compute_reward(
            kernel_ms=kernel_ms,
            decision_overhead_ms=cpu_overhead_ms,
        )
        # Reuses pending_x and pending_A_inv_x without rebuilding context
        self.bandit.update(decision.chosen_arm, reward, context=None)
        return float(time.perf_counter_ns() - t0) * 1e-6


def evaluate_overhead_aware_stream(
    config: OverheadAwareConfig,
    records: Sequence[Mapping[str, Any]],
    repeat_lookup: Optional[Dict[Tuple[str, int, int, int, int], np.ndarray]],
    timing_mode: str,
    tuned: TunedSeed1Params,
    feat_overhead_by_bins_ms: Optional[Mapping[int, float]] = None,
    select_overhead_ms: float = 0.0,
    update_overhead_ms: float = 0.0,
    reuse_overhead_ms: float = 0.0,
    replay_seed: int = 0,
    tie_break_order: Tuple[int, int, int] = (0, 1, 2),
    charge_overhead: bool = False,
) -> Dict[str, Any]:
    """Replay Phase 6 overhead-aware controller on trace records with bandit feedback."""
    if timing_mode not in ("repeat_sampled", "median_only"):
        raise ValueError(f"Unsupported timing_mode {timing_mode!r}.")

    rng = np.random.default_rng(replay_seed)
    feat_map = feat_overhead_by_bins_ms or {}

    bandit = OptimizedDisjointLinUCB(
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

    chosen_arms: List[int] = []
    oracle_arms: List[int] = []
    step_times_ms: List[float] = []
    oracle_times_ms: List[float] = []
    arm_totals_ms = np.zeros(3, dtype=np.float64)
    total_cpu_ms = 0.0
    switches = 0
    gated_skips = 0
    drift_reconsiderations = 0
    hysteresis_suppressions = 0

    held_arm: Optional[int] = None
    reuse_streak = 0
    eff_interval = min(config.decision_interval, config.max_reuse_chunks)
    low_bins_cut = (
        config.skip_if_bins_below
        if config.skip_if_bins_below is not None
        else tuned.rule_bins_cutoff
    )

    for rec in records:
        wl = str(rec["workload"])
        nb = int(rec["num_bins"])
        sd = int(rec["seed"])
        cid = int(rec["chunk_id"])

        if timing_mode == "repeat_sampled" and repeat_lookup is not None:
            k_arms = np.array(
                [float(rng.choice(repeat_lookup[(wl, nb, sd, cid, a)])) for a in (0, 1, 2)],
                dtype=np.float64,
            )
            e_arms = rec["e2e_medians"] + (k_arms - rec["kernel_medians"])
        else:
            k_arms = rec["kernel_medians"]
            e_arms = rec["e2e_medians"]

        jsd_val = float(rec["jsd_prev"])
        thresh = tuned.jsd_thresholds_by_bins.get(nb, tuned.jsd_threshold)
        drift_flag = jsd_val > thresh

        cpu_ms = 0.0
        did_bandit_step = False
        bypassed = False

        if (
            config.variant in ("opt_gated", "opt_rule_fast")
            and config.enable_low_bins_bypass
            and nb < low_bins_cut
        ):
            arm = int(tuned.rule_default_arm)
            held_arm = arm
            reuse_streak = 0
            bypassed = True
        elif config.variant == "opt_rule_fast":
            arm = (
                int(tuned.rule_high_bins_low_coll_arm)
                if (nb >= tuned.rule_bins_cutoff and float(rec["collision_prob"]) < tuned.rule_coll_cutoff)
                else int(tuned.rule_default_arm)
            )
            held_arm = arm
            if charge_overhead:
                cpu_ms = float(feat_map.get(nb, 0.0)) + select_overhead_ms
        elif (
            config.variant == "opt_gated"
            and held_arm is not None
            and reuse_streak < max(0, eff_interval - 1)
            and not (config.drift_reconsider and drift_flag)
        ):
            arm = held_arm
            reuse_streak += 1
            gated_skips += 1
            if charge_overhead:
                cpu_ms = reuse_overhead_ms
        else:
            if config.variant == "opt_gated" and drift_flag and held_arm is not None:
                drift_reconsiderations += 1
            ctx_vec = build_replay_context_6d(rec)
            cand_arm, _, _, _ = bandit.select_arm_fast(ctx_vec, drift_flag=drift_flag)
            arm = cand_arm
            if (
                config.variant == "opt_gated"
                and held_arm is not None
                and cand_arm != held_arm
                and not (config.drift_reconsider and drift_flag)
            ):
                scores = bandit._scores_buf
                advantage = scores[cand_arm] - scores[held_arm]
                required_bar = config.min_expected_benefit_margin + config.hysteresis_margin
                if advantage < required_bar:
                    arm = held_arm
                    hysteresis_suppressions += 1
            held_arm = arm
            reuse_streak = 0
            did_bandit_step = True
            if charge_overhead:
                cpu_ms = float(feat_map.get(nb, 0.0)) + select_overhead_ms + update_overhead_ms

        obs_k_ms = float(k_arms[arm])
        obs_e_ms = float(e_arms[arm]) + cpu_ms
        obs_ms = obs_e_ms if charge_overhead else obs_k_ms

        if did_bandit_step and not bypassed:
            reward = reward_norm.compute_reward(
                kernel_ms=obs_k_ms,
                decision_overhead_ms=cpu_ms,
            )
            bandit.update(arm, reward, context=None)

        if chosen_arms and arm != chosen_arms[-1]:
            switches += 1

        total_cpu_ms += cpu_ms
        step_times_ms.append(obs_ms)
        oracle_times_ms.append(float(np.min(e_arms if charge_overhead else k_arms)))
        arm_totals_ms += e_arms if charge_overhead else k_arms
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
        "controller_overhead_ms": total_cpu_ms,
        "strategy_switches": switches,
        "gated_skips": gated_skips,
        "drift_reconsiderations": drift_reconsiderations,
        "hysteresis_suppressions": hysteresis_suppressions,
    }
