"""Phase 8.1 Core Hybrid Strategy-Aware GPU Controller.

Implements the first stage of the hybrid architecture designed in
``PHASE7_3_HYBRID_CONTROLLER_DESIGN.md`` while strictly preserving all F1-F6
baseline modules and Phase 6 experimental modules via read-only imports.

Scope implemented in Phase 8.1:
  1. Tier 0 bin-count bypass (reversible via periodic alternative-arm probes).
  2. Rule-first strategy selection using fast collision-only telemetry.
  3. Calibrated collision-probability gray-zone detection.
  4. Selective LinUCB invocation (only in gray-zone / post-reversal fallback).
  5. Reversible Arm 2 eligibility masking (unmaskable via probe or latency degradation).
  6. Deterministic causal state & feedback handling (never updates LinUCB unless invoked).

Explicitly deferred to later sub-phases (NOT implemented here):
  - Strategy-relevance contention drift detection (Mechanism B).
  - GPU/C++ telemetry kernels (Mechanism E2).
  - Switching-cost hysteresis & cooldown barriers (Mechanism D).
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adaptive_controller import CONTEXT_DIM_6D, TunedSeed1Params
from src.phase8_7_sampling_histogram import (
    DEFAULT_SUBSAMPLE_SIZE,
    extract_collision_and_histogram,
    extract_collision_prob_only,
    fast_extract_subsample_features,
    fast_jensen_shannon_divergence,
    features_and_ent_from_histogram,
    sample_collision_and_hist_fast,
    sample_histogram_and_stats_fast,
)
from src.optimized_linucb import OptimizedDisjointLinUCB, RewardNormalizer
from src.strategy_relevance_drift_detector import (
    ContentionSignature,
    LatencyAnomalyObservation,
    Seed1ContentionCalibration,
    StrategyRelevanceDriftConfig,
    StrategyRelevanceDriftDetector,
    StrategyRelevanceDriftResult,
)

ALL_ARMS: Tuple[int, int, int] = (0, 1, 2)
_P87_EXTRACT_COLL_ONLY = extract_collision_prob_only
_P87_EXTRACT_COLL_HIST = extract_collision_and_histogram
_P87_FAST_SUB = fast_extract_subsample_features


@dataclass(frozen=True)
class Seed1HybridCalibration:
    """Parameters calibrated strictly from ``seed=1`` Tesla T4 data.

    Separated cleanly from ``HybridControllerConfig`` (experimental defaults)
    to prevent test-seed leakage and preserve threshold provenance.

    Attributes:
        bypass_bins_cutoff: Calibrated bin threshold below which Arm 1 won 100%
            of ``seed=1`` chunks (``12288`` for Tesla T4 across ``{256, 4096, 8192}``).
        bypass_default_arm: Single-winner arm below ``bypass_bins_cutoff`` (``1``).
        rule_bins_cutoff: Frozen ``seed=1`` bin cutoff from
            ``replay_seed1_tuning_params.csv`` (``12288``).
        rule_coll_cutoff: Frozen ``seed=1`` collision-probability cutoff
            (``0.0008303442597389249`` at ``12288`` bins).
        rule_high_bins_low_coll_arm: Rule arm when ``num_bins >= rule_bins_cutoff``
            and ``collision_prob < rule_coll_cutoff`` (``0``, ``global_atomic``).
        rule_default_arm: Fallback rule arm (``1``, ``shared_histogram``).
        gray_zone_low: Lower bound of collision-probability uncertainty band around
            ``rule_coll_cutoff`` (default ``0.5 * rule_coll_cutoff``, strictly above
            ``seed=1`` ``uniform`` max ``0.000145``).
        gray_zone_high: Upper bound of collision-probability uncertainty band around
            ``rule_coll_cutoff`` (default ``2.0 * rule_coll_cutoff``, strictly below
            ``seed=1`` ``moderate_skew`` min ``0.002593``).
    """

    # --- Seed-1 Calibrated Constants (from experiments/results/processed/replay_seed1_tuning_params.csv) ---
    bypass_bins_cutoff: int = 12288
    bypass_default_arm: int = 1
    rule_bins_cutoff: int = 12288
    rule_coll_cutoff: float = 0.0008303442597389249
    rule_high_bins_low_coll_arm: int = 0
    rule_default_arm: int = 1
    gray_zone_low: float = 0.5 * 0.0008303442597389249
    gray_zone_high: float = 2.0 * 0.0008303442597389249

    def __post_init__(self) -> None:
        if self.bypass_bins_cutoff < 2:
            raise ValueError(f"bypass_bins_cutoff must be >= 2, got {self.bypass_bins_cutoff}.")
        if self.rule_bins_cutoff < 2:
            raise ValueError(f"rule_bins_cutoff must be >= 2, got {self.rule_bins_cutoff}.")
        for name, arm in (
            ("bypass_default_arm", self.bypass_default_arm),
            ("rule_high_bins_low_coll_arm", self.rule_high_bins_low_coll_arm),
            ("rule_default_arm", self.rule_default_arm),
        ):
            if arm not in ALL_ARMS:
                raise ValueError(f"{name} must be in (0, 1, 2), got {arm}.")
        if not (0.0 <= self.gray_zone_low <= self.rule_coll_cutoff <= self.gray_zone_high <= 1.0):
            raise ValueError(
                "Require 0.0 <= gray_zone_low <= rule_coll_cutoff <= gray_zone_high <= 1.0; "
                f"got ({self.gray_zone_low}, {self.rule_coll_cutoff}, {self.gray_zone_high})."
            )

    @classmethod
    def from_tuned_seed1_params(
        cls,
        tuned: TunedSeed1Params,
        bypass_bins_cutoff: Optional[int] = None,
        gray_zone_low_mult: float = 0.5,
        gray_zone_high_mult: float = 2.0,
    ) -> "Seed1HybridCalibration":
        """Build hybrid calibration from a frozen ``TunedSeed1Params`` instance."""
        if not (0.0 <= gray_zone_low_mult <= 1.0 <= gray_zone_high_mult):
            raise ValueError(
                "Require 0.0 <= gray_zone_low_mult <= 1.0 <= gray_zone_high_mult."
            )
        b_cut = int(bypass_bins_cutoff) if bypass_bins_cutoff is not None else int(tuned.rule_bins_cutoff)
        c_cut = float(tuned.rule_coll_cutoff)
        return cls(
            bypass_bins_cutoff=b_cut,
            bypass_default_arm=int(tuned.rule_default_arm),
            rule_bins_cutoff=int(tuned.rule_bins_cutoff),
            rule_coll_cutoff=c_cut,
            rule_high_bins_low_coll_arm=int(tuned.rule_high_bins_low_coll_arm),
            rule_default_arm=int(tuned.rule_default_arm),
            gray_zone_low=min(c_cut, max(0.0, c_cut * float(gray_zone_low_mult))),
            gray_zone_high=min(1.0, max(c_cut, c_cut * float(gray_zone_high_mult))),
        )


@dataclass(frozen=True)
class HybridControllerConfig:
    """Experimental algorithmic configuration (NOT calibrated from workload seeds).

    Attributes:
        sample_size: Subsample size for CPU collision/feature extraction.
        enable_tier0_bypass: Enable fast low-bin bypass when ``num_bins < bypass_bins_cutoff``.
        tier0_probe_interval: Probe an alternative arm every N Tier-0 chunks
            (``0`` disables probing; default experimental value ``50``).
        tier0_probe_arms: Candidate alternative arms cycled during Tier-0 probes.
        tier0_probe_revert_margin_ms: Minimum latency advantage (ms) over Tier-0
            default arm baseline required to reverse Tier-0 bypass.
        tier0_probe_confirmations: Number of probe wins required to reverse Tier-0 bypass.
        enable_gray_zone_bandit: Invoke selective LinUCB inside ``[gray_zone_low, gray_zone_high]``.
        linucb_alpha: UCB exploration coefficient (experimental default ``0.25``).
        linucb_reg_lambda: Ridge regularization prior ``lambda > 0``.
        linucb_standardize: Online Welford standardization inside selective LinUCB.
        enable_arm2_masking: Initially mask dominated Arm 2 in Tier 3.
        arm2_probe_interval: Periodic Arm-2 check interval in Tier-3 steps (``0`` = anomaly-only).
        arm2_unmask_degradation_ratio: Ratio above eligible baseline triggering Arm-2 unmask.
        arm2_unmask_margin_ms: Absolute ms tolerance / improvement margin for Arm-2 unmasking.
        arm2_unmask_confirmations: Consecutive anomalies or probe wins required to unmask Arm 2.
        tie_break_order: Deterministic arm permutation for tie-breaking.
        ema_alpha: Exponential moving average smoothing factor for causal arm baselines.
    """

    # --- Experimental Defaults ---
    sample_size: int = DEFAULT_SUBSAMPLE_SIZE
    enable_tier0_bypass: bool = True
    tier0_probe_interval: int = 50
    tier0_probe_arms: Tuple[int, ...] = (0, 2)
    tier0_probe_revert_margin_ms: float = 0.002
    tier0_probe_confirmations: int = 1
    enable_gray_zone_bandit: bool = True
    linucb_alpha: float = 0.25
    linucb_reg_lambda: float = 1.0
    linucb_standardize: bool = True
    enable_arm2_masking: bool = True
    arm2_probe_interval: int = 0
    arm2_unmask_degradation_ratio: float = 1.25
    arm2_unmask_margin_ms: float = 0.01
    arm2_unmask_confirmations: int = 1
    tie_break_order: Tuple[int, int, int] = (0, 1, 2)
    ema_alpha: float = 0.2
    # --- Phase 8.3 Strategy-Relevance Drift Detector Integration (opt-in to preserve Phase 8.1 defaults) ---
    enable_drift_detector: bool = False
    drift_config: Optional[StrategyRelevanceDriftConfig] = None
    invoke_linucb_on_latency_anomaly: bool = True
    collect_latency_in_tier0: bool = True
    tier0_probe_on_latency_anomaly: bool = True

    def __post_init__(self) -> None:
        if self.sample_size < 1:
            raise ValueError(f"sample_size must be >= 1, got {self.sample_size}.")
        if self.tier0_probe_interval < 0:
            raise ValueError(f"tier0_probe_interval must be >= 0, got {self.tier0_probe_interval}.")
        if self.tier0_probe_confirmations < 1:
            raise ValueError(
                f"tier0_probe_confirmations must be >= 1, got {self.tier0_probe_confirmations}."
            )
        for a in self.tier0_probe_arms:
            if a not in ALL_ARMS:
                raise ValueError(f"Invalid arm {a} in tier0_probe_arms.")
        if self.linucb_alpha < 0.0:
            raise ValueError(f"linucb_alpha must be >= 0, got {self.linucb_alpha}.")
        if self.linucb_reg_lambda <= 0.0:
            raise ValueError(f"linucb_reg_lambda must be > 0, got {self.linucb_reg_lambda}.")
        if self.arm2_probe_interval < 0:
            raise ValueError(f"arm2_probe_interval must be >= 0, got {self.arm2_probe_interval}.")
        if self.arm2_unmask_degradation_ratio < 1.0:
            raise ValueError(
                f"arm2_unmask_degradation_ratio must be >= 1.0, got {self.arm2_unmask_degradation_ratio}."
            )
        if self.arm2_unmask_confirmations < 1:
            raise ValueError(
                f"arm2_unmask_confirmations must be >= 1, got {self.arm2_unmask_confirmations}."
            )
        if sorted(self.tie_break_order) != [0, 1, 2]:
            raise ValueError(
                f"tie_break_order must be a permutation of (0, 1, 2), got {self.tie_break_order}."
            )
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must lie in (0, 1], got {self.ema_alpha}.")


@dataclass(frozen=True)
class HybridDecisionResult:
    """Decision record and per-stage CPU overhead timings for one chunk."""

    chosen_arm: int
    decision_reason: str
    tier_used: int
    used_bandit: bool
    bypassed_low_bins: bool
    probe_triggered: bool
    arm2_masked: bool
    eligible_arms: Tuple[int, ...]
    in_gray_zone: bool
    collision_prob: Optional[float]
    feat_extract_ms: float
    select_ms: float
    total_controller_ms: float
    # --- Phase 8.3 Explainability Fields (defaulted for Phase 8.1 parity) ---
    drift_detector_ran: bool = False
    drift_detected: bool = False
    strategy_relevant_drift: bool = False
    drift_reason: Optional[str] = None
    reevaluation_triggered: bool = False
    linucb_invoked_on_reeval: bool = False
    latency_anomaly_contributed: bool = False
    executed_arm: Optional[int] = None
    drift_check_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.executed_arm is None:
            object.__setattr__(self, "executed_arm", self.chosen_arm)


class HybridStrategyAwareController:
    """Phase 8.1 Hybrid Strategy-Aware GPU Controller.

    Routes decisions strictly causally through:
      - Tier 0: Low-bin single-winner bypass with periodic alternative-arm probes.
      - Tier 2: Fast collision-only rule selector outside the gray zone.
      - Tier 3: Selective ``OptimizedDisjointLinUCB`` inside the gray zone (or after
        Tier-0 bypass reversal) with reversible Arm-2 eligibility masking.
    """

    def __init__(
        self,
        num_bins: int,
        calibration: Optional[Seed1HybridCalibration] = None,
        config: Optional[HybridControllerConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        if isinstance(num_bins, bool) or not isinstance(num_bins, (int, np.integer)):
            raise ValueError(f"num_bins must be an integer >= 2, got {num_bins!r}.")
        if int(num_bins) < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

        self.num_bins = int(num_bins)
        self.calibration = calibration or Seed1HybridCalibration()
        self.config = config or HybridControllerConfig()
        self.seed = int(seed) if seed is not None else None

        self._inv_log2_bins: float = 1.0 / math.log2(float(self.num_bins))
        self._log2_bins: float = math.log2(float(self.num_bins))
        self._ctx_buf: np.ndarray = np.empty(CONTEXT_DIM_6D, dtype=np.float64)
        self._ctx_buf[0] = 1.0
        self._ctx_buf[5] = self._log2_bins

        self.bandit = OptimizedDisjointLinUCB(
            num_arms=3,
            context_dim=CONTEXT_DIM_6D,
            alpha=self.config.linucb_alpha,
            reg_lambda=self.config.linucb_reg_lambda,
            standardize=self.config.linucb_standardize,
            enable_alpha_boost=False,
            enable_decay=False,
            tie_break_order=self.config.tie_break_order,
        )
        self.reward_norm = RewardNormalizer(use_running_bounds=True)

        self._prob_buf_a: np.ndarray = np.zeros(self.num_bins, dtype=np.float64)
        self._prob_buf_b: np.ndarray = np.zeros(self.num_bins, dtype=np.float64)
        self._use_buf_a: bool = True

        self._probe_alternatives: Tuple[int, ...] = tuple(
            a for a in self.config.tier0_probe_arms if a != self.calibration.bypass_default_arm
        )
        if not self._probe_alternatives:
            self._probe_alternatives = tuple(
                a for a in ALL_ARMS if a != self.calibration.bypass_default_arm
            )

        self.drift_detector: Optional[StrategyRelevanceDriftDetector] = (
            self._build_drift_detector() if self.config.enable_drift_detector else None
        )

        self.reset()

    def _build_contention_calibration(self) -> Seed1ContentionCalibration:
        cal = self.calibration
        return Seed1ContentionCalibration(
            bypass_bins_cutoff=cal.bypass_bins_cutoff,
            rule_bins_cutoff=cal.rule_bins_cutoff,
            rule_coll_cutoff=cal.rule_coll_cutoff,
            gray_zone_low=cal.gray_zone_low,
            gray_zone_high=cal.gray_zone_high,
        )

    def _build_drift_detector(self) -> StrategyRelevanceDriftDetector:
        d_cfg = (
            self.config.drift_config
            if self.config.drift_config is not None
            else StrategyRelevanceDriftConfig(sample_size=self.config.sample_size)
        )
        return StrategyRelevanceDriftDetector(
            num_bins=self.num_bins,
            calibration=self._build_contention_calibration(),
            config=d_cfg,
            seed=self.seed,
        )

    def reset(self) -> None:
        """Reset all controller state, drift detector state, statistics, and safeguards."""
        self.bandit.reset()
        self.reward_norm.reset()
        if self.drift_detector is not None:
            self.drift_detector.reset()
        self._prob_buf_a.fill(0.0)
        self._prob_buf_b.fill(0.0)
        self._use_buf_a = True
        self._prev_probs: Optional[np.ndarray] = None
        self._prev_hist: Optional[np.ndarray] = None
        self._prev_ent_bits: float = 0.0
        self._prev_sub_n: int = 0
        self._unseeded_rng: Optional[np.random.Generator] = (
            np.random.default_rng() if self.seed is None else None
        )

        self._tier0_bypass_active: bool = bool(
            self.config.enable_tier0_bypass and self.num_bins < self.calibration.bypass_bins_cutoff
        )
        self._tier0_bypass_reversed: bool = False
        self._arm2_masked: bool = bool(self.config.enable_arm2_masking)
        self._arm2_mask_reversed: bool = False

        self._chunk_idx: int = 0
        self._tier0_steps: int = 0
        self._tier0_probe_cursor: int = 0
        self._tier0_revert_hits: int = 0
        self._tier3_steps: int = 0
        self._arm2_unmask_hits: int = 0

        self._arm_ema_ms: Dict[int, Optional[float]] = {0: None, 1: None, 2: None}
        self._pending_decision: Optional[HybridDecisionResult] = None
        self._pending_latency_anomaly: bool = False
        self._pending_latency_obs: Optional[LatencyAnomalyObservation] = None

        # Telemetry / observability counters
        self.bandit_select_count: int = 0
        self.bandit_update_count: int = 0
        self.tier0_bypass_count: int = 0
        self.tier0_probe_count: int = 0
        self.tier2_rule_count: int = 0
        self.arm2_probe_count: int = 0
        self.drift_check_count: int = 0
        self.drift_detected_count: int = 0
        self.strategy_relevant_drift_count: int = 0
        self.reevaluation_count: int = 0
        self.linucb_reeval_count: int = 0
        self.latency_feedback_count: int = 0
        self.latency_anomaly_count: int = 0
        self.subsample_extract_count: int = 0

    @property
    def tier0_bypass_active(self) -> bool:
        return self._tier0_bypass_active

    @property
    def tier0_bypass_reversed(self) -> bool:
        return self._tier0_bypass_reversed

    @property
    def arm2_masked(self) -> bool:
        return self._arm2_masked

    @property
    def arm2_mask_reversed(self) -> bool:
        return self._arm2_mask_reversed

    def unmask_arm2(self) -> None:
        """Manually or explicitly unmask Arm 2 for subsequent Tier 3 selections."""
        self._arm2_masked = False
        self._arm2_mask_reversed = True

    def mask_arm2(self) -> None:
        """Re-enable Arm 2 masking."""
        self._arm2_masked = True
        self._arm2_unmask_hits = 0

    def _step_seed(self) -> Union[np.random.SeedSequence, np.random.Generator, None]:
        if self.seed is None:
            return self._unseeded_rng
        return np.random.SeedSequence([self.seed, self._chunk_idx])

    @staticmethod
    def _validate_chunk(chunk: Any) -> np.ndarray:
        if chunk is None:
            raise ValueError("chunk cannot be None.")
        arr = chunk if isinstance(chunk, np.ndarray) else np.asarray(chunk)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D chunk array, got shape {arr.shape}.")
        if arr.dtype == np.bool_:
            raise ValueError("Expected integer dtype for chunk, got bool.")
        if arr.size > 0 and arr.dtype.kind not in ("i", "u"):
            raise ValueError(f"Expected integer dtype for chunk, got {arr.dtype}.")
        return arr

    def _select_best_eligible(self, eligible: Tuple[int, ...]) -> int:
        scores = self.bandit._scores_buf
        ordered = [a for a in self.config.tie_break_order if a in eligible]
        best_arm = ordered[0]
        best_score = scores[best_arm]
        for arm in ordered[1:]:
            if scores[arm] > best_score + 1e-12:
                best_score = scores[arm]
                best_arm = arm
        return best_arm

    def _eligible_arms(self) -> Tuple[int, ...]:
        return (0, 1) if self._arm2_masked else ALL_ARMS

    def _consume_pending_latency_anomaly(self) -> bool:
        pending = self._pending_latency_anomaly
        self._pending_latency_anomaly = False
        self._pending_latency_obs = None
        return pending

    def _tier0_step(self) -> HybridDecisionResult:
        """Execute Tier 0 bypass or lightweight probe without telemetry or LinUCB."""
        t0 = time.perf_counter_ns()
        cal = self.calibration
        cfg = self.config
        self._tier0_steps += 1
        pending_lat_anom = self._consume_pending_latency_anomaly()
        anomaly_probe = bool(
            self.drift_detector is not None
            and pending_lat_anom
            and cfg.tier0_probe_on_latency_anomaly
        )
        periodic_probe = (
            cfg.tier0_probe_interval > 0
            and self._tier0_steps > 1
            and (self._tier0_steps % cfg.tier0_probe_interval == 0)
        )
        is_probe = periodic_probe or anomaly_probe
        if is_probe:
            probe_arm = self._probe_alternatives[
                self._tier0_probe_cursor % len(self._probe_alternatives)
            ]
            self._tier0_probe_cursor += 1
            self.tier0_probe_count += 1
            chosen = int(probe_arm)
            reason = "tier0_probe"
            bypassed = False
        else:
            self.tier0_bypass_count += 1
            chosen = int(cal.bypass_default_arm)
            reason = "tier0_bypass"
            bypassed = True
        if pending_lat_anom:
            self.reevaluation_count += 1
        sel_ms = float(time.perf_counter_ns() - t0) * 1e-6
        dec = HybridDecisionResult(
            chosen_arm=chosen,
            decision_reason=reason,
            tier_used=0,
            used_bandit=False,
            bypassed_low_bins=bypassed,
            probe_triggered=is_probe,
            arm2_masked=self._arm2_masked,
            eligible_arms=self._eligible_arms(),
            in_gray_zone=False,
            collision_prob=None,
            feat_extract_ms=0.0,
            select_ms=sel_ms,
            total_controller_ms=sel_ms,
            drift_detector_ran=False,
            drift_detected=pending_lat_anom,
            strategy_relevant_drift=pending_lat_anom,
            drift_reason="latency_anomaly_post_execution" if pending_lat_anom else None,
            reevaluation_triggered=pending_lat_anom,
            linucb_invoked_on_reeval=False,
            latency_anomaly_contributed=pending_lat_anom,
            drift_check_ms=0.0,
        )
        self._pending_decision = dec
        self._chunk_idx += 1
        return dec

    def _route_non_tier0(
        self,
        coll: float,
        feat_ms: float,
        get_full_feats_fn: Any,
        drift_res: Optional[StrategyRelevanceDriftResult] = None,
        drift_check_ms: float = 0.0,
        pending_lat_anom: bool = False,
    ) -> HybridDecisionResult:
        """Shared Tier 2 (rule-first) vs. Tier 3 (selective LinUCB) routing."""
        cal = self.calibration
        cfg = self.config

        drift_ran = drift_res is not None
        contention_drift = bool(drift_res.drift_detected) if drift_res is not None else False
        contention_relevant = bool(drift_res.strategy_relevant) if drift_res is not None else False

        drift_detected = bool(contention_drift or pending_lat_anom)
        strategy_relevant = bool(contention_relevant or pending_lat_anom)
        reeval = bool(strategy_relevant)

        if pending_lat_anom and contention_relevant:
            drift_reason: Optional[str] = "strategy_relevant_contention_and_latency_anomaly"
        elif pending_lat_anom and contention_drift:
            drift_reason = "latency_anomaly_with_non_relevant_contention_shift"
        elif pending_lat_anom:
            drift_reason = "latency_anomaly_post_execution"
        elif drift_res is not None:
            drift_reason = drift_res.decision_reason
        else:
            drift_reason = None

        if drift_detected:
            self.drift_detected_count += 1
        if strategy_relevant:
            self.strategy_relevant_drift_count += 1
        if reeval:
            self.reevaluation_count += 1

        in_gray = (
            cfg.enable_gray_zone_bandit
            and (self.num_bins >= cal.rule_bins_cutoff)
            and (cal.gray_zone_low <= coll <= cal.gray_zone_high)
        )
        force_bandit_after_reversal = self._tier0_bypass_reversed and (
            self.num_bins < cal.bypass_bins_cutoff
        )
        force_bandit_on_anomaly = bool(pending_lat_anom and cfg.invoke_linucb_on_latency_anomaly)

        # TIER 2: Confident Rule-First Path (recalculates zone cleanly without LinUCB churn)
        if not in_gray and not force_bandit_after_reversal and not force_bandit_on_anomaly:
            ts0 = time.perf_counter_ns()
            if self.num_bins >= cal.rule_bins_cutoff and coll < cal.rule_coll_cutoff:
                chosen = int(cal.rule_high_bins_low_coll_arm)
                reason = "tier2_rule_low_coll"
            else:
                chosen = int(cal.rule_default_arm)
                reason = "tier2_rule_default"
            self.tier2_rule_count += 1
            sel_ms = float(time.perf_counter_ns() - ts0) * 1e-6
            dec = HybridDecisionResult(
                chosen_arm=chosen,
                decision_reason=reason,
                tier_used=2,
                used_bandit=False,
                bypassed_low_bins=False,
                probe_triggered=False,
                arm2_masked=self._arm2_masked,
                eligible_arms=self._eligible_arms(),
                in_gray_zone=False,
                collision_prob=coll,
                feat_extract_ms=feat_ms,
                select_ms=sel_ms,
                total_controller_ms=feat_ms + drift_check_ms + sel_ms,
                drift_detector_ran=drift_ran,
                drift_detected=drift_detected,
                strategy_relevant_drift=strategy_relevant,
                drift_reason=drift_reason,
                reevaluation_triggered=reeval,
                linucb_invoked_on_reeval=False,
                latency_anomaly_contributed=pending_lat_anom,
                drift_check_ms=drift_check_ms,
            )
            self._pending_decision = dec
            self._chunk_idx += 1
            return dec

        # TIER 3: Selective LinUCB Invocation (Gray Zone, Post-Tier0-Reversal, or Latency Anomaly)
        extra_feat_ms, feats = get_full_feats_fn()
        total_feat_ms = feat_ms + float(extra_feat_ms)

        ts0 = time.perf_counter_ns()
        self._ctx_buf[1] = float(feats["collision_prob"])
        self._ctx_buf[2] = float(feats["normalized_entropy"])
        self._ctx_buf[3] = float(feats["max_bin_share"])
        self._ctx_buf[4] = float(feats["jsd_prev"])

        self.bandit.select_arm_fast(self._ctx_buf, drift_flag=False)
        self._tier3_steps += 1
        self.bandit_select_count += 1
        linucb_on_reeval = bool(reeval)
        if linucb_on_reeval:
            self.linucb_reeval_count += 1

        is_arm2_probe = (
            self._arm2_masked
            and cfg.arm2_probe_interval > 0
            and self._tier3_steps > 1
            and (self._tier3_steps % cfg.arm2_probe_interval == 0)
        )
        if is_arm2_probe:
            eligible = ALL_ARMS
            chosen = 2
            probe_triggered = True
            reason = "tier3_arm2_probe"
            self.arm2_probe_count += 1
        else:
            eligible = self._eligible_arms()
            chosen = self._select_best_eligible(eligible)
            probe_triggered = False
            if force_bandit_after_reversal:
                reason = "tier3_linucb_tier0_reversed"
            elif force_bandit_on_anomaly and not in_gray:
                reason = "tier3_linucb_latency_anomaly"
            else:
                reason = "tier3_linucb_gray_zone"

        sel_ms = float(time.perf_counter_ns() - ts0) * 1e-6
        dec = HybridDecisionResult(
            chosen_arm=int(chosen),
            decision_reason=reason,
            tier_used=3,
            used_bandit=True,
            bypassed_low_bins=False,
            probe_triggered=probe_triggered,
            arm2_masked=self._arm2_masked,
            eligible_arms=eligible,
            in_gray_zone=in_gray,
            collision_prob=float(feats["collision_prob"]),
            feat_extract_ms=total_feat_ms,
            select_ms=sel_ms,
            total_controller_ms=total_feat_ms + drift_check_ms + sel_ms,
            drift_detector_ran=drift_ran,
            drift_detected=drift_detected,
            strategy_relevant_drift=strategy_relevant,
            drift_reason=drift_reason,
            reevaluation_triggered=reeval,
            linucb_invoked_on_reeval=linucb_on_reeval,
            latency_anomaly_contributed=pending_lat_anom,
            drift_check_ms=drift_check_ms,
        )
        self._pending_decision = dec
        self._chunk_idx += 1
        return dec

    def select_for_chunk(self, chunk: np.ndarray) -> HybridDecisionResult:
        """Select a CUDA aggregation arm for ``chunk`` strictly causally."""
        arr = self._validate_chunk(chunk)
        cal = self.calibration
        cfg = self.config

        # Safe fallback for empty chunks (avoid corrupting rule threshold, bandit, or drift state)
        if arr.size == 0:
            t0 = time.perf_counter_ns()
            fallback_arm = (
                cal.bypass_default_arm if self._tier0_bypass_active else cal.rule_default_arm
            )
            tier = 0 if self._tier0_bypass_active else 2
            eligible = self._eligible_arms()
            drift_res: Optional[StrategyRelevanceDriftResult] = None
            drift_check_ms = 0.0
            pending_lat = self._consume_pending_latency_anomaly()
            if self.drift_detector is not None and not self._tier0_bypass_active:
                td0 = time.perf_counter_ns()
                drift_res = self.drift_detector.update(arr, is_probs=False)
                drift_check_ms = float(time.perf_counter_ns() - td0) * 1e-6
                self.drift_check_count += 1
            sel_ms = float(time.perf_counter_ns() - t0) * 1e-6
            dec = HybridDecisionResult(
                chosen_arm=fallback_arm,
                decision_reason="empty_chunk_fallback",
                tier_used=tier,
                used_bandit=False,
                bypassed_low_bins=self._tier0_bypass_active,
                probe_triggered=False,
                arm2_masked=self._arm2_masked,
                eligible_arms=eligible,
                in_gray_zone=False,
                collision_prob=None,
                feat_extract_ms=0.0,
                select_ms=sel_ms,
                total_controller_ms=sel_ms + drift_check_ms,
                drift_detector_ran=drift_res is not None,
                drift_detected=pending_lat,
                strategy_relevant_drift=pending_lat,
                drift_reason=(
                    "latency_anomaly_post_execution"
                    if pending_lat
                    else (drift_res.decision_reason if drift_res is not None else None)
                ),
                reevaluation_triggered=pending_lat,
                linucb_invoked_on_reeval=False,
                latency_anomaly_contributed=pending_lat,
                drift_check_ms=drift_check_ms,
            )
            self._pending_decision = dec
            self._chunk_idx += 1
            return dec

        if self._tier0_bypass_active:
            return self._tier0_step()

        step_seed = self._step_seed()

        # Phase 8.1 / 8.7 path when drift detector is disabled:
        # Fused single-pass sampling + C-checked bincount, reused lazily in Tier 3.
        if self.drift_detector is None:
            if extract_collision_prob_only is _P87_EXTRACT_COLL_ONLY:
                tf0 = time.perf_counter_ns()
                if extract_collision_and_histogram is _P87_EXTRACT_COLL_HIST:
                    coll, hist, sub_n = sample_collision_and_hist_fast(
                        arr,
                        num_bins=self.num_bins,
                        sample_size=cfg.sample_size,
                        rng_or_seed=step_seed,
                    )
                else:
                    coll, hist, sub_n = extract_collision_and_histogram(
                        arr,
                        num_bins=self.num_bins,
                        sample_size=cfg.sample_size,
                        rng_or_seed=step_seed,
                    )
                feat_ms = float(time.perf_counter_ns() - tf0) * 1e-6
                self.subsample_extract_count += 1

                def _extract_full_from_hist() -> Tuple[float, Dict[str, float]]:
                    tf1 = time.perf_counter_ns()
                    feats, curr_ent_bits = features_and_ent_from_histogram(
                        hist,
                        sub_n,
                        num_bins=self.num_bins,
                        collision_prob=coll,
                        inv_log2_bins=self._inv_log2_bins,
                        include_freq_variance=False,
                    )
                    if sub_n > 0:
                        if self._prev_hist is not None and self._prev_sub_n > 0:
                            feats["jsd_prev"] = fast_jensen_shannon_divergence(
                                self._prev_hist,
                                hist,
                                is_counts=True,
                                h_p_bits=self._prev_ent_bits,
                                h_q_bits=curr_ent_bits,
                                total_p=self._prev_sub_n,
                                total_q=sub_n,
                            )
                        self._prev_hist = hist
                        self._prev_ent_bits = curr_ent_bits
                        self._prev_sub_n = sub_n
                    return float(time.perf_counter_ns() - tf1) * 1e-6, feats

                return self._route_non_tier0(
                    coll=coll,
                    feat_ms=feat_ms,
                    get_full_feats_fn=_extract_full_from_hist,
                )

            tf0 = time.perf_counter_ns()
            coll = extract_collision_prob_only(
                arr,
                num_bins=self.num_bins,
                sample_size=cfg.sample_size,
                rng_or_seed=step_seed,
            )
            feat_ms = float(time.perf_counter_ns() - tf0) * 1e-6
            self.subsample_extract_count += 1

            def _extract_full() -> Tuple[float, Dict[str, float]]:
                tf1 = time.perf_counter_ns()
                out_buf = self._prob_buf_a if self._use_buf_a else self._prob_buf_b
                feats, probs = fast_extract_subsample_features(
                    arr,
                    num_bins=self.num_bins,
                    sample_size=cfg.sample_size,
                    rng_or_seed=step_seed,
                    prev_probs=self._prev_probs,
                    include_freq_variance=False,
                    inv_log2_bins=self._inv_log2_bins,
                    probs_out=out_buf,
                )
                self.subsample_extract_count += 1
                if float(probs.sum()) > 0.0:
                    self._prev_probs = probs
                    self._use_buf_a = not self._use_buf_a
                return float(time.perf_counter_ns() - tf1) * 1e-6, feats

            return self._route_non_tier0(
                coll=coll,
                feat_ms=feat_ms,
                get_full_feats_fn=_extract_full,
            )

        # Phase 8.3 / 8.7 integrated single-pass fused sampling + histogram + stats + drift check:
        tf0 = time.perf_counter_ns()
        if fast_extract_subsample_features is _P87_FAST_SUB:
            coll, norm_ent, mshare, curr_ent_bits, hist, curr_sub_n = sample_histogram_and_stats_fast(
                arr,
                num_bins=self.num_bins,
                sample_size=cfg.sample_size,
                rng_or_seed=step_seed,
                inv_log2_bins=self._inv_log2_bins,
            )
            feats_dict: Optional[Dict[str, float]] = None
        else:
            feats_dict, hist = fast_extract_subsample_features(
                arr,
                num_bins=self.num_bins,
                sample_size=cfg.sample_size,
                rng_or_seed=step_seed,
                prev_probs=None,
                include_freq_variance=False,
                inv_log2_bins=self._inv_log2_bins,
                probs_out=None,
                return_probs=False,
            )
            coll = float(feats_dict["collision_prob"])
            norm_ent = float(feats_dict["normalized_entropy"])
            mshare = float(feats_dict["max_bin_share"])
            curr_sub_n = min(arr.size, cfg.sample_size) if cfg.sample_size is not None else arr.size
            curr_ent_bits = norm_ent * self._log2_bins
        feat_ms = float(time.perf_counter_ns() - tf0) * 1e-6
        self.subsample_extract_count += 1

        td0 = time.perf_counter_ns()
        sig = ContentionSignature.from_metrics(
            collision_prob=coll,
            normalized_entropy=norm_ent,
            max_bin_share=mshare,
            log_eps=self.drift_detector.config.log_eps,
        )
        drift_res = self.drift_detector.update(
            None,
            is_probs=True,
            arm_id=None,
            observed_latency_ms=None,
            precomputed_signature=sig,
        )
        drift_check_ms = float(time.perf_counter_ns() - td0) * 1e-6
        self.drift_check_count += 1

        pending_lat = self._consume_pending_latency_anomaly()

        def _reuse_features_for_tier3() -> Tuple[float, Dict[str, float]]:
            tf1 = time.perf_counter_ns()
            jsd_val = (
                fast_jensen_shannon_divergence(
                    self._prev_hist,
                    hist,
                    is_counts=True,
                    h_p_bits=self._prev_ent_bits,
                    h_q_bits=curr_ent_bits,
                    total_p=self._prev_sub_n,
                    total_q=curr_sub_n,
                )
                if (self._prev_hist is not None and self._prev_sub_n > 0)
                else 0.0
            )
            if feats_dict is None:
                out_feats = {
                    "collision_prob": coll,
                    "normalized_entropy": norm_ent,
                    "max_bin_share": mshare,
                    "jsd_prev": jsd_val,
                }
            else:
                feats_dict["jsd_prev"] = jsd_val
                out_feats = feats_dict
            return float(time.perf_counter_ns() - tf1) * 1e-6, out_feats

        dec = self._route_non_tier0(
            coll=coll,
            feat_ms=feat_ms,
            get_full_feats_fn=_reuse_features_for_tier3,
            drift_res=drift_res,
            drift_check_ms=drift_check_ms,
            pending_lat_anom=pending_lat,
        )
        if curr_sub_n > 0:
            self._prev_hist = hist
            self._prev_ent_bits = curr_ent_bits
            self._prev_sub_n = curr_sub_n
        return dec

    def select_from_precomputed_features(self, rec: Dict[str, Any]) -> HybridDecisionResult:
        """Route a precomputed feature record through the hybrid cascade."""
        if self._tier0_bypass_active:
            return self._tier0_step()

        coll = float(rec["collision_prob"])
        norm_ent = float(rec.get("norm_entropy", rec.get("normalized_entropy", 0.0)))
        mshare = float(rec["max_bin_share"])
        jsd_prev = float(rec["jsd_prev"])

        drift_res: Optional[StrategyRelevanceDriftResult] = None
        drift_check_ms = 0.0
        pending_lat = self._consume_pending_latency_anomaly()
        if self.drift_detector is not None:
            td0 = time.perf_counter_ns()
            has_scalar_entropy = ("norm_entropy" in rec) or ("normalized_entropy" in rec)
            if has_scalar_entropy or "probs" not in rec or rec["probs"] is None:
                sig = ContentionSignature.from_metrics(
                    collision_prob=coll,
                    normalized_entropy=norm_ent,
                    max_bin_share=mshare,
                    log_eps=self.drift_detector.config.log_eps,
                )
                drift_res = self.drift_detector.update(
                    None,
                    is_probs=True,
                    arm_id=None,
                    observed_latency_ms=None,
                    precomputed_signature=sig,
                )
            else:
                p_vec = np.asarray(rec["probs"], dtype=np.float64)
                drift_res = self.drift_detector.update(
                    p_vec, is_probs=True, arm_id=None, observed_latency_ms=None
                )
            drift_check_ms = float(time.perf_counter_ns() - td0) * 1e-6
            self.drift_check_count += 1

        def _from_rec() -> Tuple[float, Dict[str, float]]:
            return 0.0, {
                "collision_prob": coll,
                "normalized_entropy": norm_ent,
                "max_bin_share": mshare,
                "jsd_prev": jsd_prev,
            }

        return self._route_non_tier0(
            coll=coll,
            feat_ms=0.0,
            get_full_feats_fn=_from_rec,
            drift_res=drift_res,
            drift_check_ms=drift_check_ms,
            pending_lat_anom=pending_lat,
        )

    def _update_ema(self, arm: int, kernel_ms: float) -> None:
        prev = self._arm_ema_ms[arm]
        a = self.config.ema_alpha
        self._arm_ema_ms[arm] = float(kernel_ms) if prev is None else (1.0 - a) * prev + a * float(kernel_ms)

    def _best_eligible_pre_update_ema(self) -> Optional[float]:
        vals = [self._arm_ema_ms[a] for a in (0, 1) if self._arm_ema_ms[a] is not None]
        if not vals:
            return None
        return float(min(vals))

    def observe_feedback(
        self,
        decision: HybridDecisionResult,
        kernel_ms: Optional[float],
        cpu_overhead_ms: float = 0.0,
    ) -> float:
        """Process post-execution latency feedback; update LinUCB and drift detector causally."""
        if kernel_ms is not None:
            if isinstance(kernel_ms, bool) or not isinstance(
                kernel_ms, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"kernel_ms must be numeric or None, got {type(kernel_ms).__name__}."
                )
            k_val: Optional[float] = float(kernel_ms)
            if not math.isfinite(k_val) or k_val < 0.0:
                raise ValueError(f"kernel_ms must be finite and >= 0.0, got {kernel_ms}.")
        else:
            k_val = None

        if isinstance(cpu_overhead_ms, bool) or not math.isfinite(cpu_overhead_ms) or cpu_overhead_ms < 0.0:
            raise ValueError(f"cpu_overhead_ms must be finite and >= 0.0, got {cpu_overhead_ms}.")
        if self._pending_decision is not decision:
            raise ValueError("observe_feedback must be called once with the most recent decision.")
        self._pending_decision = None

        cfg = self.config
        cal = self.calibration
        arm = int(decision.chosen_arm)
        best_eligible_before = self._best_eligible_pre_update_ema()

        # Submit causal post-execution latency feedback AT MOST ONCE per executed chunk.
        if self.drift_detector is not None and decision.decision_reason != "empty_chunk_fallback":
            collect_this_tier = decision.tier_used != 0 or cfg.collect_latency_in_tier0
            if collect_this_tier:
                lat_obs = self.drift_detector.observe_latency(
                    arm_id=arm,
                    observed_latency_ms=k_val,
                )
                self.latency_feedback_count += 1
                if lat_obs.anomaly_detected:
                    self._pending_latency_anomaly = True
                    self._pending_latency_obs = lat_obs
                    self.latency_anomaly_count += 1

        # Missing latency feedback safely returns without updating EMA or bandit stats.
        if k_val is None:
            return 0.0

        # Always track causal EMA for probed/executed arms unless empty fallback
        if decision.decision_reason != "empty_chunk_fallback":
            self._update_ema(arm, k_val)

        # Tier-0 probe reversibility evaluation (does NOT update LinUCB)
        if decision.decision_reason == "tier0_probe":
            default_ema = self._arm_ema_ms[cal.bypass_default_arm]
            if (
                default_ema is not None
                and k_val < default_ema - cfg.tier0_probe_revert_margin_ms
            ):
                self._tier0_revert_hits += 1
                if self._tier0_revert_hits >= cfg.tier0_probe_confirmations:
                    self._tier0_bypass_active = False
                    self._tier0_bypass_reversed = True
            else:
                self._tier0_revert_hits = 0
            return 0.0

        # Critical rule: NEVER update LinUCB when it was not invoked
        if not decision.used_bandit:
            return 0.0

        # Reversible Arm-2 unmasking logic (via Arm-2 probe win OR latency degradation)
        if self._arm2_masked:
            if decision.decision_reason == "tier3_arm2_probe":
                if (
                    best_eligible_before is not None
                    and k_val < best_eligible_before - cfg.arm2_unmask_margin_ms
                ):
                    self._arm2_unmask_hits += 1
                    if self._arm2_unmask_hits >= cfg.arm2_unmask_confirmations:
                        self.unmask_arm2()
                else:
                    self._arm2_unmask_hits = 0
            else:
                if (
                    best_eligible_before is not None
                    and k_val
                    > best_eligible_before * cfg.arm2_unmask_degradation_ratio + cfg.arm2_unmask_margin_ms
                ):
                    self._arm2_unmask_hits += 1
                    if self._arm2_unmask_hits >= cfg.arm2_unmask_confirmations:
                        self.unmask_arm2()
                else:
                    self._arm2_unmask_hits = 0

        t0 = time.perf_counter_ns()
        reward = self.reward_norm.compute_reward(
            kernel_ms=k_val,
            decision_overhead_ms=float(cpu_overhead_ms),
        )
        self.bandit.update(arm, reward, context=None)
        self.bandit_update_count += 1
        return float(time.perf_counter_ns() - t0) * 1e-6


def evaluate_hybrid_trace_stream(
    records: Sequence[Dict[str, Any]],
    num_bins: int,
    calibration: Optional[Seed1HybridCalibration] = None,
    config: Optional[HybridControllerConfig] = None,
    seed: int = 0,
    timing_mode: str = "median_only",
    repeat_lookup: Optional[Dict[Tuple[str, int, int, int, int], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Replay helper over pre-measured trace records with raw chunk emulation or feature records.

    Expects each record to contain ``kernel_medians`` and either raw ``chunk`` or
    precomputed ``collision_prob``, ``norm_entropy``, ``max_bin_share``, ``jsd_prev``.
    Used for leak-free trace parity and deterministic stream tests.
    """
    if timing_mode not in ("median_only", "repeat_sampled"):
        raise ValueError(f"Unsupported timing_mode {timing_mode!r}.")

    ctrl = HybridStrategyAwareController(
        num_bins=num_bins,
        calibration=calibration,
        config=config,
        seed=seed,
    )
    rng = np.random.default_rng(seed)

    chosen_arms = []
    executed_arms = []
    oracle_arms = []
    reasons = []
    used_bandits = []
    drift_ran = []
    drift_flags = []
    relevant_flags = []
    drift_reasons = []
    reeval_flags = []
    linucb_reeval_flags = []
    latency_anom_flags = []
    step_times_ms = []
    oracle_times_ms = []

    for rec in records:
        if timing_mode == "repeat_sampled" and repeat_lookup is not None:
            wl = str(rec["workload"])
            nb = int(rec["num_bins"])
            sd = int(rec["seed"])
            cid = int(rec["chunk_id"])
            k_arms = np.array(
                [float(rng.choice(repeat_lookup[(wl, nb, sd, cid, a)])) for a in ALL_ARMS]
            )
        else:
            k_arms = np.asarray(rec["kernel_medians"], dtype=np.float64)

        if "chunk" in rec:
            dec = ctrl.select_for_chunk(rec["chunk"])
        else:
            dec = ctrl.select_from_precomputed_features(rec)
        exec_arm = int(dec.executed_arm if dec.executed_arm is not None else dec.chosen_arm)
        ctrl.observe_feedback(dec, float(k_arms[exec_arm]))

        chosen_arms.append(dec.chosen_arm)
        executed_arms.append(exec_arm)
        oracle_arms.append(int(np.argmin(k_arms)))
        reasons.append(dec.decision_reason)
        used_bandits.append(dec.used_bandit)
        drift_ran.append(dec.drift_detector_ran)
        drift_flags.append(dec.drift_detected)
        relevant_flags.append(dec.strategy_relevant_drift)
        drift_reasons.append(dec.drift_reason)
        reeval_flags.append(dec.reevaluation_triggered)
        linucb_reeval_flags.append(dec.linucb_invoked_on_reeval)
        latency_anom_flags.append(dec.latency_anomaly_contributed)
        step_times_ms.append(float(k_arms[exec_arm]))
        oracle_times_ms.append(float(np.min(k_arms)))

    return {
        "chosen_arms": chosen_arms,
        "executed_arms": executed_arms,
        "oracle_arms": oracle_arms,
        "decision_reasons": reasons,
        "used_bandits": used_bandits,
        "drift_detector_ran": drift_ran,
        "drift_detected": drift_flags,
        "strategy_relevant_drift": relevant_flags,
        "drift_reasons": drift_reasons,
        "reevaluation_triggered": reeval_flags,
        "linucb_invoked_on_reeval": linucb_reeval_flags,
        "latency_anomaly_contributed": latency_anom_flags,
        "drift_count": sum(int(x) for x in drift_flags),
        "strategy_relevant_drift_count": sum(int(x) for x in relevant_flags),
        "cum_time_ms": float(np.sum(step_times_ms)),
        "oracle_total_ms": float(np.sum(oracle_times_ms)),
        "selection_accuracy_pct": 100.0 * float(np.mean([c == o for c, o in zip(chosen_arms, oracle_arms)])) if chosen_arms else 0.0,
        "controller": ctrl,
    }
