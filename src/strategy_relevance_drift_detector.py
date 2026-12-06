"""Phase 8.2 Strategy-Relevance-Aware Drift Detector.

Implements Mechanism B from ``PHASE7_3_HYBRID_CONTROLLER_DESIGN.md`` as a
standalone, permutation-invariant drift and latency-anomaly detector that
reuses Phase 6 sparse histogram/feature primitives without modifying any F1-F6
modules, Phase 6 modules, or the Phase 8.1 controller.

Key design properties:
  1. Permutation-invariant contention signature: ``collision_prob``,
     ``log10_collision_prob``, ``normalized_entropy``, and ``max_bin_share``.
     Reindexing/permuting bin labels leaves the signature invariant within
     floating-point tolerance (~1e-12), avoiding spurious triggers on workloads
     such as ``rotating_dynamic``.
  2. Strategy-relevance gating: separates general contention distribution
     shifts (``drift_detected``) from shifts that plausibly alter the preferred
     GPU aggregation arm (``strategy_relevant``), accounting for bin-regime
     bypass, calibrated collision cutoffs, and calibrated gray-zone entry/exit.
  3. Post-execution latency anomaly residual check: monitors per-arm kernel
     latency using causal EMA and rolling robust median/MAD statistics. Latency
     anomalies trigger reevaluation even when contention statistics stay
     stable, and are strictly feedback-driven (never zero-chunk predictive).
  4. Causal reference management: supports initial reference establishment,
     configurable EMA smoothing ``beta``, immediate reset on confirmed
     strategy-relevant transitions, and safe handling of empty/zero/malformed
     inputs without corrupting state.
"""

from __future__ import annotations

import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Sequence, Tuple, Union

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adaptive_controller import TunedSeed1Params
from src.config import NUM_BINS
from src.optimized_feature_extractor import (
    DEFAULT_SUBSAMPLE_SIZE,
    fast_extract_chunk_features,
    fast_extract_subsample_features,
)

DETECTOR_STATES: Tuple[str, ...] = (
    "UNINITIALIZED",
    "STABLE",
    "NON_RELEVANT_DRIFT",
    "RELEVANT_TRANSITION_RESET",
)

CONTENTION_ZONES: Tuple[str, ...] = (
    "tier0_low_bins",
    "confident_low",
    "gray_zone",
    "confident_high",
)

RngLike = Union[int, np.integer, np.random.Generator, np.random.SeedSequence, None]


@dataclass(frozen=True)
class Seed1ContentionCalibration:
    """Thresholds calibrated strictly from ``seed=1`` Tesla T4 data.

    Cleanly separated from ``StrategyRelevanceDriftConfig`` (experimental
    algorithmic defaults) to preserve calibration provenance and prevent
    test-seed leakage.

    Attributes:
        bypass_bins_cutoff: Bin count below which Arm 1 dominated ``seed=1``
            workloads (``12288`` for Tesla T4 across ``{256, 4096, 8192}``).
        rule_bins_cutoff: Calibrated bin threshold from
            ``replay_seed1_tuning_params.csv`` (``12288``).
        rule_coll_cutoff: Calibrated collision-probability threshold at
            ``12288`` bins (``0.0008303442597389249``).
        gray_zone_low: Lower boundary of the contextual uncertainty band
            around ``rule_coll_cutoff`` (``0.5 * rule_coll_cutoff``).
        gray_zone_high: Upper boundary of the contextual uncertainty band
            around ``rule_coll_cutoff`` (``2.0 * rule_coll_cutoff``).
    """

    # --- Seed-1 Calibrated Constants (experiments/results/processed/replay_seed1_tuning_params.csv) ---
    bypass_bins_cutoff: int = 12288
    rule_bins_cutoff: int = 12288
    rule_coll_cutoff: float = 0.0008303442597389249
    gray_zone_low: float = 0.5 * 0.0008303442597389249
    gray_zone_high: float = 2.0 * 0.0008303442597389249

    def __post_init__(self) -> None:
        if isinstance(self.bypass_bins_cutoff, bool) or self.bypass_bins_cutoff < 2:
            raise ValueError(f"bypass_bins_cutoff must be >= 2, got {self.bypass_bins_cutoff}.")
        if isinstance(self.rule_bins_cutoff, bool) or self.rule_bins_cutoff < 2:
            raise ValueError(f"rule_bins_cutoff must be >= 2, got {self.rule_bins_cutoff}.")
        if not (
            0.0 <= self.gray_zone_low <= self.rule_coll_cutoff <= self.gray_zone_high <= 1.0
        ):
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
    ) -> "Seed1ContentionCalibration":
        """Build contention calibration from frozen ``TunedSeed1Params``."""
        if not (0.0 <= gray_zone_low_mult <= 1.0 <= gray_zone_high_mult):
            raise ValueError(
                "Require 0.0 <= gray_zone_low_mult <= 1.0 <= gray_zone_high_mult."
            )
        b_cut = int(bypass_bins_cutoff) if bypass_bins_cutoff is not None else int(tuned.rule_bins_cutoff)
        c_cut = float(tuned.rule_coll_cutoff)
        return cls(
            bypass_bins_cutoff=b_cut,
            rule_bins_cutoff=int(tuned.rule_bins_cutoff),
            rule_coll_cutoff=c_cut,
            gray_zone_low=min(c_cut, max(0.0, c_cut * float(gray_zone_low_mult))),
            gray_zone_high=min(1.0, max(c_cut, c_cut * float(gray_zone_high_mult))),
        )


@dataclass(frozen=True)
class StrategyRelevanceDriftConfig:
    """Experimental parameters for strategy-relevance drift and anomaly gating.

    These defaults are algorithmic configuration choices (NOT held-out test-seed
    fits) chosen to separate stationary permutation variance from genuine
    contention transitions.

    Attributes:
        sample_size: Optional subsample size (e.g., ``16384``). ``None`` uses
            full chunks.
        beta: Exponential smoothing rate in ``(0, 1]`` for stationary reference
            signature updates: ``ref <- (1 - beta) * ref + beta * curr``.
        delta_log_coll_threshold: Minimum ``|log10(c_curr) - log10(c_ref)|``
            indicating a notable contention-scale shift.
        delta_entropy_threshold: Minimum ``|H_norm_curr - H_norm_ref|``
            indicating a notable entropy-concentration shift.
        boundary_log_coll_threshold: Smaller ``|delta_log10(c)|`` noise floor
            applied specifically when crossing a calibrated strategy/gray-zone
            boundary, filtering floating-point jitter right on thresholds.
        respect_low_bins_bypass: If ``True``, contention shifts when
            ``num_bins < calibration.bypass_bins_cutoff`` still record
            ``drift_detected=True`` but mark ``strategy_relevant=False`` unless
            a latency anomaly occurs.
        reset_on_relevant_drift: Reset contention reference to ``curr`` when
            ``strategy_relevant=True`` (recommended).
        reset_on_any_drift: Optional reset on non-relevant contention drift too
            (default ``False``, preserving EMA smoothing).
        log_eps: Positive floor inside ``log10(max(collision_prob, log_eps))``.
        enable_latency_anomaly: Enable optional per-arm latency anomaly gating.
        latency_ema_alpha: Causal EMA smoothing rate for normal arm latencies.
        latency_window_size: Rolling history length for robust median/MAD.
        min_latency_observations: Minimum normal observations per arm before
            latency anomaly checks become active.
        latency_kappa: Robust MAD multiplier (Gaussian-scaled ``1.4826 * MAD``).
        latency_min_relative_margin: Minimum fractional deviation above arm EMA
            required to treat a spike as anomalous when MAD is near zero.
        latency_min_abs_margin_ms: Minimum absolute ms margin above arm EMA.
        update_latency_on_anomaly: Whether anomalous latency readings are pushed
            into the baseline history/EMA (default ``False`` to avoid poisoning
            the baseline before switching).
    """

    # --- Experimental Defaults ---
    sample_size: Optional[int] = DEFAULT_SUBSAMPLE_SIZE
    beta: float = 0.2
    delta_log_coll_threshold: float = 0.20
    delta_entropy_threshold: float = 0.08
    boundary_log_coll_threshold: float = 0.05
    respect_low_bins_bypass: bool = True
    reset_on_relevant_drift: bool = True
    reset_on_any_drift: bool = False
    log_eps: float = 1e-12

    # --- Latency Anomaly Experimental Defaults ---
    enable_latency_anomaly: bool = True
    latency_ema_alpha: float = 0.2
    latency_window_size: int = 20
    min_latency_observations: int = 3
    latency_kappa: float = 4.0
    latency_min_relative_margin: float = 0.25
    latency_min_abs_margin_ms: float = 0.01
    update_latency_on_anomaly: bool = False

    def __post_init__(self) -> None:
        if self.sample_size is not None and (
            isinstance(self.sample_size, bool) or self.sample_size < 1
        ):
            raise ValueError(f"sample_size must be >= 1 or None, got {self.sample_size}.")
        if not (0.0 < self.beta <= 1.0) or not math.isfinite(self.beta):
            raise ValueError(f"beta must lie in (0, 1], got {self.beta}.")
        if self.delta_log_coll_threshold <= 0.0 or not math.isfinite(self.delta_log_coll_threshold):
            raise ValueError(
                f"delta_log_coll_threshold must be > 0, got {self.delta_log_coll_threshold}."
            )
        if self.delta_entropy_threshold <= 0.0 or not math.isfinite(self.delta_entropy_threshold):
            raise ValueError(
                f"delta_entropy_threshold must be > 0, got {self.delta_entropy_threshold}."
            )
        if self.boundary_log_coll_threshold < 0.0 or not math.isfinite(
            self.boundary_log_coll_threshold
        ):
            raise ValueError(
                f"boundary_log_coll_threshold must be >= 0, got {self.boundary_log_coll_threshold}."
            )
        if self.log_eps <= 0.0 or not math.isfinite(self.log_eps):
            raise ValueError(f"log_eps must be > 0, got {self.log_eps}.")
        if not (0.0 < self.latency_ema_alpha <= 1.0) or not math.isfinite(self.latency_ema_alpha):
            raise ValueError(f"latency_ema_alpha must lie in (0, 1], got {self.latency_ema_alpha}.")
        if self.latency_window_size < 1:
            raise ValueError(f"latency_window_size must be >= 1, got {self.latency_window_size}.")
        if self.min_latency_observations < 1:
            raise ValueError(
                f"min_latency_observations must be >= 1, got {self.min_latency_observations}."
            )
        if self.latency_kappa <= 0.0 or not math.isfinite(self.latency_kappa):
            raise ValueError(f"latency_kappa must be > 0, got {self.latency_kappa}.")
        if self.latency_min_relative_margin < 0.0 or not math.isfinite(
            self.latency_min_relative_margin
        ):
            raise ValueError(
                f"latency_min_relative_margin must be >= 0, got {self.latency_min_relative_margin}."
            )
        if self.latency_min_abs_margin_ms < 0.0 or not math.isfinite(
            self.latency_min_abs_margin_ms
        ):
            raise ValueError(
                f"latency_min_abs_margin_ms must be >= 0, got {self.latency_min_abs_margin_ms}."
            )


@dataclass(frozen=True)
class ContentionSignature:
    """Permutation-invariant contention summary for one chunk or reference state.

    All scalar metrics are symmetric over bin permutations (up to IEEE-754
    floating-point summation rounding).
    """

    collision_prob: float
    log10_collision_prob: float
    normalized_entropy: float
    max_bin_share: float

    @classmethod
    def zero(cls, log_eps: float = 1e-12) -> "ContentionSignature":
        return cls(
            collision_prob=0.0,
            log10_collision_prob=math.log10(log_eps),
            normalized_entropy=0.0,
            max_bin_share=0.0,
        )

    @classmethod
    def from_metrics(
        cls,
        collision_prob: float,
        normalized_entropy: float,
        max_bin_share: float,
        log_eps: float = 1e-12,
    ) -> "ContentionSignature":
        coll = float(min(1.0, max(0.0, collision_prob)))
        ent = float(min(1.0, max(0.0, normalized_entropy)))
        mshare = float(min(1.0, max(0.0, max_bin_share)))
        return cls(
            collision_prob=coll,
            log10_collision_prob=math.log10(max(coll, log_eps)),
            normalized_entropy=ent,
            max_bin_share=mshare,
        )


@dataclass(frozen=True)
class LatencyAnomalyObservation:
    """Explainable result from checking/updating causal per-arm latency stats."""

    anomaly_detected: bool
    reason: str
    arm_id: Optional[int]
    observed_latency_ms: Optional[float]
    ema_latency_ms: Optional[float]
    mad_latency_ms: Optional[float]
    residual_ms: Optional[float]
    threshold_ms: Optional[float]
    history_count: int


@dataclass(frozen=True)
class StrategyRelevanceDriftResult:
    """Explainable decision record returned by ``StrategyRelevanceDriftDetector.update``."""

    drift_detected: bool
    strategy_relevant: bool
    decision_reason: str
    current_signature: ContentionSignature
    reference_signature: Optional[ContentionSignature]
    delta_log_collision_prob: float
    delta_normalized_entropy: float
    delta_collision_prob: float
    delta_max_bin_share: float
    latency_anomaly: bool
    state_before: str
    state_after: str
    contention_shift_detected: bool
    boundary_crossed: bool
    zone_before: Optional[str]
    zone_after: Optional[str]
    latency_observation: Optional[LatencyAnomalyObservation]
    step_index: int


def _exact_median_sorted(sorted_vals: list[float]) -> float:
    """Exact deterministic median for a pre-sorted non-empty list of floats."""
    n = len(sorted_vals)
    mid = n >> 1
    if n & 1:
        return float(sorted_vals[mid])
    return 0.5 * (float(sorted_vals[mid - 1]) + float(sorted_vals[mid]))


def compute_rolling_median_mad(values: Sequence[float]) -> Tuple[float, float]:
    """Compute exact median and raw MAD over a small bounded window without NumPy overhead."""
    if not values:
        raise ValueError("values cannot be empty.")
    s_vals = sorted(float(v) for v in values)
    for v in s_vals:
        if not math.isfinite(v):
            raise ValueError(f"values must be finite, got {v}.")
    med = _exact_median_sorted(s_vals)
    mad_raw = _exact_median_sorted(sorted(abs(v - med) for v in s_vals))
    return med, mad_raw


def validate_contention_signature(
    signature: ContentionSignature,
    num_bins: Optional[int] = None,
    log_eps: float = 1e-12,
) -> Tuple[ContentionSignature, bool]:
    """Validate an externally supplied ``ContentionSignature`` in O(1) without scanning bins.

    Returns ``(validated_signature, is_valid_non_zero)``. Zero signatures return
    ``(signature, False)`` safely; non-finite, out-of-range, or mathematically
    inconsistent signatures raise ``ValueError``.
    """
    if not isinstance(signature, ContentionSignature):
        raise ValueError(
            f"Expected ContentionSignature, got {type(signature).__name__}."
        )
    coll = signature.collision_prob
    log_coll = signature.log10_collision_prob
    ent = signature.normalized_entropy
    mshare = signature.max_bin_share

    for name, val in (
        ("collision_prob", coll),
        ("log10_collision_prob", log_coll),
        ("normalized_entropy", ent),
        ("max_bin_share", mshare),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be numeric, got {type(val).__name__}.")
        if not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite, got {val}.")

    coll_f = float(coll)
    log_coll_f = float(log_coll)
    ent_f = float(ent)
    mshare_f = float(mshare)

    if coll_f == 0.0 and ent_f == 0.0 and mshare_f == 0.0:
        expected_zero_log = math.log10(log_eps)
        if abs(log_coll_f - expected_zero_log) > 1e-6:
            raise ValueError(
                f"Zero ContentionSignature has inconsistent log10_collision_prob={log_coll_f}."
            )
        return signature, False

    if not (0.0 < coll_f <= 1.0 + 1e-12):
        raise ValueError(f"collision_prob out of valid range (0, 1]: {coll_f}.")
    if not (0.0 <= ent_f <= 1.0 + 1e-12):
        raise ValueError(f"normalized_entropy out of valid range [0, 1]: {ent_f}.")
    if not (0.0 < mshare_f <= 1.0 + 1e-12):
        raise ValueError(f"max_bin_share out of valid range (0, 1]: {mshare_f}.")

    # Single-bin vs multi-bin boundary & tight collision bounds for a probability simplex:
    #   m^2 <= sum(p^2) <= m^2 + (1 - m) * min(m, 1 - m) <= m
    rem_mass = max(0.0, 1.0 - min(1.0, mshare_f))
    upper_coll = mshare_f * mshare_f + rem_mass * min(mshare_f, rem_mass)
    if (mshare_f * mshare_f) > coll_f + 1e-9 or coll_f > upper_coll + 1e-9:
        raise ValueError(
            f"Inconsistent contention bounds: max_bin_share={mshare_f}, collision_prob={coll_f}."
        )
    if mshare_f < 1.0 - 1e-9 and ent_f <= 0.0:
        raise ValueError(
            f"normalized_entropy cannot be 0.0 when max_bin_share={mshare_f} < 1.0."
        )
    if (mshare_f >= 1.0 - 1e-9 or coll_f >= 1.0 - 1e-9) and ent_f > 1e-6:
        raise ValueError(
            f"normalized_entropy must be ~0.0 for single-bin concentration, got {ent_f}."
        )

    # Known num_bins simplex, Rényi-2 lower bound (-log2(coll) <= H), and concave H_max(m, B).
    if num_bins is not None:
        if isinstance(num_bins, bool) or int(num_bins) < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
        inv_b = 1.0 / float(num_bins)
        if coll_f < inv_b - 1e-9 or mshare_f < inv_b - 1e-9:
            raise ValueError(
                f"Contention metrics ({coll_f}, {mshare_f}) cannot be below 1/num_bins ({inv_b})."
            )
        log2_b = math.log2(float(num_bins))
        ent_bits = ent_f * log2_b
        renyi2_bits = -math.log2(min(1.0, coll_f))
        if ent_bits + 1e-7 < renyi2_bits:
            raise ValueError(
                f"normalized_entropy ({ent_f}) below Rényi-2 lower bound for collision_prob={coll_f}."
            )
        if 0.0 < mshare_f < 1.0 - 1e-12:
            h_max_bits = -mshare_f * math.log2(mshare_f) - rem_mass * math.log2(
                rem_mass / float(num_bins - 1)
            )
            if ent_bits > h_max_bits + 1e-7:
                raise ValueError(
                    f"normalized_entropy ({ent_f}) exceeds maximum possible for max_bin_share={mshare_f}."
                )

    expected_log = math.log10(max(min(1.0, coll_f), log_eps))
    if abs(log_coll_f - expected_log) > 1e-6:
        raise ValueError(
            f"Inconsistent log10_collision_prob={log_coll_f} for collision_prob={coll_f}."
        )
    return ContentionSignature.from_metrics(coll_f, ent_f, mshare_f, log_eps=log_eps), True


def compute_contention_signature_from_probs(
    probs: np.ndarray,
    num_bins: Optional[int] = None,
    log_eps: float = 1e-12,
) -> Tuple[ContentionSignature, bool]:
    """Compute a permutation-invariant ``ContentionSignature`` from a probability vector.

    Returns ``(signature, is_valid_non_zero)``. An all-zero probability vector
    safely returns ``(ContentionSignature.zero(log_eps), False)``; negative or
    non-finite values raise ``ValueError``.
    """
    p_arr = np.asarray(probs, dtype=np.float64)
    if p_arr.ndim != 1:
        raise ValueError(f"Expected 1D probability vector, got shape {p_arr.shape}.")
    eff_bins = int(num_bins) if num_bins is not None else int(p_arr.size)
    if eff_bins < 2 or p_arr.size != eff_bins:
        raise ValueError(
            f"Probability vector length ({p_arr.size}) must match num_bins ({eff_bins}) >= 2."
        )
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("Probability vector contains NaN or Inf values.")
    if np.any(p_arr < 0.0):
        raise ValueError("Probability vector cannot contain negative entries.")

    total = float(p_arr.sum())
    if total <= 0.0:
        return ContentionSignature.zero(log_eps=log_eps), False

    # Use strictly nonzero support; sort ascending so floating-point reductions
    # remain stable under arbitrary bin-label permutations.
    nz_vals = p_arr[p_arr > 0.0]
    p_nz = np.sort(nz_vals / total)
    coll = float(np.dot(p_nz, p_nz))
    max_share = float(p_nz[-1])
    entropy = float(-np.dot(p_nz, np.log2(p_nz)))
    norm_ent = float(entropy / math.log2(float(eff_bins)))
    return ContentionSignature.from_metrics(coll, norm_ent, max_share, log_eps=log_eps), True


def compute_contention_signature(
    values: np.ndarray,
    num_bins: int = NUM_BINS,
    sample_size: Optional[int] = None,
    rng_or_seed: RngLike = None,
    is_probs: bool = False,
    log_eps: float = 1e-12,
) -> Tuple[ContentionSignature, bool]:
    """Compute ``ContentionSignature`` from raw bin indices or a probability vector.

    Reuses Phase 6 sparse histogram extraction when raw bin indices are passed,
    and ensures empty arrays / zero-sum probabilities fail safely without NaNs.
    """
    if isinstance(num_bins, bool) or num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
    if values is None:
        raise ValueError("values cannot be None.")

    if is_probs:
        return compute_contention_signature_from_probs(
            values, num_bins=num_bins, log_eps=log_eps
        )

    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        return ContentionSignature.zero(log_eps=log_eps), False
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Expected integer dtype for bin indices, got {arr.dtype}.")

    if sample_size is not None and arr.size > sample_size:
        feats, probs = fast_extract_subsample_features(
            arr,
            num_bins=num_bins,
            sample_size=sample_size,
            rng_or_seed=rng_or_seed,
            prev_probs=None,
            include_freq_variance=False,
        )
    else:
        feats, probs = fast_extract_chunk_features(
            arr,
            num_bins=num_bins,
            prev_probs=None,
            include_freq_variance=False,
        )

    if float(probs.sum()) <= 0.0:
        return ContentionSignature.zero(log_eps=log_eps), False
    return ContentionSignature.from_metrics(
        collision_prob=feats["collision_prob"],
        normalized_entropy=feats["normalized_entropy"],
        max_bin_share=feats["max_bin_share"],
        log_eps=log_eps,
    ), True


class _ArmLatencyState:
    """Causal per-arm EMA and rolling median/MAD tracker."""

    def __init__(self, window_size: int) -> None:
        self.history: Deque[float] = deque(maxlen=window_size)
        self.ema_ms: Optional[float] = None
        self.count: int = 0


class StrategyRelevanceDriftDetector:
    """Standalone permutation-invariant strategy-relevance drift detector."""

    def __init__(
        self,
        num_bins: int = NUM_BINS,
        calibration: Optional[Seed1ContentionCalibration] = None,
        config: Optional[StrategyRelevanceDriftConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        if isinstance(num_bins, bool) or num_bins < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
        if seed is not None and isinstance(seed, bool):
            raise ValueError(f"seed must be int or None, got {seed}.")

        self.num_bins: int = int(num_bins)
        self.calibration: Seed1ContentionCalibration = (
            calibration if calibration is not None else Seed1ContentionCalibration()
        )
        self.config: StrategyRelevanceDriftConfig = (
            config if config is not None else StrategyRelevanceDriftConfig()
        )
        self.seed: Optional[int] = int(seed) if seed is not None else None

        self._unseeded_rng: Optional[np.random.Generator] = (
            np.random.default_rng() if self.seed is None else None
        )
        self._ref_signature: Optional[ContentionSignature] = None
        self._state: str = "UNINITIALIZED"
        self._step_idx: int = 0
        self._arm_latency: Dict[int, _ArmLatencyState] = {}

    def reset(self) -> None:
        """Reset all reference signatures, arm latency trackers, and counters deterministically."""
        self._ref_signature = None
        self._state = "UNINITIALIZED"
        self._step_idx = 0
        self._arm_latency.clear()
        self._unseeded_rng = np.random.default_rng() if self.seed is None else None

    def reset_reference(self) -> None:
        """Reset only the contention reference signature while retaining arm latency baselines."""
        self._ref_signature = None
        self._state = "UNINITIALIZED"

    def reset_arm_latency(self, arm_id: Optional[int] = None) -> None:
        """Clear causal latency statistics for one arm (or all arms if ``arm_id is None``)."""
        if arm_id is None:
            self._arm_latency.clear()
        else:
            self._arm_latency.pop(int(arm_id), None)

    @property
    def state(self) -> str:
        return self._state

    @property
    def reference_signature(self) -> Optional[ContentionSignature]:
        return self._ref_signature

    @property
    def step_index(self) -> int:
        return self._step_idx

    def classify_zone(self, collision_prob: float) -> str:
        """Map ``(num_bins, collision_prob)`` to its calibrated contention zone."""
        if (
            self.config.respect_low_bins_bypass
            and self.num_bins < self.calibration.bypass_bins_cutoff
        ):
            return "tier0_low_bins"
        if collision_prob < self.calibration.gray_zone_low:
            return "confident_low"
        if collision_prob > self.calibration.gray_zone_high:
            return "confident_high"
        return "gray_zone"

    def _preferred_rule_side(self, collision_prob: float) -> str:
        if (
            self.config.respect_low_bins_bypass
            and self.num_bins < self.calibration.bypass_bins_cutoff
        ):
            return "low_bins_arm1"
        return "low" if collision_prob < self.calibration.rule_coll_cutoff else "high"

    def _validate_latency(
        self,
        arm_id: Optional[int],
        observed_latency_ms: Optional[float],
    ) -> Tuple[Optional[int], Optional[float], str]:
        if observed_latency_ms is None:
            return arm_id, None, "missing_latency_feedback"
        if isinstance(observed_latency_ms, bool) or not isinstance(
            observed_latency_ms, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"observed_latency_ms must be numeric or None, got {type(observed_latency_ms).__name__}."
            )
        lat = float(observed_latency_ms)
        if not math.isfinite(lat) or lat < 0.0:
            raise ValueError(
                f"observed_latency_ms must be finite and >= 0, got {observed_latency_ms}."
            )
        if lat == 0.0:
            return arm_id, 0.0, "zero_latency_ignored"
        if arm_id is None:
            raise ValueError("arm_id must be provided when observed_latency_ms > 0.")
        if isinstance(arm_id, bool) or not isinstance(arm_id, (int, np.integer)):
            raise ValueError(f"arm_id must be an integer, got {type(arm_id).__name__}.")
        return int(arm_id), lat, "ok"

    def observe_latency(
        self,
        arm_id: Optional[int],
        observed_latency_ms: Optional[float],
    ) -> LatencyAnomalyObservation:
        """Evaluate causal latency residual and update per-arm statistics safely.

        Latency anomalies can only be observed after kernel execution feedback;
        missing (``None``), zero (``0.0``), and insufficient-history samples never
        trigger false positives or divide-by-zero errors.
        """
        if not self.config.enable_latency_anomaly:
            return LatencyAnomalyObservation(
                anomaly_detected=False,
                reason="latency_anomaly_disabled",
                arm_id=arm_id,
                observed_latency_ms=observed_latency_ms,
                ema_latency_ms=None,
                mad_latency_ms=None,
                residual_ms=None,
                threshold_ms=None,
                history_count=0,
            )

        clean_arm, clean_lat, val_status = self._validate_latency(arm_id, observed_latency_ms)
        if clean_lat is None or val_status == "zero_latency_ignored":
            hist_cnt = (
                self._arm_latency[clean_arm].count
                if clean_arm is not None and clean_arm in self._arm_latency
                else 0
            )
            ema_cur = (
                self._arm_latency[clean_arm].ema_ms
                if clean_arm is not None and clean_arm in self._arm_latency
                else None
            )
            return LatencyAnomalyObservation(
                anomaly_detected=False,
                reason=val_status,
                arm_id=clean_arm,
                observed_latency_ms=clean_lat,
                ema_latency_ms=ema_cur,
                mad_latency_ms=None,
                residual_ms=None,
                threshold_ms=None,
                history_count=hist_cnt,
            )

        assert clean_arm is not None
        tracker = self._arm_latency.get(clean_arm)
        if tracker is None:
            tracker = _ArmLatencyState(window_size=self.config.latency_window_size)
            self._arm_latency[clean_arm] = tracker

        # Evaluate strictly against PRIOR baseline before updating (causal).
        if tracker.count < self.config.min_latency_observations or tracker.ema_ms is None:
            self._append_latency_sample(tracker, clean_lat)
            return LatencyAnomalyObservation(
                anomaly_detected=False,
                reason="insufficient_latency_history",
                arm_id=clean_arm,
                observed_latency_ms=clean_lat,
                ema_latency_ms=tracker.ema_ms,
                mad_latency_ms=None,
                residual_ms=None,
                threshold_ms=None,
                history_count=tracker.count,
            )

        med, mad_raw = compute_rolling_median_mad(tracker.history)
        # Gaussian-consistency scale 1.4826 * MAD, floored against zero-variance collapse.
        robust_band = self.config.latency_kappa * (1.4826 * mad_raw)
        rel_floor = self.config.latency_min_relative_margin * tracker.ema_ms
        threshold_ms = max(robust_band, rel_floor, self.config.latency_min_abs_margin_ms)

        prior_ema = float(tracker.ema_ms)
        residual_ms = clean_lat - prior_ema
        # Flag upward performance degradation or severe deviation beyond robust band.
        anomaly = abs(residual_ms) > threshold_ms

        if not anomaly or self.config.update_latency_on_anomaly:
            self._append_latency_sample(tracker, clean_lat)

        return LatencyAnomalyObservation(
            anomaly_detected=bool(anomaly),
            reason="latency_anomaly_detected" if anomaly else "latency_nominal",
            arm_id=clean_arm,
            observed_latency_ms=clean_lat,
            ema_latency_ms=prior_ema,
            mad_latency_ms=mad_raw,
            residual_ms=residual_ms,
            threshold_ms=threshold_ms,
            history_count=tracker.count,
        )

    def _append_latency_sample(self, tracker: _ArmLatencyState, latency_ms: float) -> None:
        alpha = self.config.latency_ema_alpha
        if tracker.ema_ms is None:
            tracker.ema_ms = latency_ms
        else:
            tracker.ema_ms = (1.0 - alpha) * tracker.ema_ms + alpha * latency_ms
        tracker.history.append(latency_ms)
        tracker.count += 1

    def _smooth_reference(
        self, ref: ContentionSignature, curr: ContentionSignature
    ) -> ContentionSignature:
        b = self.config.beta
        one_minus_b = 1.0 - b
        return ContentionSignature.from_metrics(
            collision_prob=one_minus_b * ref.collision_prob + b * curr.collision_prob,
            normalized_entropy=one_minus_b * ref.normalized_entropy + b * curr.normalized_entropy,
            max_bin_share=one_minus_b * ref.max_bin_share + b * curr.max_bin_share,
            log_eps=self.config.log_eps,
        )

    def update_from_signature(
        self,
        signature: ContentionSignature,
        arm_id: Optional[int] = None,
        observed_latency_ms: Optional[float] = None,
    ) -> StrategyRelevanceDriftResult:
        """Convenience wrapper delegating an already-computed ``ContentionSignature`` to ``update``."""
        return self.update(
            values=None,
            is_probs=True,
            arm_id=arm_id,
            observed_latency_ms=observed_latency_ms,
            precomputed_signature=signature,
        )

    def update(
        self,
        values: Optional[np.ndarray] = None,
        is_probs: bool = False,
        arm_id: Optional[int] = None,
        observed_latency_ms: Optional[float] = None,
        precomputed_signature: Optional[ContentionSignature] = None,
    ) -> StrategyRelevanceDriftResult:
        """Analyze one chunk (or validated ``precomputed_signature``) and optional latency feedback."""
        state_before = self._state
        ref_before = self._ref_signature

        if precomputed_signature is not None:
            curr_sig, is_valid = validate_contention_signature(
                precomputed_signature,
                num_bins=self.num_bins,
                log_eps=self.config.log_eps,
            )
        else:
            if values is None:
                raise ValueError("values cannot be None when precomputed_signature is not supplied.")
            # Validate & compute permutation-invariant contention signature FIRST so any
            # malformed array/dtype/value fails atomically without mutating state.
            step_rng: RngLike = (
                np.random.SeedSequence([int(self.seed), self._step_idx])
                if self.seed is not None
                else self._unseeded_rng
            )
            curr_sig, is_valid = compute_contention_signature(
                values,
                num_bins=self.num_bins,
                sample_size=self.config.sample_size,
                rng_or_seed=step_rng,
                is_probs=is_probs,
                log_eps=self.config.log_eps,
            )

        return self._evaluate_signature(
            curr_sig=curr_sig,
            is_valid=is_valid,
            state_before=state_before,
            ref_before=ref_before,
            arm_id=arm_id,
            observed_latency_ms=observed_latency_ms,
        )

    def _evaluate_signature(
        self,
        *,
        curr_sig: ContentionSignature,
        is_valid: bool,
        state_before: str,
        ref_before: Optional[ContentionSignature],
        arm_id: Optional[int],
        observed_latency_ms: Optional[float],
    ) -> StrategyRelevanceDriftResult:
        # Validate latency args upfront so malformed latency fails atomically
        # without updating contention state or consuming valid history.
        if self.config.enable_latency_anomaly or observed_latency_ms is not None:
            self._validate_latency(arm_id=arm_id, observed_latency_ms=observed_latency_ms)

        if not is_valid:
            # Empty array or zero-sum probs: preserve reference & latency state cleanly.
            step_idx = self._step_idx
            self._step_idx += 1
            return StrategyRelevanceDriftResult(
                drift_detected=False,
                strategy_relevant=False,
                decision_reason="empty_or_zero_input",
                current_signature=curr_sig,
                reference_signature=ref_before,
                delta_log_collision_prob=0.0,
                delta_normalized_entropy=0.0,
                delta_collision_prob=0.0,
                delta_max_bin_share=0.0,
                latency_anomaly=False,
                state_before=state_before,
                state_after=self._state,
                contention_shift_detected=False,
                boundary_crossed=False,
                zone_before=self.classify_zone(ref_before.collision_prob) if ref_before else None,
                zone_after=None,
                latency_observation=None,
                step_index=step_idx,
            )

        lat_obs = (
            self.observe_latency(arm_id=arm_id, observed_latency_ms=observed_latency_ms)
            if (observed_latency_ms is not None or self.config.enable_latency_anomaly)
            else None
        )

        lat_anomaly = bool(lat_obs.anomaly_detected) if lat_obs is not None else False
        zone_after = self.classify_zone(curr_sig.collision_prob)

        if ref_before is None:
            self._ref_signature = curr_sig
            self._state = "RELEVANT_TRANSITION_RESET" if lat_anomaly else "STABLE"
            self._step_idx += 1
            return StrategyRelevanceDriftResult(
                drift_detected=lat_anomaly,
                strategy_relevant=lat_anomaly,
                decision_reason=(
                    "latency_anomaly_on_init" if lat_anomaly else "initial_reference_established"
                ),
                current_signature=curr_sig,
                reference_signature=curr_sig,
                delta_log_collision_prob=0.0,
                delta_normalized_entropy=0.0,
                delta_collision_prob=0.0,
                delta_max_bin_share=0.0,
                latency_anomaly=lat_anomaly,
                state_before=state_before,
                state_after=self._state,
                contention_shift_detected=False,
                boundary_crossed=False,
                zone_before=None,
                zone_after=zone_after,
                latency_observation=lat_obs,
                step_index=self._step_idx - 1,
            )

        d_log_coll = curr_sig.log10_collision_prob - ref_before.log10_collision_prob
        d_ent = curr_sig.normalized_entropy - ref_before.normalized_entropy
        d_coll = curr_sig.collision_prob - ref_before.collision_prob
        d_max = curr_sig.max_bin_share - ref_before.max_bin_share

        abs_d_log = abs(d_log_coll)
        abs_d_ent = abs(d_ent)

        zone_before = self.classify_zone(ref_before.collision_prob)
        side_before = self._preferred_rule_side(ref_before.collision_prob)
        side_after = self._preferred_rule_side(curr_sig.collision_prob)

        in_same_gray_zone = zone_before == "gray_zone" and zone_after == "gray_zone"
        boundary_crossed = (zone_before != zone_after) or (
            not in_same_gray_zone and side_before != side_after
        )
        mag_shift = (abs_d_log > self.config.delta_log_coll_threshold) or (
            abs_d_ent > self.config.delta_entropy_threshold
        )
        boundary_shift = boundary_crossed and (
            mag_shift or abs_d_log > self.config.boundary_log_coll_threshold
        )
        contention_shift = bool(mag_shift or boundary_shift)

        # Low-bin bypass check: statistical contention shifts below bypass_bins_cutoff
        # still set drift_detected=True, but strategy_relevant=False unless latency anomaly.
        in_low_bins_bypass = (
            self.config.respect_low_bins_bypass
            and self.num_bins < self.calibration.bypass_bins_cutoff
        )
        contention_relevant = bool(contention_shift and boundary_crossed and not in_low_bins_bypass)

        drift_detected = bool(contention_shift or lat_anomaly)
        strategy_relevant = bool(contention_relevant or lat_anomaly)

        decision_reason = self._format_reason(
            contention_shift=contention_shift,
            contention_relevant=contention_relevant,
            lat_anomaly=lat_anomaly,
            in_low_bins_bypass=in_low_bins_bypass,
            zone_before=zone_before,
            zone_after=zone_after,
            side_before=side_before,
            side_after=side_after,
        )

        # Reference update & deterministic state transition AFTER decision.
        if strategy_relevant and self.config.reset_on_relevant_drift:
            self._ref_signature = curr_sig
            self._state = "RELEVANT_TRANSITION_RESET"
        elif drift_detected and self.config.reset_on_any_drift:
            self._ref_signature = curr_sig
            self._state = "NON_RELEVANT_DRIFT" if not strategy_relevant else "RELEVANT_TRANSITION_RESET"
        elif drift_detected and not strategy_relevant:
            self._ref_signature = self._smooth_reference(ref_before, curr_sig)
            self._state = "NON_RELEVANT_DRIFT"
        elif strategy_relevant:
            # reset_on_relevant_drift=False case: smooth reference toward new regime
            self._ref_signature = self._smooth_reference(ref_before, curr_sig)
            self._state = "RELEVANT_TRANSITION_RESET"
        else:
            self._ref_signature = self._smooth_reference(ref_before, curr_sig)
            self._state = "STABLE"

        step_idx = self._step_idx
        self._step_idx += 1

        return StrategyRelevanceDriftResult(
            drift_detected=drift_detected,
            strategy_relevant=strategy_relevant,
            decision_reason=decision_reason,
            current_signature=curr_sig,
            reference_signature=ref_before,
            delta_log_collision_prob=d_log_coll,
            delta_normalized_entropy=d_ent,
            delta_collision_prob=d_coll,
            delta_max_bin_share=d_max,
            latency_anomaly=lat_anomaly,
            state_before=state_before,
            state_after=self._state,
            contention_shift_detected=contention_shift,
            boundary_crossed=boundary_crossed,
            zone_before=zone_before,
            zone_after=zone_after,
            latency_observation=lat_obs,
            step_index=step_idx,
        )

    @staticmethod
    def _format_reason(
        *,
        contention_shift: bool,
        contention_relevant: bool,
        lat_anomaly: bool,
        in_low_bins_bypass: bool,
        zone_before: str,
        zone_after: str,
        side_before: str,
        side_after: str,
    ) -> str:
        if contention_relevant and lat_anomaly:
            return "strategy_relevant_contention_and_latency_anomaly"
        if lat_anomaly and not contention_shift:
            return "latency_anomaly_stable_contention"
        if lat_anomaly:
            return "latency_anomaly_with_non_relevant_contention_shift"
        if contention_relevant:
            if zone_before != "gray_zone" and zone_after == "gray_zone":
                return "strategy_relevant_gray_zone_entered"
            if zone_before == "gray_zone" and zone_after != "gray_zone":
                return "strategy_relevant_gray_zone_exited"
            if side_before != side_after:
                return "strategy_relevant_cutoff_crossed"
            return "strategy_relevant_zone_transition"
        if contention_shift:
            if in_low_bins_bypass:
                return "contention_drift_low_bins_bypass"
            return "contention_drift_strategy_invariant"
        return "stationary"
