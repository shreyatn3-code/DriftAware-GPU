"""Jensen-Shannon Divergence (JSD) drift detector for sequential data chunks.

Note on threshold calibration:
    Consecutive-chunk JSD under a stationary distribution exhibits finite-sample
    bias/variance that scales inversely with sample size (or chunk size) and
    increases with ``num_bins``. Consequently, the drift threshold depends on
    ``chunk_elements``, ``num_bins``, and ``sample_size``, and must be calibrated
    on tuning workloads (e.g. ``seed=1``) via ``calibrate_jsd_threshold``.
"""

from __future__ import annotations

import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import NUM_BINS
from src.feature_extractor import DEFAULT_SUBSAMPLE_SIZE, extract_subsample_features
from src.validate_data import (
    compute_histogram,
    compute_probabilities,
    jensen_shannon_divergence,
)

# Full-chunk threshold calibrated on seed=1 scheduled_dynamic (chunk_elements=2**20,
# num_chunks=40, num_bins=256): midpoint of max_stationary (0.000104) and
# min_transition (0.181827).
FULL_CHUNK_JSD_THRESHOLD: float = 0.090965
DEFAULT_JSD_THRESHOLD: float = FULL_CHUNK_JSD_THRESHOLD

# Subsample thresholds calibrated strictly on seed=1 scheduled_dynamic
# (chunk_elements=2**20, num_chunks=40, num_bins=256): midpoint of max_stationary
# and min_transition at each sample size.
SUBSAMPLE_JSD_THRESHOLDS: Dict[int, float] = {
    2**12: 0.120639,
    2**14: 0.097082,
    2**16: 0.093538,
}
DEFAULT_SUBSAMPLE_JSD_THRESHOLD: float = SUBSAMPLE_JSD_THRESHOLDS[DEFAULT_SUBSAMPLE_SIZE]


@dataclass(frozen=True)
class DriftResult:
    """Output returned by ``JSDDriftDetector.update`` for one chunk."""

    drift_flag: bool
    score: float
    jsd_prev: float
    jsd_ref: float
    threshold: float


class JSDDriftDetector:
    """Detect distribution drift using base-2 JSD against previous chunk and reference window.

    When drift is detected and ``reset_on_drift=True``, the reference window is
    reset to the newly observed chunk distribution so subsequent stationary chunks
    in the new regime do not trigger repeated false positives.

    Args:
        num_bins: Histogram bin count.
        threshold: JSD trigger threshold in ``[0, 1]``. Depends on ``chunk_elements``,
            ``num_bins``, and ``sample_size`` (if subsampling).
        ref_window_size: Maximum number of stationary chunks averaged into reference.
        mode: Score aggregation mode: ``"max"`` (default), ``"prev"``, or ``"ref"``.
        reset_on_drift: Whether to reset reference window when drift triggers.
        sample_size: Optional subsample size (e.g. ``2**14``). When ``None``, uses
            the entire chunk.
        seed: Optional integer seed used for deterministic subsampling per chunk.
    """

    def __init__(
        self,
        num_bins: int = NUM_BINS,
        threshold: float = DEFAULT_JSD_THRESHOLD,
        ref_window_size: int = 5,
        mode: str = "max",
        reset_on_drift: bool = True,
        sample_size: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        if num_bins < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"threshold must lie in [0, 1], got {threshold}.")
        if ref_window_size < 1:
            raise ValueError(f"ref_window_size must be >= 1, got {ref_window_size}.")
        if mode not in ("max", "prev", "ref"):
            raise ValueError(f"mode must be 'max', 'prev', or 'ref', got '{mode}'.")
        if sample_size is not None and sample_size < 1:
            raise ValueError(f"sample_size must be >= 1, got {sample_size}.")

        self.num_bins = int(num_bins)
        self.threshold = float(threshold)
        self.ref_window_size = int(ref_window_size)
        self.mode = mode
        self.reset_on_drift = bool(reset_on_drift)
        self.sample_size = int(sample_size) if sample_size is not None else None
        self.seed = seed

        self._prev_probs: Optional[np.ndarray] = None
        self._ref_window: Deque[np.ndarray] = deque(maxlen=self.ref_window_size)
        self._step_idx: int = 0

    def reset(self) -> None:
        """Clear detector history and step counter."""
        self._prev_probs = None
        self._ref_window.clear()
        self._step_idx = 0

    def update(self, values: np.ndarray, is_probs: bool = False) -> DriftResult:
        """Process one chunk (raw bin indices or probability vector) and check for drift."""
        if is_probs:
            p_raw = np.asarray(values, dtype=np.float64)
            if p_raw.shape != (self.num_bins,):
                raise ValueError(
                    f"Expected probability vector of shape ({self.num_bins},), got {p_raw.shape}."
                )
            total = float(p_raw.sum())
            probs = p_raw / total if total > 0.0 else np.zeros(self.num_bins, dtype=np.float64)
        else:
            arr = np.asarray(values)
            if arr.size == 0:
                self._step_idx += 1
                return DriftResult(
                    drift_flag=False,
                    score=0.0,
                    jsd_prev=0.0,
                    jsd_ref=0.0,
                    threshold=self.threshold,
                )
            if self.sample_size is not None and arr.size > self.sample_size:
                step_seed = (
                    np.random.SeedSequence([int(self.seed), self._step_idx])
                    if self.seed is not None
                    else None
                )
                _, probs = extract_subsample_features(
                    arr,
                    num_bins=self.num_bins,
                    sample_size=self.sample_size,
                    rng_or_seed=step_seed,
                    prev_probs=self._prev_probs,
                )
            else:
                hist = compute_histogram(arr, num_bins=self.num_bins)
                probs = compute_probabilities(hist)

        self._step_idx += 1

        if float(probs.sum()) <= 0.0:
            return DriftResult(
                drift_flag=False,
                score=0.0,
                jsd_prev=0.0,
                jsd_ref=0.0,
                threshold=self.threshold,
            )

        if self._prev_probs is None:
            self._prev_probs = probs
            self._ref_window.append(probs)
            return DriftResult(
                drift_flag=False,
                score=0.0,
                jsd_prev=0.0,
                jsd_ref=0.0,
                threshold=self.threshold,
            )

        jsd_prev = jensen_shannon_divergence(self._prev_probs, probs)
        ref_probs = np.mean(np.stack(list(self._ref_window), axis=0), axis=0)
        jsd_ref = jensen_shannon_divergence(ref_probs, probs)

        if self.mode == "prev":
            score = jsd_prev
        elif self.mode == "ref":
            score = jsd_ref
        else:
            score = max(jsd_prev, jsd_ref)

        drift_flag = bool(score >= self.threshold)
        self._prev_probs = probs
        if drift_flag and self.reset_on_drift:
            self._ref_window.clear()
        self._ref_window.append(probs)

        return DriftResult(
            drift_flag=drift_flag,
            score=score,
            jsd_prev=jsd_prev,
            jsd_ref=jsd_ref,
            threshold=self.threshold,
        )


def calibrate_jsd_threshold(
    chunks_iterable: Iterable[Tuple[int, np.ndarray]],
    boundary_chunks: Sequence[int],
    num_bins: int = NUM_BINS,
    sample_size: Optional[int] = None,
    seed: int = 1,
    ref_window_size: int = 5,
) -> Tuple[float, Dict[str, Any]]:
    """Recalibrate a midpoint JSD threshold from a labeled tuning workload.

    Computes consecutive-chunk JSD scores while resetting the reference window
    at known ``boundary_chunks`` (preventing post-boundary contamination during
    calibration), then returns the midpoint between the maximum stationary score
    and minimum transition score.

    Args:
        chunks_iterable: Sequence or generator of ``(chunk_id, chunk_array)``.
        boundary_chunks: True regime-change chunk IDs in the tuning workload.
        num_bins: Histogram bin count.
        sample_size: Optional subsample size (``None`` for full chunk).
        seed: Subsampling seed for reproducibility.
        ref_window_size: Reference window size.

    Returns:
        Tuple of ``(midpoint_threshold, calibration_stats)``.
    """
    boundary_set = set(int(b) for b in boundary_chunks)
    prev_probs: Optional[np.ndarray] = None
    ref_window: Deque[np.ndarray] = deque(maxlen=ref_window_size)

    stationary_scores: List[float] = []
    transition_scores: List[float] = []

    for cid, arr in chunks_iterable:
        if sample_size is not None and arr.size > sample_size:
            step_seed = np.random.SeedSequence([int(seed), int(cid)])
            _, probs = extract_subsample_features(
                arr,
                num_bins=num_bins,
                sample_size=sample_size,
                rng_or_seed=step_seed,
                prev_probs=prev_probs,
            )
        else:
            probs = compute_probabilities(compute_histogram(arr, num_bins=num_bins))

        if prev_probs is None:
            prev_probs = probs
            ref_window.append(probs)
            continue

        jsd_prev = jensen_shannon_divergence(prev_probs, probs)
        ref_probs = np.mean(np.stack(list(ref_window), axis=0), axis=0)
        jsd_ref = jensen_shannon_divergence(ref_probs, probs)
        score = max(jsd_prev, jsd_ref)

        if int(cid) in boundary_set:
            transition_scores.append(score)
            ref_window.clear()
        else:
            stationary_scores.append(score)

        prev_probs = probs
        ref_window.append(probs)

    if not stationary_scores or not transition_scores:
        raise ValueError("Calibration requires both stationary and boundary chunks.")

    max_stat = float(max(stationary_scores))
    min_trans = float(min(transition_scores))
    midpoint = 0.5 * (max_stat + min_trans)
    stats: Dict[str, Any] = {
        "num_bins": int(num_bins),
        "sample_size": sample_size,
        "max_stationary": max_stat,
        "min_transition": min_trans,
        "midpoint_threshold": float(midpoint),
        "separation_ratio": min_trans / max(max_stat, 1e-12),
    }
    return float(midpoint), stats


def main() -> None:
    """Quick CLI smoke run on synthetic uniform->extreme transition."""
    detector = JSDDriftDetector(num_bins=256, threshold=DEFAULT_JSD_THRESHOLD)
    rng = np.random.default_rng(42)
    c0 = rng.integers(0, 256, size=10_000, dtype=np.int32)
    c1 = rng.integers(0, 256, size=10_000, dtype=np.int32)
    c2 = np.zeros(10_000, dtype=np.int32)
    for name, arr in (("uniform_0", c0), ("uniform_1", c1), ("extreme_2", c2)):
        print(name, detector.update(arr))


if __name__ == "__main__":
    main()
