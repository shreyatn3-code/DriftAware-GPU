"""Optimized JSDDriftDetector preserving exact baseline reference-window semantics.

Eliminates the bottlenecks identified in the Phase 5 audit:
  1. Maintains an incremental running sum buffer ``_ref_sum`` over ``_ref_window``,
     eliminating repeated ``np.stack`` + ``np.mean`` allocations per chunk.
  2. Uses sparse-support ``fast_jensen_shannon_divergence`` (``already_normalized=True``).
  3. Reuses ``fast_extract_subsample_features`` when raw chunks are supplied
     with ``sample_size``, never computing histograms twice.
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path
from typing import Deque, Optional

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import NUM_BINS
from src.drift_detector import DEFAULT_JSD_THRESHOLD, DriftResult
from src.optimized_feature_extractor import (
    fast_compute_histogram,
    fast_compute_probabilities,
    fast_extract_subsample_features,
    fast_jensen_shannon_divergence,
)


class OptimizedJSDDriftDetector:
    """Drop-in equivalent to ``src.drift_detector.JSDDriftDetector`` using incremental ref sum."""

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
        self._ref_sum: np.ndarray = np.zeros(self.num_bins, dtype=np.float64)
        self._ref_probs_buf: np.ndarray = np.zeros(self.num_bins, dtype=np.float64)
        self._step_idx: int = 0

    def reset(self) -> None:
        self._prev_probs = None
        self._ref_window.clear()
        self._ref_sum.fill(0.0)
        self._ref_probs_buf.fill(0.0)
        self._step_idx = 0

    def _append_ref(self, probs: np.ndarray) -> None:
        p_copy = probs.copy()
        if len(self._ref_window) == self.ref_window_size:
            oldest = self._ref_window[0]
            self._ref_sum -= oldest
        self._ref_window.append(p_copy)
        self._ref_sum += p_copy
        # Periodic exact re-sum prevents long-horizon floating-point cancellation
        if (self._step_idx % 256) == 0 and len(self._ref_window) > 1:
            np.add.reduce(list(self._ref_window), axis=0, out=self._ref_sum)

    def update(self, values: np.ndarray, is_probs: bool = False) -> DriftResult:
        """Process one chunk (raw bin indices or probability vector) and check for drift."""
        if is_probs:
            p_raw = np.asarray(values, dtype=np.float64)
            if p_raw.shape != (self.num_bins,):
                raise ValueError(
                    f"Expected probability vector of shape ({self.num_bins},), got {p_raw.shape}."
                )
            total = float(p_raw.sum())
            if total <= 0.0:
                probs = np.zeros(self.num_bins, dtype=np.float64)
            elif abs(total - 1.0) <= 1e-12:
                probs = p_raw
            else:
                probs = p_raw / total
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
                _, probs = fast_extract_subsample_features(
                    arr,
                    num_bins=self.num_bins,
                    sample_size=self.sample_size,
                    rng_or_seed=step_seed,
                    prev_probs=self._prev_probs,
                    include_freq_variance=False,
                )
            else:
                hist = fast_compute_histogram(arr, num_bins=self.num_bins)
                probs = fast_compute_probabilities(hist)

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
            p_init = probs.copy()
            self._prev_probs = p_init
            self._append_ref(p_init)
            return DriftResult(
                drift_flag=False,
                score=0.0,
                jsd_prev=0.0,
                jsd_ref=0.0,
                threshold=self.threshold,
            )

        jsd_prev = fast_jensen_shannon_divergence(
            self._prev_probs, probs, already_normalized=True
        )
        inv_len = 1.0 / float(len(self._ref_window))
        np.multiply(self._ref_sum, inv_len, out=self._ref_probs_buf)
        # Clamp tiny negative zero-drift residuals
        np.maximum(self._ref_probs_buf, 0.0, out=self._ref_probs_buf)
        jsd_ref = fast_jensen_shannon_divergence(
            self._ref_probs_buf, probs, already_normalized=False
        )

        if self.mode == "prev":
            score = jsd_prev
        elif self.mode == "ref":
            score = jsd_ref
        else:
            score = max(jsd_prev, jsd_ref)

        drift_flag = bool(score >= self.threshold)
        self._prev_probs = probs.copy()
        if drift_flag and self.reset_on_drift:
            self._ref_window.clear()
            self._ref_sum.fill(0.0)
        self._append_ref(self._prev_probs)

        return DriftResult(
            drift_flag=drift_flag,
            score=score,
            jsd_prev=jsd_prev,
            jsd_ref=jsd_ref,
            threshold=self.threshold,
        )
