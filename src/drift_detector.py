"""Jensen-Shannon Divergence (JSD) drift detector for sequential data chunks."""

from __future__ import annotations

import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import NUM_BINS
from src.validate_data import (
    compute_histogram,
    compute_probabilities,
    jensen_shannon_divergence,
)

# Calibrated from seed=1 scheduled_dynamic (chunk_elements=2**20, num_chunks=40):
# midpoint of max_stationary (0.000104) and min_transition (0.181827).
DEFAULT_JSD_THRESHOLD: float = 0.090965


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
    """

    def __init__(
        self,
        num_bins: int = NUM_BINS,
        threshold: float = DEFAULT_JSD_THRESHOLD,
        ref_window_size: int = 5,
        mode: str = "max",
        reset_on_drift: bool = True,
    ) -> None:
        if num_bins < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"threshold must lie in [0, 1], got {threshold}.")
        if ref_window_size < 1:
            raise ValueError(f"ref_window_size must be >= 1, got {ref_window_size}.")
        if mode not in ("max", "prev", "ref"):
            raise ValueError(f"mode must be 'max', 'prev', or 'ref', got '{mode}'.")

        self.num_bins = int(num_bins)
        self.threshold = float(threshold)
        self.ref_window_size = int(ref_window_size)
        self.mode = mode
        self.reset_on_drift = bool(reset_on_drift)

        self._prev_probs: Optional[np.ndarray] = None
        self._ref_window: Deque[np.ndarray] = deque(maxlen=self.ref_window_size)

    def reset(self) -> None:
        """Clear detector history."""
        self._prev_probs = None
        self._ref_window.clear()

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
                return DriftResult(
                    drift_flag=False,
                    score=0.0,
                    jsd_prev=0.0,
                    jsd_ref=0.0,
                    threshold=self.threshold,
                )
            hist = compute_histogram(arr, num_bins=self.num_bins)
            probs = compute_probabilities(hist)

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
