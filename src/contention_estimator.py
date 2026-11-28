"""Statistical atomic-contention proxy estimator for histogram workloads."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import NUM_BINS
from src.validate_data import (
    collision_probability,
    compute_histogram,
    compute_probabilities,
)


def estimate_contention_from_probs(probs: np.ndarray, num_bins: int) -> Dict[str, float]:
    """Compute collision probability and a normalized contention proxy score in ``[0, 1]``.

    Note:
        This is a statistical proxy derived solely from the empirical bin
        probability distribution (``sum(p_i^2)``), NOT a hardware atomic stall,
        warp divergence, or memory-transaction measurement.

    Args:
        probs: Normalized probability vector of length ``num_bins``.
        num_bins: Total histogram bin count (>= 2).

    Returns:
        Dictionary containing ``collision_prob``, ``contention_score``, and
        ``effective_active_bins``.
    """
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

    p = np.asarray(probs, dtype=np.float64)
    if p.size == 0 or float(p.sum()) <= 0.0:
        return {
            "collision_prob": 0.0,
            "contention_score": 0.0,
            "effective_active_bins": 0.0,
        }

    coll = collision_probability(p)
    uniform_coll = 1.0 / float(num_bins)
    denom = 1.0 - uniform_coll
    score = (coll - uniform_coll) / denom if denom > 0.0 else 0.0
    score = float(np.clip(score, 0.0, 1.0))
    eff_bins = float(1.0 / coll) if coll > 0.0 else 0.0

    return {
        "collision_prob": coll,
        "contention_score": score,
        "effective_active_bins": eff_bins,
    }


def estimate_contention(
    values: np.ndarray,
    num_bins: int = NUM_BINS,
) -> Dict[str, float]:
    """Compute collision probability and statistical contention proxy from raw values.

    Note:
        This is a statistical proxy derived from value-distribution skew, NOT a
        hardware GPU stall measurement.
    """
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

    arr = np.asarray(values)
    if arr.size == 0:
        return {
            "collision_prob": 0.0,
            "contention_score": 0.0,
            "effective_active_bins": 0.0,
        }

    hist = compute_histogram(arr, num_bins=num_bins)
    probs = compute_probabilities(hist)
    return estimate_contention_from_probs(probs, num_bins=num_bins)


def main() -> None:
    """CLI demonstration of statistical contention proxy on uniform vs. skewed data."""
    unif = np.arange(256, dtype=np.int32)
    skew = np.zeros(256, dtype=np.int32)
    print("Uniform:", estimate_contention(unif, num_bins=256))
    print("Single-bin:", estimate_contention(skew, num_bins=256))


if __name__ == "__main__":
    main()
