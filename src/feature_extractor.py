"""Per-chunk statistical feature extractor reusing src/validate_data.py primitives."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import NUM_BINS
from src.validate_data import (
    collision_probability,
    compute_histogram,
    compute_probabilities,
    jensen_shannon_divergence,
    max_bin_share,
    normalized_entropy,
)

FEATURE_NAMES: Tuple[str, ...] = (
    "max_bin_share",
    "normalized_entropy",
    "collision_prob",
    "freq_variance",
    "jsd_prev",
)


def extract_chunk_features(
    values: np.ndarray,
    num_bins: int = NUM_BINS,
    prev_probs: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute per-chunk distribution features for any ``num_bins`` and integer dtype.

    Reuses histogram, probability, entropy, collision, and JSD functions from
    ``src.validate_data`` without duplicating metric logic.

    Args:
        values: 1D integer array (``uint8``, ``uint16``, ``int32``, ``int64``) in
            ``[0, num_bins - 1]``.
        num_bins: Total histogram bin count (must not be hardcoded to 256).
        prev_probs: Optional previous chunk probability vector for JSD computation.

    Returns:
        Tuple of ``(features_dict, probs)`` where ``features_dict`` contains
        ``max_bin_share``, ``normalized_entropy``, ``collision_prob``,
        ``freq_variance``, and ``jsd_prev``.
    """
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}.")
    if arr.size > 0 and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Expected integer dtype, got {arr.dtype}.")

    hist = compute_histogram(arr, num_bins=num_bins)
    probs = compute_probabilities(hist)

    if arr.size == 0:
        features: Dict[str, float] = {
            "max_bin_share": 0.0,
            "normalized_entropy": 0.0,
            "collision_prob": 0.0,
            "freq_variance": 0.0,
            "jsd_prev": 0.0,
        }
        return features, probs

    coll = collision_probability(probs)
    norm_ent = normalized_entropy(probs, num_bins=num_bins)
    max_share = max_bin_share(probs)
    freq_var = float(np.var(probs))
    jsd_prev = (
        jensen_shannon_divergence(prev_probs, probs)
        if prev_probs is not None and float(np.sum(prev_probs)) > 0.0
        else 0.0
    )

    features = {
        "max_bin_share": max_share,
        "normalized_entropy": norm_ent,
        "collision_prob": coll,
        "freq_variance": freq_var,
        "jsd_prev": jsd_prev,
    }
    return features, probs


class ChunkFeatureExtractor:
    """Stateful sequential feature extractor tracking the previous chunk distribution."""

    def __init__(self, num_bins: int = NUM_BINS) -> None:
        if num_bins < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
        self.num_bins = int(num_bins)
        self.prev_probs: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Clear stored previous chunk probability state."""
        self.prev_probs = None

    def extract(self, values: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
        """Extract features for the next chunk and update ``prev_probs``."""
        features, probs = extract_chunk_features(
            values, num_bins=self.num_bins, prev_probs=self.prev_probs
        )
        if float(probs.sum()) > 0.0:
            self.prev_probs = probs
        return features, probs


def main() -> None:
    """Quick CLI verification across bin counts and dtypes."""
    for bins, dt in ((256, np.uint8), (4096, np.uint16), (4096, np.int32)):
        arr = np.arange(bins, dtype=dt)
        feats, _ = extract_chunk_features(arr, num_bins=bins)
        print(f"num_bins={bins}, dtype={dt.__name__} -> {feats}")


if __name__ == "__main__":
    main()
