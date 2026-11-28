"""Per-chunk statistical feature extractor reusing src/validate_data.py primitives."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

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

DEFAULT_SUBSAMPLE_SIZE: int = 2**14
SUPPORTED_SUBSAMPLE_SIZES: Tuple[int, ...] = (2**12, 2**14, 2**16)

RngLike = Union[int, np.integer, np.random.Generator, np.random.SeedSequence, None]


def _resolve_rng(rng_or_seed: RngLike) -> np.random.Generator:
    """Resolve an integer seed, SeedSequence, Generator, or None into a Generator."""
    if isinstance(rng_or_seed, np.random.Generator):
        return rng_or_seed
    if rng_or_seed is None:
        return np.random.default_rng()
    if isinstance(rng_or_seed, (int, np.integer, np.random.SeedSequence)):
        return np.random.default_rng(rng_or_seed)
    raise TypeError(
        f"rng_or_seed must be int, SeedSequence, Generator, or None, got {type(rng_or_seed).__name__}."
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


def extract_subsample_features(
    chunk: np.ndarray,
    num_bins: int = NUM_BINS,
    sample_size: int = DEFAULT_SUBSAMPLE_SIZE,
    rng_or_seed: RngLike = None,
    prev_probs: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute distribution features on a fixed-size deterministic random subsample.

    Uses O(sample_size) uniform index sampling with replacement when
    ``len(chunk) > sample_size`` so extraction overhead stays constant regardless
    of full chunk size, and records wall-clock extraction time in milliseconds
    via ``time.perf_counter()``.

    Args:
        chunk: 1D integer array of bin indices in ``[0, num_bins - 1]``.
        num_bins: Number of histogram bins (must not be hardcoded).
        sample_size: Target subsample size (e.g. ``2**12``, ``2**14``, ``2**16``).
        rng_or_seed: Seed integer, ``SeedSequence``, ``np.random.Generator``, or None.
        prev_probs: Optional previous probability vector for ``jsd_prev``.

    Returns:
        Tuple of ``(features_dict, probs)`` where ``features_dict`` includes all
        keys from ``extract_chunk_features`` plus ``extraction_time_ms``.
    """
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

    arr = np.asarray(chunk)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}.")
    if arr.size > 0 and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Expected integer dtype, got {arr.dtype}.")

    t0 = time.perf_counter()
    if arr.size == 0 or arr.size <= sample_size:
        sub = arr
    else:
        rng = _resolve_rng(rng_or_seed)
        indices = rng.integers(0, arr.size, size=sample_size, dtype=np.int64)
        sub = arr[indices]

    features, probs = extract_chunk_features(sub, num_bins=num_bins, prev_probs=prev_probs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    features["extraction_time_ms"] = float(elapsed_ms)
    return features, probs


class ChunkFeatureExtractor:
    """Stateful sequential feature extractor supporting full, subsampled, and lagged modes.

    In ``mode="current"`` (default), features for chunk ``t`` are extracted from
    chunk ``t`` itself. In ``mode="lagged"``, context for chunk ``t`` is built
    strictly from chunk ``t - 1`` (or a uniform baseline prior at ``t == 0``),
    never inspecting chunk ``t`` before decision time.
    """

    def __init__(
        self,
        num_bins: int = NUM_BINS,
        mode: str = "current",
        sample_size: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        if num_bins < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
        if mode not in ("current", "lagged"):
            raise ValueError(f"mode must be 'current' or 'lagged', got '{mode}'.")
        if sample_size is not None and sample_size < 1:
            raise ValueError(f"sample_size must be >= 1, got {sample_size}.")

        self.num_bins = int(num_bins)
        self.mode = mode
        self.sample_size = int(sample_size) if sample_size is not None else None
        self.seed = seed

        self.prev_probs: Optional[np.ndarray] = None
        self._last_features: Optional[Dict[str, float]] = None
        self._chunk_index: int = 0

    def reset(self) -> None:
        """Reset stored chunk history and chunk counter."""
        self.prev_probs = None
        self._last_features = None
        self._chunk_index = 0

    def _prior_features(self) -> Dict[str, float]:
        """Return a uniform baseline feature dict for chunk 0 in lagged mode."""
        inv_b = 1.0 / float(self.num_bins)
        return {
            "max_bin_share": inv_b,
            "normalized_entropy": 1.0,
            "collision_prob": inv_b,
            "freq_variance": 0.0,
            "jsd_prev": 0.0,
            "extraction_time_ms": 0.0,
        }

    def get_lagged_context(self) -> Dict[str, float]:
        """Return context features from chunk ``t - 1`` without touching chunk ``t``."""
        if self._last_features is None:
            return self._prior_features()
        return dict(self._last_features)

    def observe(self, values: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
        """Extract features from ``values`` and advance internal state for next chunk."""
        if self.sample_size is not None:
            step_seed: RngLike = (
                np.random.SeedSequence([int(self.seed), self._chunk_index])
                if self.seed is not None
                else None
            )
            features, probs = extract_subsample_features(
                values,
                num_bins=self.num_bins,
                sample_size=self.sample_size,
                rng_or_seed=step_seed,
                prev_probs=self.prev_probs,
            )
        else:
            t0 = time.perf_counter()
            features, probs = extract_chunk_features(
                values, num_bins=self.num_bins, prev_probs=self.prev_probs
            )
            features["extraction_time_ms"] = float((time.perf_counter() - t0) * 1000.0)

        if float(probs.sum()) > 0.0:
            self.prev_probs = probs
            self._last_features = dict(features)
        self._chunk_index += 1
        return features, probs

    def extract(
        self, values: Optional[np.ndarray] = None
    ) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
        """Return features according to ``mode``.

        In ``"current"`` mode, computes and returns features for ``values`` (excluding
        ``extraction_time_ms`` if not subsampling, keeping backward compatibility with
        ``extract_chunk_features``).
        In ``"lagged"`` mode, returns the context built strictly from chunk ``t - 1``
        (without touching ``values``) and, if ``values`` is provided, observes it
        afterwards to prepare chunk ``t + 1``.
        """
        if self.mode == "lagged":
            lagged_ctx = self.get_lagged_context()
            prev_p = self.prev_probs
            if values is not None:
                self.observe(values)
            return lagged_ctx, prev_p

        if values is None:
            raise ValueError("values cannot be None when mode='current'.")

        if self.sample_size is not None:
            return self.observe(values)

        features, probs = extract_chunk_features(
            values, num_bins=self.num_bins, prev_probs=self.prev_probs
        )
        if float(probs.sum()) > 0.0:
            self.prev_probs = probs
            self._last_features = dict(features)
        self._chunk_index += 1
        return features, probs


def main() -> None:
    """Quick CLI verification across bin counts, dtypes, subsampling, and lagged mode."""
    for bins, dt in ((256, np.uint8), (4096, np.uint16), (4096, np.int32)):
        arr = np.arange(bins, dtype=dt)
        feats, _ = extract_chunk_features(arr, num_bins=bins)
        sub_feats, _ = extract_subsample_features(arr, num_bins=bins, sample_size=2**12, rng_or_seed=1)
        print(f"num_bins={bins}, dtype={dt.__name__} -> full={feats['collision_prob']:.6f}, sub={sub_feats['collision_prob']:.6f}")


if __name__ == "__main__":
    main()
