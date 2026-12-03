"""Optimized per-chunk feature extraction preserving baseline statistical definitions.

Implements mathematically equivalent fast paths for ``src.validate_data`` and
``src.feature_extractor`` without modifying the baseline modules:
  1. Single-pass histogram validation avoiding redundant dtype casts and full-array
     ``.max()`` reductions.
  2. Sparse nonzero-bin computations for ``shannon_entropy``, ``normalized_entropy``,
     ``collision_probability``, and ``max_bin_share``.
  3. Direct sparse-union KL evaluation for ``jensen_shannon_divergence`` without
     double normalization or dense ``num_bins`` mask allocations.
  4. Optional skip of ``freq_variance`` when unused by downstream controllers.
  5. Ultra-light ``extract_collision_prob_only`` path for collision-threshold rules.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import NUM_BINS

DEFAULT_SUBSAMPLE_SIZE: int = 2**14
RngLike = Union[int, np.integer, np.random.Generator, np.random.SeedSequence, None]


def _resolve_rng(
    rng_or_seed: RngLike,
    cached_rng: Optional[np.random.Generator] = None,
) -> np.random.Generator:
    """Resolve an RNG or seed, reusing ``cached_rng`` when ``rng_or_seed is None``."""
    if isinstance(rng_or_seed, np.random.Generator):
        return rng_or_seed
    if rng_or_seed is None:
        return cached_rng if cached_rng is not None else np.random.default_rng()
    if isinstance(rng_or_seed, (int, np.integer, np.random.SeedSequence)):
        return np.random.default_rng(rng_or_seed)
    raise TypeError(
        f"rng_or_seed must be int, SeedSequence, Generator, or None, got {type(rng_or_seed).__name__}."
    )


def fast_compute_histogram(values: np.ndarray, num_bins: int = NUM_BINS) -> np.ndarray:
    """Compute integer bin counts over ``[0, num_bins - 1]`` with minimal scans/copies."""
    arr = np.asarray(values)
    if arr.size == 0:
        return np.zeros(num_bins, dtype=np.int64)
    if not np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.int64, copy=False)

    # Unsigned integer dtypes cannot contain negative values; skip .min() scan.
    if np.issubdtype(arr.dtype, np.signedinteger):
        min_val = int(arr.min())
        if min_val < 0:
            max_val = int(arr.max())
            raise ValueError(
                f"Values must lie in [0, {num_bins - 1}], got [{min_val}, {max_val}]."
            )

    hist = np.bincount(arr, minlength=num_bins)
    if hist.size > num_bins:
        max_val = int(arr.max())
        min_val = int(arr.min())
        raise ValueError(
            f"Values must lie in [0, {num_bins - 1}], got [{min_val}, {max_val}]."
        )
    if hist.dtype != np.int64:
        return hist.astype(np.int64)
    return hist


def fast_compute_probabilities(
    hist: np.ndarray,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Normalize non-negative histogram counts into float64 probabilities."""
    total = float(hist.sum())
    if out is None or out.shape != hist.shape or out.dtype != np.float64:
        probs = np.empty(hist.shape, dtype=np.float64)
    else:
        probs = out
    if total <= 0.0:
        probs.fill(0.0)
        return probs
    np.multiply(hist, 1.0 / total, out=probs, casting="unsafe")
    return probs


def fast_jensen_shannon_divergence(
    p: np.ndarray,
    q: np.ndarray,
    already_normalized: bool = False,
) -> float:
    """Compute base-2 JSD in ``[0, 1]`` operating strictly on nonzero support."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Shape mismatch: {p_arr.shape} vs {q_arr.shape}.")

    if already_normalized:
        p_norm = p_arr
        q_norm = q_arr
        if p_arr.size == 0:
            return 0.0
    else:
        p_sum = float(p_arr.sum())
        q_sum = float(q_arr.sum())
        if p_sum <= 0.0 or q_sum <= 0.0:
            return 0.0
        p_norm = p_arr if abs(p_sum - 1.0) <= 1e-12 else (p_arr / p_sum)
        q_norm = q_arr if abs(q_sum - 1.0) <= 1e-12 else (q_arr / q_sum)

    # Operate only over the union of nonzero bins: avoids dense (num_bins,) log2 calls.
    nz = np.flatnonzero((p_norm > 0.0) | (q_norm > 0.0))
    if nz.size == 0:
        return 0.0

    pu = p_norm[nz]
    qu = q_norm[nz]
    mu = 0.5 * (pu + qu)

    kl_p = 0.0
    p_pos = pu > 0.0
    if np.any(p_pos):
        p_sub = pu[p_pos]
        kl_p = float(np.sum(p_sub * np.log2(p_sub / mu[p_pos])))

    kl_q = 0.0
    q_pos = qu > 0.0
    if np.any(q_pos):
        q_sub = qu[q_pos]
        kl_q = float(np.sum(q_sub * np.log2(q_sub / mu[q_pos])))

    jsd = 0.5 * (kl_p + kl_q)
    if jsd < 0.0:
        return 0.0
    if jsd > 1.0:
        return 1.0
    return float(jsd)


def extract_collision_prob_only(
    chunk: np.ndarray,
    num_bins: int = NUM_BINS,
    sample_size: Optional[int] = DEFAULT_SUBSAMPLE_SIZE,
    rng_or_seed: RngLike = None,
) -> float:
    """Fast path returning only ``collision_prob`` for threshold-rule controllers."""
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
    arr = np.asarray(chunk)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        return 0.0
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Expected integer dtype, got {arr.dtype}.")

    if sample_size is not None and arr.size > sample_size:
        rng = _resolve_rng(rng_or_seed)
        indices = rng.integers(0, arr.size, size=sample_size, dtype=np.int64)
        sub = arr[indices]
    else:
        sub = arr

    hist = fast_compute_histogram(sub, num_bins=num_bins)
    nz = np.flatnonzero(hist)
    h_nz = hist[nz].astype(np.float64)
    inv_n = 1.0 / float(sub.size)
    return float(np.dot(h_nz, h_nz) * (inv_n * inv_n))


def fast_extract_chunk_features(
    values: np.ndarray,
    num_bins: int = NUM_BINS,
    prev_probs: Optional[np.ndarray] = None,
    include_freq_variance: bool = True,
    inv_log2_bins: Optional[float] = None,
    probs_out: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Single-pass sparse-support equivalent to ``src.feature_extractor.extract_chunk_features``."""
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}.")
    if arr.size > 0 and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Expected integer dtype, got {arr.dtype}.")

    if arr.size == 0:
        probs = (
            probs_out
            if (probs_out is not None and probs_out.shape == (num_bins,))
            else np.zeros(num_bins, dtype=np.float64)
        )
        probs.fill(0.0)
        features = {
            "max_bin_share": 0.0,
            "normalized_entropy": 0.0,
            "collision_prob": 0.0,
            "jsd_prev": 0.0,
        }
        if include_freq_variance:
            features["freq_variance"] = 0.0
        return features, probs

    hist = fast_compute_histogram(arr, num_bins=num_bins)
    inv_n = 1.0 / float(arr.size)
    probs = (
        probs_out
        if (probs_out is not None and probs_out.shape == (num_bins,) and probs_out.dtype == np.float64)
        else np.empty(num_bins, dtype=np.float64)
    )
    probs.fill(0.0)

    nz = np.flatnonzero(hist)
    h_nz = hist[nz].astype(np.float64)
    p_nz = h_nz * inv_n
    probs[nz] = p_nz

    coll = float(np.dot(p_nz, p_nz))
    max_share = float(p_nz.max())
    entropy = float(-np.dot(p_nz, np.log2(p_nz)))
    inv_l2b = inv_log2_bins if inv_log2_bins is not None else (1.0 / math.log2(float(num_bins)))
    norm_ent = float(entropy * inv_l2b)

    if prev_probs is not None and float(prev_probs.sum()) > 0.0:
        jsd_prev = fast_jensen_shannon_divergence(prev_probs, probs, already_normalized=True)
    else:
        jsd_prev = 0.0

    features: Dict[str, float] = {
        "max_bin_share": max_share,
        "normalized_entropy": norm_ent,
        "collision_prob": coll,
        "jsd_prev": jsd_prev,
    }
    if include_freq_variance:
        # Exact identity: Var(p) = mean(p^2) - mean(p)^2, where mean(p) = 1 / num_bins.
        inv_b = 1.0 / float(num_bins)
        features["freq_variance"] = float(max(coll * inv_b - inv_b * inv_b, 0.0))

    return features, probs


def fast_extract_subsample_features(
    chunk: np.ndarray,
    num_bins: int = NUM_BINS,
    sample_size: int = DEFAULT_SUBSAMPLE_SIZE,
    rng_or_seed: RngLike = None,
    prev_probs: Optional[np.ndarray] = None,
    include_freq_variance: bool = True,
    inv_log2_bins: Optional[float] = None,
    probs_out: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Optimized drop-in equivalent to ``src.feature_extractor.extract_subsample_features``."""
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

    arr = np.asarray(chunk)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}.")
    if arr.size > 0 and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Expected integer dtype, got {arr.dtype}.")

    t0 = time.perf_counter_ns()
    if arr.size == 0 or arr.size <= sample_size:
        sub = arr
    else:
        rng = _resolve_rng(rng_or_seed)
        indices = rng.integers(0, arr.size, size=sample_size, dtype=np.int64)
        sub = arr[indices]

    features, probs = fast_extract_chunk_features(
        sub,
        num_bins=num_bins,
        prev_probs=prev_probs,
        include_freq_variance=include_freq_variance,
        inv_log2_bins=inv_log2_bins,
        probs_out=probs_out,
    )
    elapsed_ms = float(time.perf_counter_ns() - t0) * 1e-6
    features["extraction_time_ms"] = elapsed_ms
    return features, probs


class OptimizedChunkFeatureExtractor:
    """Stateful sequential feature extractor reusing cached constants and buffers."""

    def __init__(
        self,
        num_bins: int = NUM_BINS,
        mode: str = "current",
        sample_size: Optional[int] = None,
        seed: Optional[int] = None,
        include_freq_variance: bool = False,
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
        self.include_freq_variance = bool(include_freq_variance)

        self._inv_log2_bins: float = 1.0 / math.log2(float(self.num_bins))
        self._unseeded_rng: Optional[np.random.Generator] = (
            np.random.default_rng() if seed is None else None
        )
        # Double-buffer probabilities so prev_probs is never aliased by probs_out.
        self._buf_a: np.ndarray = np.zeros(self.num_bins, dtype=np.float64)
        self._buf_b: np.ndarray = np.zeros(self.num_bins, dtype=np.float64)
        self._use_a_next: bool = True

        self.prev_probs: Optional[np.ndarray] = None
        self._last_features: Optional[Dict[str, float]] = None
        self._chunk_index: int = 0

    def reset(self) -> None:
        self.prev_probs = None
        self._last_features = None
        self._chunk_index = 0
        self._use_a_next = True

    def _prior_features(self) -> Dict[str, float]:
        inv_b = 1.0 / float(self.num_bins)
        out = {
            "max_bin_share": inv_b,
            "normalized_entropy": 1.0,
            "collision_prob": inv_b,
            "jsd_prev": 0.0,
            "extraction_time_ms": 0.0,
        }
        if self.include_freq_variance:
            out["freq_variance"] = 0.0
        return out

    def get_lagged_context(self) -> Dict[str, float]:
        if self._last_features is None:
            return self._prior_features()
        return dict(self._last_features)

    def observe(self, values: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
        out_buf = self._buf_a if self._use_a_next else self._buf_b

        if self.sample_size is not None:
            step_seed: RngLike = (
                np.random.SeedSequence([int(self.seed), self._chunk_index])
                if self.seed is not None
                else self._unseeded_rng
            )
            features, probs = fast_extract_subsample_features(
                values,
                num_bins=self.num_bins,
                sample_size=self.sample_size,
                rng_or_seed=step_seed,
                prev_probs=self.prev_probs,
                include_freq_variance=self.include_freq_variance,
                inv_log2_bins=self._inv_log2_bins,
                probs_out=out_buf,
            )
        else:
            t0 = time.perf_counter_ns()
            features, probs = fast_extract_chunk_features(
                values,
                num_bins=self.num_bins,
                prev_probs=self.prev_probs,
                include_freq_variance=self.include_freq_variance,
                inv_log2_bins=self._inv_log2_bins,
                probs_out=out_buf,
            )
            features["extraction_time_ms"] = float(time.perf_counter_ns() - t0) * 1e-6

        if float(probs.sum()) > 0.0:
            self.prev_probs = probs
            self._use_a_next = not self._use_a_next
            self._last_features = dict(features)
        self._chunk_index += 1
        return features, probs

    def extract(
        self, values: Optional[np.ndarray] = None
    ) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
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

        out_buf = self._buf_a if self._use_a_next else self._buf_b
        features, probs = fast_extract_chunk_features(
            values,
            num_bins=self.num_bins,
            prev_probs=self.prev_probs,
            include_freq_variance=self.include_freq_variance,
            inv_log2_bins=self._inv_log2_bins,
            probs_out=out_buf,
        )
        if float(probs.sum()) > 0.0:
            self.prev_probs = probs
            self._use_a_next = not self._use_a_next
            self._last_features = dict(features)
        self._chunk_index += 1
        return features, probs
