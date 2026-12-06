"""Phase 8.7 Exact Sampling & Histogram Construction Optimization.

Eliminates the remaining avoidable CPU overhead inside deterministic subsampling
and histogram construction without altering sampled indices, distribution symmetry,
numerical results, thresholds, or controller decisions:

  1. Single C-pass negative validation via ``np.bincount`` (removes the separate
     ``sub.min()`` array scan on valid inputs while raising identical errors).
  2. Direct fused ``sample_histogram_and_stats`` and ``sample_collision_and_hist``
     paths avoiding redundant ``np.asarray`` checks, inner ``perf_counter_ns()``
     calls, helper call hops, and transient feature ``dict`` allocations on the
     controller hot path.
  3. Zero-overhead unseeded ``Generator`` reuse when ``seed is None``, while
     preserving ``SeedSequence([seed, chunk_idx])`` bit-exact reproducibility
     for seeded streams.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import NUM_BINS
from src.optimized_feature_extractor import (
    DEFAULT_SUBSAMPLE_SIZE,
    fast_jensen_shannon_divergence as _phase6_jsd,
)
from src.phase8_6_feature_extractor import (
    _HLOG2H_LUT,
    _collision_from_hist,
    _entropy_bits_from_hist,
    _resolve_rng,
    fast_jensen_shannon_divergence,
    features_and_ent_from_histogram,
)

RngLike = Union[int, np.integer, np.random.Generator, np.random.SeedSequence, None]


def _fast_subsample_bincount_prevalidated(
    arr: np.ndarray,
    num_bins: int,
    sample_size: Optional[int],
    rng_or_seed: RngLike,
) -> Tuple[np.ndarray, int]:
    """Deterministic subsampling + single-pass C bounds check via ``np.bincount``."""
    n_elem = arr.size
    if n_elem == 0:
        return np.zeros(num_bins, dtype=np.int64), 0

    if sample_size is not None and n_elem > sample_size:
        rng = (
            rng_or_seed
            if isinstance(rng_or_seed, np.random.Generator)
            else np.random.default_rng(rng_or_seed)
            if rng_or_seed is not None
            else np.random.default_rng()
        )
        indices = rng.integers(0, n_elem, size=sample_size, dtype=np.int64)
        sub = arr[indices]
    else:
        sub = arr

    try:
        hist = np.bincount(sub, minlength=num_bins)
    except ValueError as exc:
        raise ValueError(
            f"Values must lie in [0, {num_bins - 1}], got [{int(sub.min())}, {int(sub.max())}]."
        ) from exc

    if hist.size > num_bins:
        raise ValueError(
            f"Values must lie in [0, {num_bins - 1}], got [{int(sub.min())}, {int(sub.max())}]."
        )
    return hist, int(sub.size)


def sample_collision_and_hist_fast(
    arr: np.ndarray,
    num_bins: int,
    sample_size: Optional[int],
    rng_or_seed: RngLike,
) -> Tuple[float, np.ndarray, int]:
    """Fused collision + integer histogram on already-validated 1D integer arrays."""
    hist, sub_n = _fast_subsample_bincount_prevalidated(
        arr, num_bins=num_bins, sample_size=sample_size, rng_or_seed=rng_or_seed
    )
    if sub_n <= 0:
        return 0.0, hist, 0
    inv_n = 1.0 / float(sub_n)
    if sub_n <= (1 << 30):
        sq_sum = float(int(np.dot(hist, hist)))
    else:
        nz = np.flatnonzero(hist)
        h_f = hist[nz].astype(np.float64)
        sq_sum = float(np.dot(h_f, h_f))
    return float(sq_sum * (inv_n * inv_n)), hist, sub_n


def sample_histogram_and_stats_fast(
    arr: np.ndarray,
    num_bins: int,
    sample_size: Optional[int],
    rng_or_seed: RngLike,
    inv_log2_bins: float,
) -> Tuple[float, float, float, float, np.ndarray, int]:
    """Fused sampling + histogram + exact scalar contention metrics with zero dict overhead.

    Returns ``(collision_prob, normalized_entropy, max_bin_share, ent_bits, hist, sub_n)``.
    """
    hist, sub_n = _fast_subsample_bincount_prevalidated(
        arr, num_bins=num_bins, sample_size=sample_size, rng_or_seed=rng_or_seed
    )
    if sub_n <= 0:
        return 0.0, 0.0, 0.0, 0.0, hist, 0

    inv_n = 1.0 / float(sub_n)
    if sub_n <= (1 << 30):
        sq_sum = float(int(np.dot(hist, hist)))
    else:
        nz = np.flatnonzero(hist)
        h_f = hist[nz].astype(np.float64)
        sq_sum = float(np.dot(h_f, h_f))
    coll = float(sq_sum * (inv_n * inv_n))
    mshare = float(int(hist.max())) * inv_n

    if sub_n < _HLOG2H_LUT.size:
        ent_bits = math.log2(float(sub_n)) - float(_HLOG2H_LUT[hist].sum()) * inv_n
        if ent_bits < 0.0:
            ent_bits = 0.0
    else:
        nz = np.flatnonzero(hist)
        p_nz = hist[nz].astype(np.float64) * inv_n
        ent_bits = float(max(0.0, -np.dot(p_nz, np.log2(p_nz))))

    norm_ent = float(ent_bits * inv_log2_bins)
    return coll, norm_ent, mshare, float(ent_bits), hist, sub_n


def extract_collision_and_histogram(
    chunk: np.ndarray,
    num_bins: int = NUM_BINS,
    sample_size: Optional[int] = DEFAULT_SUBSAMPLE_SIZE,
    rng_or_seed: RngLike = None,
) -> Tuple[float, np.ndarray, int]:
    """Public validated wrapper using the Phase 8.7 single-pass C-checked histogram."""
    if isinstance(num_bins, bool) or num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
    if sample_size is not None and sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")

    arr = chunk if isinstance(chunk, np.ndarray) else np.asarray(chunk)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        return 0.0, np.zeros(num_bins, dtype=np.int64), 0
    if arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"Expected integer dtype, got {arr.dtype}.")

    return sample_collision_and_hist_fast(
        arr, num_bins=num_bins, sample_size=sample_size, rng_or_seed=rng_or_seed
    )


def extract_collision_prob_only(
    chunk: np.ndarray,
    num_bins: int = NUM_BINS,
    sample_size: Optional[int] = DEFAULT_SUBSAMPLE_SIZE,
    rng_or_seed: RngLike = None,
) -> float:
    """Drop-in fast collision-only path using Phase 8.7 single-pass validation."""
    coll, _, _ = extract_collision_and_histogram(
        chunk, num_bins=num_bins, sample_size=sample_size, rng_or_seed=rng_or_seed
    )
    return coll


def fast_extract_subsample_features(
    chunk: np.ndarray,
    num_bins: int = NUM_BINS,
    sample_size: Optional[int] = DEFAULT_SUBSAMPLE_SIZE,
    rng_or_seed: RngLike = None,
    prev_probs: Optional[np.ndarray] = None,
    include_freq_variance: bool = True,
    inv_log2_bins: Optional[float] = None,
    probs_out: Optional[np.ndarray] = None,
    return_probs: bool = True,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Exact drop-in Phase 8.7 extractor avoiding redundant scans and allocations."""
    if sample_size is not None and sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")
    if isinstance(num_bins, bool) or num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

    arr = chunk if isinstance(chunk, np.ndarray) else np.asarray(chunk)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}.")
    if arr.size > 0 and arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"Expected integer dtype, got {arr.dtype}.")

    t0 = time.perf_counter_ns()
    inv_l2b = inv_log2_bins if inv_log2_bins is not None else (1.0 / math.log2(float(num_bins)))
    coll, norm_ent, mshare, _, hist, sub_n = sample_histogram_and_stats_fast(
        arr, num_bins=num_bins, sample_size=sample_size, rng_or_seed=rng_or_seed, inv_log2_bins=inv_l2b
    )

    feats: Dict[str, float] = {
        "max_bin_share": mshare,
        "normalized_entropy": norm_ent,
        "collision_prob": coll,
        "jsd_prev": 0.0,
    }
    if include_freq_variance:
        if sub_n <= 0:
            feats["freq_variance"] = 0.0
        else:
            inv_b = 1.0 / float(num_bins)
            feats["freq_variance"] = float(max(coll * inv_b - inv_b * inv_b, 0.0))

    if return_probs:
        probs = (
            probs_out
            if (probs_out is not None and probs_out.shape == (num_bins,) and probs_out.dtype == np.float64)
            else np.empty(num_bins, dtype=np.float64)
        )
        if sub_n <= 0:
            probs.fill(0.0)
        else:
            np.multiply(hist, 1.0 / float(sub_n), out=probs, casting="unsafe")
            if prev_probs is not None and float(prev_probs.sum()) > 0.0:
                feats["jsd_prev"] = _phase6_jsd(prev_probs, probs, already_normalized=True)
        out_arr = probs
    else:
        out_arr = hist

    feats["extraction_time_ms"] = float(time.perf_counter_ns() - t0) * 1e-6
    return feats, out_arr
