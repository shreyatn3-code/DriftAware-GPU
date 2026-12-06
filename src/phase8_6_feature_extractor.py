"""Phase 8.6 Exact Feature Extraction & Sparse Histogram-LUT Acceleration.

Reduces host CPU feature-extraction overhead for ``HybridStrategyAwareController``
without changing mathematical definitions, RNG sequences, thresholds, or controller
decisions, while keeping all historical Phase 6 modules unmodified.

Profiled improvements over Phase 6 ``optimized_feature_extractor``:
  1. Direct integer-count collision probability (``np.dot(hist, hist) * inv_n^2``)
     avoiding ``np.flatnonzero(hist)`` scans and temporary float64 conversions.
  2. Exact cached ``h * log2(h)`` float64 lookup table for Shannon entropy
     (``H = log2(N) - sum(h * log2(h)) / N``), eliminating per-bin divisions
     and transcendental ``np.log2`` evaluations for standard sample sizes.
  3. Zero dense ``(num_bins,)`` float64 probability buffer allocation/scatter when
     the controller only needs scalar signature features and integer histograms.
  4. Exact histogram-sum LUT Jensen-Shannon Divergence in Tier 3
     (``JSD(p, q) = H((p + q) / 2) - 0.5 * (H(p) + H(q))``) for matching sample
     sizes, reusing already-computed ``H(p)`` and ``H(q)``.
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

RngLike = Union[int, np.integer, np.random.Generator, np.random.SeedSequence, None]

# Precomputed LUT covering 2 * DEFAULT_SUBSAMPLE_SIZE (32,768) for subsample entropy & JSD mix.
DEFAULT_LUT_MAX_COUNT: int = 2 * DEFAULT_SUBSAMPLE_SIZE


def _build_hlog2h_lut(max_count: int) -> np.ndarray:
    lut = np.zeros(max_count + 1, dtype=np.float64)
    if max_count >= 1:
        k = np.arange(1, max_count + 1, dtype=np.float64)
        lut[1:] = k * np.log2(k)
    return lut


_HLOG2H_LUT: np.ndarray = _build_hlog2h_lut(DEFAULT_LUT_MAX_COUNT)


def _resolve_rng(
    rng_or_seed: RngLike,
    cached_rng: Optional[np.random.Generator] = None,
) -> np.random.Generator:
    if isinstance(rng_or_seed, np.random.Generator):
        return rng_or_seed
    if rng_or_seed is None:
        return cached_rng if cached_rng is not None else np.random.default_rng()
    if isinstance(rng_or_seed, (int, np.integer, np.random.SeedSequence)):
        return np.random.default_rng(rng_or_seed)
    raise TypeError(
        f"rng_or_seed must be int, SeedSequence, Generator, or None, got {type(rng_or_seed).__name__}."
    )


def _subsample_and_bincount(
    arr: np.ndarray,
    num_bins: int,
    sample_size: Optional[int],
    rng_or_seed: RngLike,
) -> Tuple[np.ndarray, int]:
    """Subsample ``arr`` deterministically and compute a bounds-checked histogram."""
    if arr.size == 0:
        return np.zeros(num_bins, dtype=np.int64), 0

    if sample_size is not None and arr.size > sample_size:
        rng = _resolve_rng(rng_or_seed)
        indices = rng.integers(0, arr.size, size=sample_size, dtype=np.int64)
        sub = arr[indices]
    else:
        sub = arr

    if sub.dtype.kind == "i":
        min_val = int(sub.min())
        if min_val < 0:
            max_val = int(sub.max())
            raise ValueError(
                f"Values must lie in [0, {num_bins - 1}], got [{min_val}, {max_val}]."
            )

    hist = np.bincount(sub, minlength=num_bins)
    if hist.size > num_bins:
        max_val = int(sub.max())
        min_val = int(sub.min())
        raise ValueError(
            f"Values must lie in [0, {num_bins - 1}], got [{min_val}, {max_val}]."
        )
    return hist, int(sub.size)


def _collision_from_hist(hist: np.ndarray, total_count: int) -> float:
    """Exact collision probability directly from integer bin counts."""
    if total_count <= 0:
        return 0.0
    inv_n = 1.0 / float(total_count)
    # Guard against hypothetical int64 overflow for extremely huge arrays (N > 2^31).
    if total_count <= (1 << 30):
        sq_sum = float(int(np.dot(hist, hist)))
    else:
        nz = np.flatnonzero(hist)
        h_f = hist[nz].astype(np.float64)
        sq_sum = float(np.dot(h_f, h_f))
    return float(sq_sum * (inv_n * inv_n))


def _entropy_bits_from_hist(hist: np.ndarray, total_count: int) -> float:
    """Exact Shannon entropy (base-2 bits) from integer histogram counts."""
    if total_count <= 0:
        return 0.0
    if total_count < _HLOG2H_LUT.size:
        sum_hlogh = float(_HLOG2H_LUT[hist].sum())
        ent = math.log2(float(total_count)) - sum_hlogh / float(total_count)
        return float(max(0.0, ent))
    nz = np.flatnonzero(hist)
    p_nz = hist[nz].astype(np.float64) * (1.0 / float(total_count))
    return float(max(0.0, -np.dot(p_nz, np.log2(p_nz))))


def extract_collision_and_histogram(
    chunk: np.ndarray,
    num_bins: int = NUM_BINS,
    sample_size: Optional[int] = DEFAULT_SUBSAMPLE_SIZE,
    rng_or_seed: RngLike = None,
) -> Tuple[float, np.ndarray, int]:
    """Single-pass extraction returning ``(collision_prob, hist, sub_n)`` cleanly."""
    if isinstance(num_bins, bool) or num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
    if sample_size is not None and sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")

    arr = np.asarray(chunk)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        return 0.0, np.zeros(num_bins, dtype=np.int64), 0
    if arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"Expected integer dtype, got {arr.dtype}.")

    hist, sub_n = _subsample_and_bincount(arr, num_bins=num_bins, sample_size=sample_size, rng_or_seed=rng_or_seed)
    return _collision_from_hist(hist, sub_n), hist, sub_n


def extract_collision_prob_only(
    chunk: np.ndarray,
    num_bins: int = NUM_BINS,
    sample_size: Optional[int] = DEFAULT_SUBSAMPLE_SIZE,
    rng_or_seed: RngLike = None,
) -> float:
    """Drop-in fast collision-only path avoiding ``flatnonzero`` and float casts."""
    coll, _, _ = extract_collision_and_histogram(
        chunk,
        num_bins=num_bins,
        sample_size=sample_size,
        rng_or_seed=rng_or_seed,
    )
    return coll


def features_and_ent_from_histogram(
    hist: np.ndarray,
    total_count: int,
    num_bins: int = NUM_BINS,
    *,
    collision_prob: Optional[float] = None,
    inv_log2_bins: Optional[float] = None,
    include_freq_variance: bool = False,
) -> Tuple[Dict[str, float], float]:
    """Compute scalar contention features and ``ent_bits`` from an integer histogram."""
    if total_count <= 0:
        feats: Dict[str, float] = {
            "max_bin_share": 0.0,
            "normalized_entropy": 0.0,
            "collision_prob": 0.0,
            "jsd_prev": 0.0,
        }
        if include_freq_variance:
            feats["freq_variance"] = 0.0
        return feats, 0.0

    inv_n = 1.0 / float(total_count)
    coll = _collision_from_hist(hist, total_count) if collision_prob is None else float(collision_prob)
    mshare = float(int(hist.max())) * inv_n
    ent_bits = _entropy_bits_from_hist(hist, total_count)
    inv_l2b = inv_log2_bins if inv_log2_bins is not None else (1.0 / math.log2(float(num_bins)))
    norm_ent = float(ent_bits * inv_l2b)

    feats = {
        "max_bin_share": mshare,
        "normalized_entropy": norm_ent,
        "collision_prob": coll,
        "jsd_prev": 0.0,
    }
    if include_freq_variance:
        inv_b = 1.0 / float(num_bins)
        feats["freq_variance"] = float(max(coll * inv_b - inv_b * inv_b, 0.0))
    return feats, ent_bits


def fast_jensen_shannon_divergence(
    p: np.ndarray,
    q: np.ndarray,
    already_normalized: bool = False,
    *,
    is_counts: bool = False,
    h_p_bits: Optional[float] = None,
    h_q_bits: Optional[float] = None,
    total_p: Optional[int] = None,
    total_q: Optional[int] = None,
) -> float:
    """Compute exact base-2 JSD in ``[0, 1]``, using histogram-sum LUT when applicable."""
    if is_counts:
        n_p = int(total_p) if total_p is not None else int(p.sum())
        n_q = int(total_q) if total_q is not None else int(q.sum())
        if n_p <= 0 or n_q <= 0:
            return 0.0
        if p.shape != q.shape:
            raise ValueError(f"Shape mismatch: {p.shape} vs {q.shape}.")
        if n_p == n_q and (n_p + n_q) < _HLOG2H_LUT.size:
            ent_p = _entropy_bits_from_hist(p, n_p) if h_p_bits is None else float(h_p_bits)
            ent_q = _entropy_bits_from_hist(q, n_q) if h_q_bits is None else float(h_q_bits)
            mix_sum = n_p + n_q
            e_mix = math.log2(float(mix_sum)) - float(_HLOG2H_LUT[p + q].sum()) / float(mix_sum)
            jsd = e_mix - 0.5 * (ent_p + ent_q)
            if jsd <= 0.0:
                return 0.0
            if jsd >= 1.0:
                return 1.0
            return float(jsd)
        # Fallback for mismatched raw-chunk sizes or huge counts > LUT capacity
        return _phase6_jsd(p, q, already_normalized=False)

    return _phase6_jsd(p, q, already_normalized=already_normalized)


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
    """Exact drop-in Phase 8.6 equivalent to ``fast_extract_subsample_features``."""
    if sample_size is not None and sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")
    if isinstance(num_bins, bool) or num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

    arr = np.asarray(chunk)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}.")
    if arr.size > 0 and arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"Expected integer dtype, got {arr.dtype}.")

    t0 = time.perf_counter_ns()
    hist, sub_n = _subsample_and_bincount(
        arr, num_bins=num_bins, sample_size=sample_size, rng_or_seed=rng_or_seed
    )
    feats, _ = features_and_ent_from_histogram(
        hist,
        sub_n,
        num_bins=num_bins,
        inv_log2_bins=inv_log2_bins,
        include_freq_variance=include_freq_variance,
    )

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
