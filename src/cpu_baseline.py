"""CPU reference histogram implementations for DriftAware GPU."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Union

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import NUM_BINS


def _validate_and_prepare_array(
    values: Union[np.ndarray, Iterable[int]], num_bins: int
) -> np.ndarray:
    """Validate input array values lie in ``[0, num_bins - 1]`` and return 1D int64 view/array."""
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}.")

    arr = np.asarray(values)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim != 1:
        raise ValueError(f"Expected a 1D array of bin indices, got shape {arr.shape}.")

    if arr.size == 0:
        return np.empty(0, dtype=np.int64)

    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Expected integer dtype for histogram values, got {arr.dtype}.")

    min_val = int(arr.min())
    max_val = int(arr.max())
    if min_val < 0 or max_val >= num_bins:
        raise ValueError(
            f"Input values must lie in [0, {num_bins - 1}], got [{min_val}, {max_val}]."
        )
    return arr.astype(np.int64, copy=False)


def cpu_histogram_bincount(
    values: Union[np.ndarray, Iterable[int]],
    num_bins: int = NUM_BINS,
) -> np.ndarray:
    """Compute exact CPU reference histogram using ``np.bincount``.

    Handles empty arrays, validates bounds ``[0, num_bins - 1]``, supports
    ``uint8``, ``uint16``, ``int32``, and ``int64`` inputs, and asserts ``sum(H) == N``.
    """
    arr = _validate_and_prepare_array(values, num_bins=num_bins)
    if arr.size == 0:
        hist = np.zeros(num_bins, dtype=np.int64)
    else:
        hist = np.bincount(arr, minlength=num_bins).astype(np.int64)
    assert int(hist.sum()) == int(arr.size), (
        f"Histogram sum mismatch: {int(hist.sum())} != {int(arr.size)}"
    )
    return hist


def cpu_histogram_loop(
    values: Union[np.ndarray, Iterable[int]],
    num_bins: int = NUM_BINS,
) -> np.ndarray:
    """Slow pure-Python loop histogram reference for small-array cross-checks in tests."""
    arr = _validate_and_prepare_array(values, num_bins=num_bins)
    counts = [0] * num_bins
    for val in arr.tolist():
        counts[val] += 1
    hist = np.asarray(counts, dtype=np.int64)
    assert int(hist.sum()) == int(arr.size), (
        f"Histogram sum mismatch: {int(hist.sum())} != {int(arr.size)}"
    )
    return hist


def main() -> None:
    """Run a quick self-check comparing bincount and loop CPU references."""
    sample = np.array([0, 1, 1, 2, 255, 255, 255], dtype=np.int32)
    h_bin = cpu_histogram_bincount(sample, num_bins=256)
    h_loop = cpu_histogram_loop(sample, num_bins=256)
    assert np.array_equal(h_bin, h_loop)
    print(f"CPU reference self-check passed: N={len(sample)}, sum(H)={int(h_bin.sum())}")


if __name__ == "__main__":
    main()
