"""Pytest suite for Phase 2 dataset generation and validation metrics."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHUNKS, N, NUM_BINS, PATTERNS, SEED
from src.data_generator import generate_dataset
from src.validate_data import (
    collision_probability,
    compute_histogram,
    compute_probabilities,
    jensen_shannon_divergence,
    normalized_entropy,
    shannon_entropy,
)


def _dataframe_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 digest of DataFrame bytes."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


@pytest.mark.parametrize("pattern", PATTERNS)
def test_reproducibility_sha256(pattern: str) -> None:
    """Same seed produces identical SHA-256; different seed produces different hash."""
    df_a = generate_dataset(pattern, n=10_000, num_bins=NUM_BINS, chunks=10, seed=SEED)
    df_b = generate_dataset(pattern, n=10_000, num_bins=NUM_BINS, chunks=10, seed=SEED)
    df_diff = generate_dataset(pattern, n=10_000, num_bins=NUM_BINS, chunks=10, seed=SEED + 1)

    assert _dataframe_sha256(df_a) == _dataframe_sha256(df_b)
    assert _dataframe_sha256(df_a) != _dataframe_sha256(df_diff)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_shapes_ranges_and_chunk_sizes(pattern: str) -> None:
    """Verify exact shape, column names, value bounds, and equal chunk sizes."""
    n_rows = 20_000
    n_chunks = 10
    df = generate_dataset(pattern, n=n_rows, num_bins=NUM_BINS, chunks=n_chunks, seed=SEED)

    assert df.shape == (n_rows, 2)
    assert list(df.columns) == ["chunk_id", "value"]
    assert df["value"].min() >= 0
    assert df["value"].max() <= NUM_BINS - 1
    assert sorted(df["chunk_id"].unique().tolist()) == list(range(n_chunks))
    counts = df["chunk_id"].value_counts()
    assert (counts == (n_rows // n_chunks)).all()


def test_indivisible_n_raises_value_error() -> None:
    """Verify non-divisible n and chunks fails loudly with ValueError."""
    with pytest.raises(ValueError, match="divisible"):
        generate_dataset("uniform", n=100, num_bins=NUM_BINS, chunks=7, seed=SEED)


def test_collision_probability_and_entropy_ordering() -> None:
    """Verify collision probability rises and normalized entropy falls with skew."""
    n_rows = 40_000
    coll = {}
    ent = {}
    for pattern in ("uniform", "moderate_skew", "extreme_skew"):
        df = generate_dataset(pattern, n=n_rows, num_bins=NUM_BINS, chunks=CHUNKS, seed=SEED)
        probs = compute_probabilities(compute_histogram(df["value"].to_numpy(), num_bins=NUM_BINS))
        coll[pattern] = collision_probability(probs)
        ent[pattern] = normalized_entropy(probs, num_bins=NUM_BINS)

    assert coll["uniform"] < coll["moderate_skew"] < coll["extreme_skew"]
    assert ent["uniform"] > ent["moderate_skew"] > ent["extreme_skew"]


def test_dynamic_skew_dominant_bin_rotates_every_chunk() -> None:
    """Consecutive chunks in dynamic_skew must have distinct dominant bins."""
    df = generate_dataset("dynamic_skew", n=N, num_bins=NUM_BINS, chunks=CHUNKS, seed=SEED)
    dominant_bins = []
    for chunk_id in range(CHUNKS):
        vals = df.loc[df["chunk_id"] == chunk_id, "value"].to_numpy()
        hist = compute_histogram(vals, num_bins=NUM_BINS)
        dominant_bins.append(int(np.argmax(hist)))

    for idx in range(1, len(dominant_bins)):
        assert dominant_bins[idx] != dominant_bins[idx - 1]


def test_metric_sanity_properties() -> None:
    """Verify JSD identity/disjoint bounds, uniform entropy, and zero-safe NaN freedom."""
    p = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
    assert jensen_shannon_divergence(p, p) == pytest.approx(0.0, abs=1e-12)

    d1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d2 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    assert jensen_shannon_divergence(d1, d2) == pytest.approx(1.0, abs=1e-12)
    assert not np.isnan(jensen_shannon_divergence(d1, d2))

    uniform_probs = np.full(NUM_BINS, 1.0 / NUM_BINS, dtype=np.float64)
    assert shannon_entropy(uniform_probs) == pytest.approx(np.log2(NUM_BINS), abs=1e-12)
    assert normalized_entropy(uniform_probs, num_bins=NUM_BINS) == pytest.approx(1.0, abs=1e-12)
