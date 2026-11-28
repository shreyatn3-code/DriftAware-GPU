"""Unit tests for Phase 2 dashboard data and metric helper functions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.phase2_dashboard import cached_generate_and_analyze


def test_cached_generate_and_analyze_outputs() -> None:
    """Verify dashboard helper generates expected shapes, metrics, and probability matrix."""
    df, metrics_df, prob_matrix = cached_generate_and_analyze(
        pattern="dynamic_skew",
        n_rows=4_000,
        num_bins=64,
        chunks=4,
        seed=42,
    )

    assert df.shape == (4_000, 2)
    assert list(df.columns) == ["chunk_id", "value"]
    assert metrics_df.shape[0] == 4
    assert {
        "chunk_id",
        "max_bin_share",
        "top3_share",
        "shannon_entropy",
        "normalized_entropy",
        "collision_prob",
        "jsd_prev",
    }.issubset(set(metrics_df.columns))
    assert prob_matrix.shape == (4, 64)
    assert np.allclose(prob_matrix.sum(axis=1), 1.0, atol=1e-9)
    assert float(metrics_df.loc[metrics_df["chunk_id"] == 0, "jsd_prev"].iloc[0]) == 0.0
    assert float(metrics_df.loc[metrics_df["chunk_id"] == 1, "jsd_prev"].iloc[0]) > 0.1
