"""Tests for Stage C.5 cheap subsample features, lagged context, and subsample JSD calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EXPERIMENT_SEED_TEST, EXPERIMENT_SEED_TUNING
from src.data_generator import generate_chunks
from src.drift_detector import (
    DEFAULT_JSD_THRESHOLD,
    DEFAULT_SUBSAMPLE_JSD_THRESHOLD,
    FULL_CHUNK_JSD_THRESHOLD,
    JSDDriftDetector,
    SUBSAMPLE_JSD_THRESHOLDS,
    calibrate_jsd_threshold,
)
from src.feature_extractor import (
    DEFAULT_SUBSAMPLE_SIZE,
    SUPPORTED_SUBSAMPLE_SIZES,
    ChunkFeatureExtractor,
    extract_chunk_features,
    extract_subsample_features,
)


@pytest.mark.parametrize("sample_size", SUPPORTED_SUBSAMPLE_SIZES)
def test_subsample_features_determinism_and_timing(sample_size: int) -> None:
    """Subsample extraction must be deterministic for a seed and record extraction_time_ms."""
    _, chunk = next(
        generate_chunks("moderate_skew", chunk_elements=2**17, num_chunks=1, num_bins=256, seed=1)
    )
    f1, p1 = extract_subsample_features(chunk, num_bins=256, sample_size=sample_size, rng_or_seed=99)
    f2, p2 = extract_subsample_features(chunk, num_bins=256, sample_size=sample_size, rng_or_seed=99)
    f_diff, _ = extract_subsample_features(chunk, num_bins=256, sample_size=sample_size, rng_or_seed=100)

    assert np.array_equal(p1, p2)
    for key in ("max_bin_share", "normalized_entropy", "collision_prob", "freq_variance", "jsd_prev"):
        assert f1[key] == f2[key]
    assert f1["extraction_time_ms"] >= 0.0
    assert isinstance(f1["extraction_time_ms"], float)
    assert f1["collision_prob"] != f_diff["collision_prob"] or not np.array_equal(p1, p2)


def test_subsample_features_4096_bins_uint16_and_accuracy() -> None:
    """Subsampling supports num_bins=4096, uint16, and tracks full-chunk collision closely."""
    rng = np.random.default_rng(7)
    ranks = np.arange(1, 4097, dtype=np.float64)
    probs = (1.0 / np.power(ranks, 1.2))
    probs /= probs.sum()
    chunk = rng.choice(4096, size=2**17, replace=True, p=probs).astype(np.uint16)

    full_f, _ = extract_chunk_features(chunk, num_bins=4096)
    sub_f, sub_p = extract_subsample_features(
        chunk, num_bins=4096, sample_size=DEFAULT_SUBSAMPLE_SIZE, rng_or_seed=1
    )
    assert sub_p.shape == (4096,)
    assert abs(sub_f["collision_prob"] - full_f["collision_prob"]) < 0.015
    assert abs(sub_f["normalized_entropy"] - full_f["normalized_entropy"]) < 0.02


def test_lagged_mode_never_touches_chunk_t_data() -> None:
    """Lagged context for chunk t must depend strictly on chunks 0..t-1 and ignore chunk t."""
    ext_a = ChunkFeatureExtractor(num_bins=256, mode="lagged", sample_size=2**12, seed=5)
    ext_b = ChunkFeatureExtractor(num_bins=256, mode="lagged", sample_size=2**12, seed=5)

    # Chunk 0 prior context without supplying chunk 0 at all
    prior_ctx = ext_a.get_lagged_context()
    assert prior_ctx["collision_prob"] == pytest.approx(1.0 / 256.0)
    assert prior_ctx["normalized_entropy"] == pytest.approx(1.0)

    rng = np.random.default_rng(11)
    shared_c0 = rng.integers(0, 256, size=8192, dtype=np.int32)
    chunk1_uniform = rng.integers(0, 256, size=8192, dtype=np.int32)
    chunk1_extreme = np.zeros(8192, dtype=np.int32)

    # Step 0: observe shared_c0; returned context is the uniform prior
    ctx0_a, _ = ext_a.extract(shared_c0)
    ctx0_b, _ = ext_b.extract(shared_c0)
    assert ctx0_a == ctx0_b == prior_ctx

    # Step 1: chunk 1 differs maximally, yet context returned for chunk 1 must be identical
    ctx1_a, _ = ext_a.extract(chunk1_uniform)
    ctx1_b, _ = ext_b.extract(chunk1_extreme)
    for key in ("max_bin_share", "normalized_entropy", "collision_prob", "freq_variance", "jsd_prev"):
        assert ctx1_a[key] == ctx1_b[key]
    assert ctx1_a["collision_prob"] == pytest.approx(1.0 / 256.0, abs=0.005)

    # Direct lagged-context retrieval without passing chunk 2 data at all
    ctx2_no_data = ext_a.get_lagged_context()
    assert ctx2_no_data["collision_prob"] == pytest.approx(1.0 / 256.0, abs=0.005)


def test_threshold_constants_and_subsample_seed2_drift_detection() -> None:
    """Verify separate full vs subsample constants and seed=2 drift detection at 2**14."""
    assert FULL_CHUNK_JSD_THRESHOLD == DEFAULT_JSD_THRESHOLD
    assert DEFAULT_SUBSAMPLE_JSD_THRESHOLD == SUBSAMPLE_JSD_THRESHOLDS[DEFAULT_SUBSAMPLE_SIZE]
    assert DEFAULT_SUBSAMPLE_JSD_THRESHOLD != FULL_CHUNK_JSD_THRESHOLD

    sched_seed1 = list(
        generate_chunks(
            "scheduled_dynamic",
            chunk_elements=2**17,
            num_chunks=40,
            num_bins=256,
            seed=EXPERIMENT_SEED_TUNING,
        )
    )
    calibrated, stats = calibrate_jsd_threshold(
        sched_seed1, boundary_chunks=[10, 20, 30], num_bins=256, sample_size=2**14, seed=1
    )
    assert stats["max_stationary"] < calibrated < stats["min_transition"]

    det = JSDDriftDetector(
        num_bins=256,
        threshold=DEFAULT_SUBSAMPLE_JSD_THRESHOLD,
        sample_size=DEFAULT_SUBSAMPLE_SIZE,
        seed=EXPERIMENT_SEED_TEST,
    )
    flags = [
        cid
        for cid, arr in generate_chunks(
            "scheduled_dynamic",
            chunk_elements=2**17,
            num_chunks=40,
            num_bins=256,
            seed=EXPERIMENT_SEED_TEST,
        )
        if det.update(arr).drift_flag
    ]
    assert flags == [10, 20, 30]
