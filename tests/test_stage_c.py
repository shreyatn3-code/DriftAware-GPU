"""Tests for Stage C modules: cpu_baseline, feature_extractor, contention_estimator, drift_detector."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EXPERIMENT_SEED_TEST, EXPERIMENT_SEED_TUNING
from src.contention_estimator import estimate_contention
from src.cpu_baseline import cpu_histogram_bincount, cpu_histogram_loop
from src.data_generator import generate_chunks
from src.drift_detector import DEFAULT_JSD_THRESHOLD, JSDDriftDetector
from src.feature_extractor import ChunkFeatureExtractor, extract_chunk_features
from src.validate_data import (
    collision_probability,
    compute_histogram,
    compute_probabilities,
    normalized_entropy,
)


@pytest.mark.parametrize("dtype", [np.int32, np.uint8, np.uint16, np.int64])
def test_cpu_baseline_matches_loop_across_dtypes(dtype: np.dtype) -> None:
    """cpu_histogram_bincount must match cpu_histogram_loop and satisfy sum(H)==N."""
    rng = np.random.default_rng(123)
    arr = rng.integers(0, 256, size=512, dtype=np.int64).astype(dtype)
    h_bin = cpu_histogram_bincount(arr, num_bins=256)
    h_loop = cpu_histogram_loop(arr, num_bins=256)
    assert np.array_equal(h_bin, h_loop)
    assert int(h_bin.sum()) == len(arr)


def test_cpu_baseline_4096_bins_and_empty_array() -> None:
    """CPU reference must handle empty arrays and arbitrary num_bins like 4096."""
    empty = np.array([], dtype=np.int32)
    h_empty = cpu_histogram_bincount(empty, num_bins=4096)
    assert h_empty.shape == (4096,)
    assert int(h_empty.sum()) == 0
    assert np.array_equal(h_empty, cpu_histogram_loop(empty, num_bins=4096))

    arr_4096 = np.array([0, 1024, 4095, 4095], dtype=np.uint16)
    h_4096 = cpu_histogram_bincount(arr_4096, num_bins=4096)
    assert h_4096.shape == (4096,)
    assert int(h_4096.sum()) == 4
    assert h_4096[4095] == 2


@pytest.mark.parametrize(
    "bad_values,num_bins",
    [
        (np.array([-1, 0, 5], dtype=np.int32), 256),
        (np.array([0, 256], dtype=np.int32), 256),
        (np.array([0, 4096], dtype=np.uint16), 4096),
        (np.array([0.5, 1.5], dtype=np.float64), 256),
    ],
)
def test_cpu_baseline_rejects_invalid_values(bad_values: np.ndarray, num_bins: int) -> None:
    """Out-of-range or non-integer values must raise ValueError."""
    with pytest.raises(ValueError):
        cpu_histogram_bincount(bad_values, num_bins=num_bins)
    with pytest.raises(ValueError):
        cpu_histogram_loop(bad_values, num_bins=num_bins)


@pytest.mark.parametrize(
    "num_bins,dtype",
    [
        (64, np.uint8),
        (256, np.int32),
        (4096, np.uint16),
        (4096, np.int32),
    ],
)
def test_feature_extractor_arbitrary_bins_and_dtypes(num_bins: int, dtype: np.dtype) -> None:
    """Feature extractor must work for any num_bins (no hardcoded 256) and dtypes."""
    arr = np.arange(num_bins, dtype=np.int64).astype(dtype)
    extractor = ChunkFeatureExtractor(num_bins=num_bins)
    feats, probs = extractor.extract(arr)

    expected_probs = compute_probabilities(compute_histogram(arr, num_bins=num_bins))
    assert probs.shape == (num_bins,)
    assert feats["collision_prob"] == pytest.approx(collision_probability(expected_probs))
    assert feats["normalized_entropy"] == pytest.approx(
        normalized_entropy(expected_probs, num_bins=num_bins)
    )
    assert feats["max_bin_share"] == pytest.approx(1.0 / num_bins)
    assert feats["freq_variance"] == pytest.approx(0.0, abs=1e-12)
    assert feats["jsd_prev"] == 0.0

    skewed = np.zeros(num_bins, dtype=np.int64).astype(dtype)
    feats2, _ = extractor.extract(skewed)
    assert feats2["collision_prob"] == pytest.approx(1.0)
    assert feats2["jsd_prev"] > 0.5


def test_feature_extractor_empty_chunk() -> None:
    """Empty chunk returns safe zero features without NaNs."""
    feats, probs = extract_chunk_features(np.array([], dtype=np.int32), num_bins=512)
    assert probs.shape == (512,)
    assert all(v == 0.0 for v in feats.values())


def test_contention_estimator_proxy_bounds_and_docstring() -> None:
    """Contention estimator maps uniform->0, single-bin->1, and documents proxy nature."""
    assert "statistical proxy" in (estimate_contention.__doc__ or "").lower()

    unif = np.arange(4096, dtype=np.uint16)
    res_u = estimate_contention(unif, num_bins=4096)
    assert res_u["collision_prob"] == pytest.approx(1.0 / 4096.0)
    assert res_u["contention_score"] == pytest.approx(0.0, abs=1e-12)

    hot = np.full(1024, 7, dtype=np.int32)
    res_h = estimate_contention(hot, num_bins=4096)
    assert res_h["collision_prob"] == pytest.approx(1.0)
    assert res_h["contention_score"] == pytest.approx(1.0)
    assert res_h["effective_active_bins"] == pytest.approx(1.0)


def test_drift_detector_basic_transitions() -> None:
    """Verify uniform->uniform (no drift), uniform->extreme (drift), and hot-bin rotation (drift)."""
    det = JSDDriftDetector(num_bins=256, threshold=DEFAULT_JSD_THRESHOLD)
    gen_u = list(
        generate_chunks("uniform", chunk_elements=16_384, num_chunks=3, num_bins=256, seed=1)
    )
    r0 = det.update(gen_u[0][1])
    r1 = det.update(gen_u[1][1])
    assert r0.drift_flag is False
    assert r1.drift_flag is False

    _, extreme_chunk = next(
        generate_chunks("extreme_skew", chunk_elements=16_384, num_chunks=1, num_bins=256, seed=1)
    )
    r_ext = det.update(extreme_chunk)
    assert r_ext.drift_flag is True
    assert r_ext.score > DEFAULT_JSD_THRESHOLD

    det_rot = JSDDriftDetector(num_bins=256, threshold=DEFAULT_JSD_THRESHOLD)
    rot_flags = []
    for cid, arr in generate_chunks(
        "rotating_dynamic", chunk_elements=16_384, num_chunks=5, num_bins=256, seed=1
    ):
        res = det_rot.update(arr)
        if cid > 0:
            rot_flags.append(res.drift_flag)
    assert all(rot_flags)


@pytest.mark.parametrize("seed", [EXPERIMENT_SEED_TUNING, EXPERIMENT_SEED_TEST])
def test_drift_detector_scheduled_dynamic_boundaries(seed: int) -> None:
    """Scheduled dynamic workload must flag exact phase boundaries 10, 20, 30 with zero false positives."""
    det = JSDDriftDetector(num_bins=256, threshold=DEFAULT_JSD_THRESHOLD)
    flagged_chunks = []
    for cid, arr in generate_chunks(
        "scheduled_dynamic", chunk_elements=32_768, num_chunks=40, num_bins=256, seed=seed
    ):
        res = det.update(arr)
        if res.drift_flag:
            flagged_chunks.append(cid)

    assert flagged_chunks == [10, 20, 30]
