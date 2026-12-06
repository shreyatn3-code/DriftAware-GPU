"""Phase 8.7 Sampling & Histogram Construction Tests."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.phase8_6_feature_extractor as p86_feat
import src.phase8_7_sampling_histogram as p87
from src.data_generator import generate_chunks
from src.hybrid_strategy_aware_controller import (
    HybridControllerConfig,
    HybridStrategyAwareController,
)


@pytest.mark.parametrize("num_bins", [256, 4096, 8192, 12288])
@pytest.mark.parametrize("workload", ["uniform", "moderate_skew", "extreme_skew", "rotating_dynamic"])
def test_histogram_and_scalar_parity_with_phase86(num_bins: int, workload: str) -> None:
    chunks = [
        ch
        for _, ch in generate_chunks(
            workload, chunk_elements=2**16, num_chunks=4, num_bins=num_bins, seed=5, dtype="int32"
        )
    ]
    inv_l2b = 1.0 / math.log2(float(num_bins))
    for idx, ch in enumerate(chunks):
        c86, h86, n86 = p86_feat.extract_collision_and_histogram(
            ch, num_bins=num_bins, sample_size=2**14, rng_or_seed=np.random.SeedSequence([11, idx])
        )
        c87, h87, n87 = p87.sample_collision_and_hist_fast(
            ch, num_bins=num_bins, sample_size=2**14, rng_or_seed=np.random.SeedSequence([11, idx])
        )
        assert n87 == n86
        assert c87 == pytest.approx(c86, abs=0.0)
        assert np.array_equal(h87, h86)

        f86, _ = p86_feat.fast_extract_subsample_features(
            ch,
            num_bins=num_bins,
            sample_size=2**14,
            rng_or_seed=np.random.SeedSequence([11, idx]),
            include_freq_variance=False,
            inv_log2_bins=inv_l2b,
            return_probs=False,
        )
        co, ne, ms, eb, h_s, sub_n = p87.sample_histogram_and_stats_fast(
            ch,
            num_bins=num_bins,
            sample_size=2**14,
            rng_or_seed=np.random.SeedSequence([11, idx]),
            inv_log2_bins=inv_l2b,
        )
        assert sub_n == n86
        assert np.array_equal(h_s, h86)
        assert co == pytest.approx(f86["collision_prob"], abs=0.0)
        assert ne == pytest.approx(f86["normalized_entropy"], abs=1e-15)
        assert ms == pytest.approx(f86["max_bin_share"], abs=0.0)
        assert eb == pytest.approx(ne * math.log2(float(num_bins)), abs=1e-14)


def test_seed_reproducibility_edge_cases_and_bounds() -> None:
    ch = np.arange(50_000, dtype=np.int32) % 256
    r1 = p87.sample_histogram_and_stats_fast(ch, 256, 16384, np.random.SeedSequence([7, 3]), 1.0 / 8.0)
    r2 = p87.sample_histogram_and_stats_fast(ch, 256, 16384, np.random.SeedSequence([7, 3]), 1.0 / 8.0)
    assert r1[:4] == r2[:4]
    assert np.array_equal(r1[4], r2[4])

    # Empty array & small array (arr.size < sample_size) & unsigned uint32 dtype
    empty = np.array([], dtype=np.int32)
    ce, ne_e, mse, ebe, he, sne = p87.sample_histogram_and_stats_fast(empty, 256, 16384, None, 1.0 / 8.0)
    assert (ce, ne_e, mse, ebe, sne) == (0.0, 0.0, 0.0, 0.0, 0)
    assert he.shape == (256,) and int(he.sum()) == 0

    small_u32 = np.array([1, 2, 2, 5, 5, 5], dtype=np.uint32)
    f86_s, h86_s = p86_feat.fast_extract_subsample_features(small_u32, num_bins=16, sample_size=16384, return_probs=False)
    cs, nes, mss, _, hs, ns = p87.sample_histogram_and_stats_fast(small_u32, 16, 16384, None, 0.25)
    assert ns == 6 and np.array_equal(hs, h86_s)
    assert cs == pytest.approx(f86_s["collision_prob"], abs=1e-15)
    assert nes == pytest.approx(f86_s["normalized_entropy"], abs=1e-15)
    assert mss == pytest.approx(f86_s["max_bin_share"], abs=1e-15)

    # Full-chunk / large sample fallback (> DEFAULT_LUT_MAX_COUNT)
    large_bins = np.arange(40_000, dtype=np.int32) % 256
    fl, hl = p86_feat.fast_extract_subsample_features(large_bins, num_bins=256, sample_size=None, return_probs=False)
    cl, nel, msl, _, h87_l, snl = p87.sample_histogram_and_stats_fast(large_bins, 256, None, None, 1.0 / 8.0)
    assert snl == 40_000 and np.array_equal(h87_l, hl)
    assert cl == pytest.approx(fl["collision_prob"], abs=1e-14)
    assert nel == pytest.approx(fl["normalized_entropy"], abs=1e-14)

    # C-pass negative & out-of-range ValueError checks
    for bad in (np.array([-1, 0, 2], dtype=np.int32), np.array([0, 256], dtype=np.int32)):
        with pytest.raises(ValueError):
            p87.extract_collision_and_histogram(bad, num_bins=256)
        with pytest.raises(ValueError):
            p87.fast_extract_subsample_features(bad, num_bins=256)


@pytest.mark.parametrize("enable_detector", [False, True])
def test_controller_reproducibility_and_unseeded_path(enable_detector: bool) -> None:
    chunks = [
        ch
        for _, ch in generate_chunks(
            "scheduled_dynamic", chunk_elements=2**15, num_chunks=12, num_bins=12288, seed=3, dtype="int32"
        )
    ]
    c1 = HybridStrategyAwareController(
        num_bins=12288, config=HybridControllerConfig(enable_drift_detector=enable_detector), seed=19
    )
    c2 = HybridStrategyAwareController(
        num_bins=12288, config=HybridControllerConfig(enable_drift_detector=enable_detector), seed=19
    )
    for ch in chunks:
        d1 = c1.select_for_chunk(ch)
        d2 = c2.select_for_chunk(ch)
        assert d1.chosen_arm == d2.chosen_arm
        assert d1.decision_reason == d2.decision_reason
        assert d1.collision_prob == pytest.approx(d2.collision_prob, abs=0.0)
        assert d1.drift_detected == d2.drift_detected
        assert d1.strategy_relevant_drift == d2.strategy_relevant_drift
        c1.observe_feedback(d1, kernel_ms=0.14)
        c2.observe_feedback(d2, kernel_ms=0.14)

    # Unseeded generator reuse executes cleanly across chunks
    c_none = HybridStrategyAwareController(
        num_bins=12288, config=HybridControllerConfig(enable_drift_detector=enable_detector), seed=None
    )
    assert c_none._unseeded_rng is not None
    for ch in chunks[:4]:
        dn = c_none.select_for_chunk(ch)
        assert dn.chosen_arm in (0, 1)
        c_none.observe_feedback(dn, kernel_ms=0.14)
