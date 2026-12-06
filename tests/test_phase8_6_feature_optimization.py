"""Phase 8.6 Feature Extraction Optimization Tests: Exact Numerical, Decision & Reuse Parity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.hybrid_strategy_aware_controller as hybrid_mod
import src.phase8_6_feature_extractor as p86_feat
from src.adaptive_controller import CONTEXT_DIM_6D
from src.data_generator import generate_chunks
from src.feature_extractor import extract_subsample_features as base_extract_subsample_features
from src.hybrid_strategy_aware_controller import (
    HybridControllerConfig,
    HybridStrategyAwareController,
)
from src.linucb import DisjointLinUCB, RewardNormalizer
from src.optimized_feature_extractor import (
    extract_collision_prob_only as p6_coll_only,
    fast_extract_subsample_features as p6_fast_sub,
    fast_jensen_shannon_divergence as p6_jsd,
)
from src.strategy_relevance_drift_detector import StrategyRelevanceDriftDetector


def _make_collision_chunk(
    num_bins: int,
    hot_fraction: float,
    n_elem: int = 2**15,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_hot = int(round(hot_fraction * n_elem))
    n_unif = n_elem - n_hot
    unif = rng.integers(0, num_bins, size=n_unif, dtype=np.int32)
    hot = np.zeros(n_hot, dtype=np.int32)
    arr = np.concatenate([unif, hot])
    rng.shuffle(arr)
    return arr


@pytest.mark.parametrize("num_bins", [256, 4096, 8192, 12288])
@pytest.mark.parametrize("workload", ["uniform", "moderate_skew", "extreme_skew", "rotating_dynamic"])
def test_feature_extractor_exact_numerical_parity(num_bins: int, workload: str) -> None:
    chunks = [
        ch
        for _, ch in generate_chunks(
            workload, chunk_elements=2**15, num_chunks=4, num_bins=num_bins, seed=3, dtype="int32"
        )
    ]
    prev_p_base = None
    prev_p_p6 = None
    prev_hist = None
    prev_ent = 0.0
    prev_n = 0

    for idx, ch in enumerate(chunks):
        s_base = np.random.SeedSequence([9, idx])
        s_p6 = np.random.SeedSequence([9, idx])
        s_p86_a = np.random.SeedSequence([9, idx])
        s_p86_b = np.random.SeedSequence([9, idx])
        s_p86_c = np.random.SeedSequence([9, idx])

        f_base, prev_p_base = base_extract_subsample_features(
            ch, num_bins=num_bins, sample_size=2**14, rng_or_seed=s_base, prev_probs=prev_p_base
        )
        f_p6, prev_p_p6 = p6_fast_sub(
            ch, num_bins=num_bins, sample_size=2**14, rng_or_seed=s_p6, prev_probs=prev_p_p6
        )
        f_p86_probs, probs_p86 = p86_feat.fast_extract_subsample_features(
            ch,
            num_bins=num_bins,
            sample_size=2**14,
            rng_or_seed=s_p86_a,
            prev_probs=None,
            return_probs=True,
        )
        f_p86_hist, hist = p86_feat.fast_extract_subsample_features(
            ch,
            num_bins=num_bins,
            sample_size=2**14,
            rng_or_seed=s_p86_b,
            return_probs=False,
        )
        coll_only_p6 = p6_coll_only(ch, num_bins=num_bins, sample_size=2**14, rng_or_seed=np.random.SeedSequence([9, idx]))
        coll_only_p86 = p86_feat.extract_collision_prob_only(ch, num_bins=num_bins, sample_size=2**14, rng_or_seed=s_p86_c)

        assert coll_only_p86 == pytest.approx(coll_only_p6, abs=1e-14, rel=1e-14)
        assert f_p86_hist["collision_prob"] == pytest.approx(f_base["collision_prob"], abs=1e-12, rel=1e-12)
        assert f_p86_hist["normalized_entropy"] == pytest.approx(f_base["normalized_entropy"], abs=1e-12, rel=1e-12)
        assert f_p86_hist["max_bin_share"] == pytest.approx(f_base["max_bin_share"], abs=1e-12, rel=1e-12)
        assert f_p86_hist["freq_variance"] == pytest.approx(f_base["freq_variance"], abs=1e-12, rel=1e-12)
        assert np.allclose(probs_p86, prev_p_p6, atol=1e-14)
        assert f_p86_probs["collision_prob"] == pytest.approx(f_p6["collision_prob"], abs=1e-14)

        curr_n = int(hist.sum())
        curr_ent = float(f_p86_hist["normalized_entropy"]) * float(np.log2(float(num_bins)))
        if prev_hist is not None:
            jsd_lut = p86_feat.fast_jensen_shannon_divergence(
                prev_hist,
                hist,
                is_counts=True,
                h_p_bits=prev_ent,
                h_q_bits=curr_ent,
                total_p=prev_n,
                total_q=curr_n,
            )
            assert jsd_lut == pytest.approx(f_base["jsd_prev"], abs=1e-12)
            assert jsd_lut == pytest.approx(f_p6["jsd_prev"], abs=1e-12)
        prev_hist = hist
        prev_ent = curr_ent
        prev_n = curr_n


def test_jsd_mismatched_and_large_count_fallback_and_validation_parity() -> None:
    c_small = np.array([0, 1, 2, 0, 1], dtype=np.int32)
    c_larger = np.arange(50, dtype=np.int32) % 16
    _, h_small, n_small = p86_feat.extract_collision_and_histogram(c_small, num_bins=16, sample_size=100)
    _, h_larger, n_larger = p86_feat.extract_collision_and_histogram(c_larger, num_bins=16, sample_size=100)

    jsd_fallback = p86_feat.fast_jensen_shannon_divergence(
        h_small, h_larger, is_counts=True, total_p=n_small, total_q=n_larger
    )
    jsd_ref = p6_jsd(h_small.astype(np.float64) / n_small, h_larger.astype(np.float64) / n_larger, already_normalized=True)
    assert jsd_fallback == pytest.approx(jsd_ref, abs=1e-12)

    # Mismatched empty chunk
    assert p86_feat.fast_jensen_shannon_divergence(np.zeros(16), h_small, is_counts=True) == 0.0

    # Validation parity with Phase 6
    for bad in (np.array([-1, 0], dtype=np.int32), np.array([0, 16], dtype=np.int32), np.array([1.0, 2.0])):
        with pytest.raises(ValueError):
            p86_feat.fast_extract_subsample_features(bad, num_bins=16)


@pytest.mark.parametrize("enable_detector", [False, True])
def test_controller_decision_and_bandit_parity_across_tiers(enable_detector: bool) -> None:
    unif = next(generate_chunks("uniform", 1, 2**15, 12288, seed=2, dtype="int32"))[1]
    gray_a = _make_collision_chunk(12288, hot_fraction=0.028, seed=5)
    gray_b = _make_collision_chunk(12288, hot_fraction=0.032, seed=6)
    skew = next(generate_chunks("extreme_skew", 1, 2**15, 12288, seed=2, dtype="int32"))[1]
    stream = [unif, gray_a, gray_b, skew, gray_a, unif]

    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(
            enable_drift_detector=enable_detector,
            enable_arm2_masking=True,
            linucb_alpha=0.25,
        ),
        seed=13,
    )
    # Build independent Phase 1/6 reference pipeline
    lin_ref = DisjointLinUCB(
        num_arms=3,
        context_dim=CONTEXT_DIM_6D,
        alpha=0.25,
        reg_lambda=1.0,
        standardize=True,
        enable_alpha_boost=False,
        enable_decay=False,
        tie_break_order=(0, 1, 2),
    )
    rn_ref = RewardNormalizer(use_running_bounds=True)
    det_ref = StrategyRelevanceDriftDetector(num_bins=12288, seed=13) if enable_detector else None

    prev_p = None
    for idx, ch in enumerate(stream):
        dec = ctrl.select_for_chunk(ch)
        feats_b, probs_b = p6_fast_sub(
            ch,
            num_bins=12288,
            sample_size=ctrl.config.sample_size,
            rng_or_seed=np.random.SeedSequence([13, idx]),
            prev_probs=prev_p,
            include_freq_variance=False,
        )
        coll_b = float(feats_b["collision_prob"])
        assert dec.collision_prob == pytest.approx(coll_b, abs=1e-12)

        if det_ref is not None:
            dr = det_ref.update(probs_b, is_probs=True)
            assert dec.drift_detected == dr.drift_detected
            assert dec.strategy_relevant_drift == dr.strategy_relevant
            assert ctrl.drift_detector.reference_signature.collision_prob == pytest.approx(
                det_ref.reference_signature.collision_prob, abs=1e-12
            )

        in_gray = ctrl.calibration.gray_zone_low <= coll_b <= ctrl.calibration.gray_zone_high
        if in_gray:
            ctx_b = np.array(
                [1.0, coll_b, feats_b["normalized_entropy"], feats_b["max_bin_share"], feats_b["jsd_prev"], float(np.log2(12288.0))],
                dtype=np.float64,
            )
            _, info_b = lin_ref.select_arm(ctx_b, drift_flag=False)
            eligible = (0, 1)
            ref_arm = max(eligible, key=lambda a: info_b.scores[a])
            assert dec.used_bandit is True
            assert dec.chosen_arm == ref_arm
            assert np.allclose(ctrl.bandit._scores_buf, np.asarray(info_b.scores), atol=1e-10)
            lin_ref.update(ref_arm, rn_ref.compute_reward(kernel_ms=0.16), context=ctx_b)
        else:
            ref_arm = 0 if coll_b < ctrl.calibration.rule_coll_cutoff else 1
            assert dec.used_bandit is False
            assert dec.chosen_arm == ref_arm

        # Phase 8.1 vs Phase 8.3/8.6 prev tracking difference in detector_disabled Tier 2
        if enable_detector or in_gray:
            prev_p = probs_b
        ctrl.observe_feedback(dec, kernel_ms=0.16)

    assert np.allclose(ctrl.bandit.A, lin_ref.A, atol=1e-10)
    assert np.allclose(ctrl.bandit.b, lin_ref.b, atol=1e-10)


def test_single_pass_histogram_reuse_in_detector_disabled_gray_zone_and_tier0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"coll_hist": 0, "full_hist": 0, "jsd": 0}
    orig_coll_hist = hybrid_mod.extract_collision_and_histogram
    orig_feats_hist = hybrid_mod.features_and_ent_from_histogram
    orig_jsd = hybrid_mod.fast_jensen_shannon_divergence

    def wrap_ch(*args, **kwargs):
        calls["coll_hist"] += 1
        return orig_coll_hist(*args, **kwargs)

    def wrap_fh(*args, **kwargs):
        calls["full_hist"] += 1
        return orig_feats_hist(*args, **kwargs)

    def wrap_jsd(*args, **kwargs):
        calls["jsd"] += 1
        return orig_jsd(*args, **kwargs)

    monkeypatch.setattr(hybrid_mod, "extract_collision_and_histogram", wrap_ch)
    monkeypatch.setattr(hybrid_mod, "features_and_ent_from_histogram", wrap_fh)
    monkeypatch.setattr(hybrid_mod, "fast_jensen_shannon_divergence", wrap_jsd)

    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(enable_drift_detector=False),
        seed=4,
    )
    unif = next(generate_chunks("uniform", 1, 2**15, 12288, seed=2, dtype="int32"))[1]
    gray = _make_collision_chunk(12288, hot_fraction=0.03, seed=7)
    stream = [unif, gray, gray, unif]  # 2 Tier-2 chunks, 2 Tier-3 chunks

    for ch in stream:
        d = ctrl.select_for_chunk(ch)
        ctrl.observe_feedback(d, kernel_ms=0.15)

    # Strictly 1 subsampling histogram per chunk (even in gray zone!), lazy features & JSD only in Tier 3
    assert ctrl.subsample_extract_count == 4
    assert calls["coll_hist"] == 4
    assert calls["full_hist"] == 2
    assert calls["jsd"] == 1  # Second gray chunk reuses first gray chunk's cached histogram

    # Tier 0 bypasses all feature extraction completely
    ctrl_t0 = HybridStrategyAwareController(
        num_bins=256,
        config=HybridControllerConfig(enable_drift_detector=True),
        seed=4,
    )
    ch_256 = np.arange(256, dtype=np.int32)
    for _ in range(4):
        d0 = ctrl_t0.select_for_chunk(ch_256)
        assert d0.tier_used == 0
        ctrl_t0.observe_feedback(d0, kernel_ms=0.04)
    assert ctrl_t0.subsample_extract_count == 0
    assert calls["coll_hist"] == 4
