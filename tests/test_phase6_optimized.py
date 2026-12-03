"""Phase 6 verification tests: numerical equivalence, LinUCB/JSD parity, gating, and no-leakage."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_controller import (
    ALL_TIE_BREAK_ORDERS,
    CONTEXT_DIM_6D,
    TunedSeed1Params,
    evaluate_policy_stream,
)
from src.data_generator import generate_chunks
from src.drift_detector import JSDDriftDetector
from src.feature_extractor import ChunkFeatureExtractor, extract_chunk_features, extract_subsample_features
from src.linucb import CONTEXT_DIM, DisjointLinUCB, RewardNormalizer
from src.optimized_drift_detector import OptimizedJSDDriftDetector
from src.optimized_feature_extractor import (
    OptimizedChunkFeatureExtractor,
    extract_collision_prob_only,
    fast_compute_histogram,
    fast_extract_chunk_features,
    fast_extract_subsample_features,
    fast_jensen_shannon_divergence,
)
from src.optimized_linucb import OptimizedDisjointLinUCB
from src.overhead_aware_controller import (
    OverheadAwareConfig,
    OverheadAwareController,
    evaluate_overhead_aware_stream,
)
from src.validate_data import compute_histogram, jensen_shannon_divergence


def _tuned_fixture() -> TunedSeed1Params:
    return TunedSeed1Params(
        jsd_threshold=0.10,
        jsd_thresholds_by_bins={256: 0.0989, 12288: 0.4230},
        sample_once_k=3,
        rule_bins_cutoff=12288,
        rule_coll_cutoff=0.00083,
        rule_high_bins_low_coll_arm=0,
        rule_default_arm=1,
        linucb_alpha=0.5,
        alpha_boost_factor=1.5,
        alpha_boost_chunks=5,
        decay_gamma=0.5,
        decay_cooldown_chunks=15,
    )


# ---------------------------------------------------------------------------
# 1. Feature extraction numerical equivalence & histogram correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pattern", ["uniform", "moderate_skew", "extreme_skew", "sparse_3bins"])
@pytest.mark.parametrize("num_bins", [256, 4096, 12288])
def test_feature_extraction_numerical_equivalence(pattern: str, num_bins: int) -> None:
    rng = np.random.default_rng(42 + num_bins)
    if pattern == "sparse_3bins":
        c0 = rng.choice([1, 7, min(99, num_bins - 1)], size=2**15).astype(np.int32)
        c1 = rng.choice([2, 8, min(100, num_bins - 1)], size=2**15).astype(np.int32)
    else:
        chunks = list(
            generate_chunks(
                pattern,
                num_chunks=2,
                chunk_elements=2**15,
                num_bins=num_bins,
                seed=3,
                dtype="int32",
            )
        )
        c0, c1 = chunks[0][1], chunks[1][1]

    # Exact histogram equality vs np.bincount baseline
    h0_base = compute_histogram(c0, num_bins=num_bins)
    h0_fast = fast_compute_histogram(c0, num_bins=num_bins)
    assert np.array_equal(h0_fast, h0_base)

    # Full chunk feature equivalence across 2 consecutive chunks (tests jsd_prev too)
    f0_base, p0_base = extract_chunk_features(c0, num_bins=num_bins, prev_probs=None)
    f0_fast, p0_fast = fast_extract_chunk_features(c0, num_bins=num_bins, prev_probs=None)
    assert np.allclose(p0_fast, p0_base, atol=1e-13, rtol=1e-13)

    f1_base, p1_base = extract_chunk_features(c1, num_bins=num_bins, prev_probs=p0_base)
    f1_fast, p1_fast = fast_extract_chunk_features(c1, num_bins=num_bins, prev_probs=p0_fast)
    assert np.allclose(p1_fast, p1_base, atol=1e-13, rtol=1e-13)

    for key in ("max_bin_share", "normalized_entropy", "collision_prob", "freq_variance", "jsd_prev"):
        assert f0_fast[key] == pytest.approx(f0_base[key], abs=1e-12, rel=1e-12)
        assert f1_fast[key] == pytest.approx(f1_base[key], abs=1e-12, rel=1e-12)

    # Subsample determinism and equivalence for identical seed
    sf_base, sp_base = extract_subsample_features(c1, num_bins=num_bins, sample_size=2**12, rng_or_seed=17, prev_probs=p0_base)
    sf_fast, sp_fast = fast_extract_subsample_features(c1, num_bins=num_bins, sample_size=2**12, rng_or_seed=17, prev_probs=p0_fast)
    assert np.allclose(sp_fast, sp_base, atol=1e-13)
    for key in ("max_bin_share", "normalized_entropy", "collision_prob", "freq_variance", "jsd_prev"):
        assert sf_fast[key] == pytest.approx(sf_base[key], abs=1e-12, rel=1e-12)

    # Collision-only fast path exact match against extract_subsample_features
    coll_only = extract_collision_prob_only(c1, num_bins=num_bins, sample_size=2**12, rng_or_seed=17)
    assert coll_only == pytest.approx(sf_base["collision_prob"], abs=1e-13, rel=1e-12)


def test_optimized_chunk_feature_extractor_current_and_lagged_parity() -> None:
    ext_base = ChunkFeatureExtractor(num_bins=256, mode="lagged", sample_size=2**12, seed=7)
    ext_opt = OptimizedChunkFeatureExtractor(
        num_bins=256, mode="lagged", sample_size=2**12, seed=7, include_freq_variance=True
    )
    for _, chunk in generate_chunks("scheduled_dynamic", num_chunks=12, chunk_elements=2**14, num_bins=256, seed=2):
        fb, pb = ext_base.extract(chunk)
        fo, po = ext_opt.extract(chunk)
        if pb is not None:
            assert po is not None
            assert np.allclose(po, pb, atol=1e-13)
        for k in ("max_bin_share", "normalized_entropy", "collision_prob", "freq_variance", "jsd_prev"):
            assert fo[k] == pytest.approx(fb[k], abs=1e-12)


# ---------------------------------------------------------------------------
# 2 & 3. LinUCB decision parity and update parity (5D & 6D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("context_dim", [CONTEXT_DIM, CONTEXT_DIM_6D])
@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize("tie_order", ALL_TIE_BREAK_ORDERS[:2])
def test_linucb_decision_and_update_parity(
    context_dim: int,
    standardize: bool,
    tie_order: tuple[int, int, int],
) -> None:
    base = DisjointLinUCB(
        num_arms=3,
        context_dim=context_dim,
        alpha=0.5,
        reg_lambda=1.0,
        standardize=standardize,
        enable_alpha_boost=True,
        alpha_boost_factor=1.5,
        alpha_boost_chunks=5,
        enable_decay=True,
        decay_gamma=0.5,
        decay_cooldown_chunks=15,
        tie_break_order=tie_order,
    )
    opt = OptimizedDisjointLinUCB(
        num_arms=3,
        context_dim=context_dim,
        alpha=0.5,
        reg_lambda=1.0,
        standardize=standardize,
        enable_alpha_boost=True,
        alpha_boost_factor=1.5,
        alpha_boost_chunks=5,
        enable_decay=True,
        decay_gamma=0.5,
        decay_cooldown_chunks=15,
        tie_break_order=tie_order,
        refresh_interval=50,
    )

    rng = np.random.default_rng(123)
    # Run 220 steps (exceeds refresh_interval=50 several times + multiple decays)
    for t in range(220):
        vec = np.array(
            [1.0, rng.uniform(0.001, 0.3), rng.uniform(0.3, 1.0), rng.uniform(0.005, 0.4), rng.uniform(0.0, 0.6)]
            + ([float(np.log2(12288.0))] if context_dim == 6 else []),
            dtype=np.float64,
        )
        drift_flag = (t % 25 == 10)
        arm_b, info_b = base.select_arm(vec, drift_flag=drift_flag)
        arm_o, info_o = opt.select_arm(vec, drift_flag=drift_flag)

        assert arm_o == arm_b
        assert info_o.effective_alpha == pytest.approx(info_b.effective_alpha, abs=1e-12)
        assert info_o.decay_applied == info_b.decay_applied
        assert np.allclose(info_o.scores, info_b.scores, atol=1e-10, rtol=1e-10)
        assert np.allclose(info_o.standardized_x, info_b.standardized_x, atol=1e-12)

        reward = float(rng.uniform(0.0, 1.0))
        base.update(arm_b, reward, context=vec)
        # Test context=None path (reuses _pending_x and _pending_A_inv_x)
        opt.update(arm_o, reward, context=None)

        assert np.allclose(opt.A, base.A, atol=1e-10)
        assert np.allclose(opt.b, base.b, atol=1e-10)
        assert np.allclose(opt.standardizer.mean, base.standardizer.mean, atol=1e-12)
        assert np.allclose(opt.standardizer.std(), base.standardizer.std(), atol=1e-12)


# ---------------------------------------------------------------------------
# 4 & 5. JSD numerical equivalence & drift event parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["max", "prev", "ref"])
@pytest.mark.parametrize("reset_on_drift", [True, False])
def test_jsd_detector_and_drift_event_parity(mode: str, reset_on_drift: bool) -> None:
    num_bins = 256
    thresh = 0.0989
    base = JSDDriftDetector(
        num_bins=num_bins,
        threshold=thresh,
        ref_window_size=5,
        mode=mode,
        reset_on_drift=reset_on_drift,
    )
    opt = OptimizedJSDDriftDetector(
        num_bins=num_bins,
        threshold=thresh,
        ref_window_size=5,
        mode=mode,
        reset_on_drift=reset_on_drift,
    )

    flags_base: List[bool] = []
    flags_opt: List[bool] = []
    for _, chunk in generate_chunks(
        "scheduled_dynamic", num_chunks=40, chunk_elements=2**14, num_bins=num_bins, seed=2
    ):
        rb = base.update(chunk)
        ro = opt.update(chunk)
        assert ro.drift_flag == rb.drift_flag
        assert ro.jsd_prev == pytest.approx(rb.jsd_prev, abs=1e-12)
        assert ro.jsd_ref == pytest.approx(rb.jsd_ref, abs=1e-12)
        assert ro.score == pytest.approx(rb.score, abs=1e-12)
        flags_base.append(rb.drift_flag)
        flags_opt.append(ro.drift_flag)

    assert flags_opt == flags_base
    # Verify abrupt transitions at 10, 20, 30 are detected
    assert flags_opt[10] is True
    assert flags_opt[20] is True
    assert flags_opt[30] is True


# ---------------------------------------------------------------------------
# 6, 7, 8, 9. Decision gating, abrupt drift switch, no leakage, determinism
# ---------------------------------------------------------------------------


def _make_phase_shift_records() -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    for cid in range(30):
        uniform_phase = cid < 15
        k_med = (
            np.array([0.12, 0.19, 0.21], dtype=np.float64)
            if uniform_phase
            else np.array([0.85, 0.18, 0.20], dtype=np.float64)
        )
        recs.append(
            {
                "workload": "scheduled_dynamic",
                "num_bins": 12288,
                "seed": 2,
                "chunk_id": cid,
                "collision_prob": 0.00014 if uniform_phase else 0.15,
                "norm_entropy": 0.99 if uniform_phase else 0.45,
                "max_bin_share": 0.0005 if uniform_phase else 0.35,
                "jsd_prev": 0.65 if cid == 15 else 0.01,
                "kernel_medians": k_med,
                "e2e_medians": k_med + 0.9,
                "oracle_arm": int(np.argmin(k_med)),
            }
        )
    return recs


def test_opt_exact_matches_baseline_evaluate_policy_stream() -> None:
    recs = _make_phase_shift_records()
    tuned = _tuned_fixture()
    res_base = evaluate_policy_stream(
        policy="driftaware_full",
        records=recs,
        repeat_lookup=None,
        timing_mode="median_only",
        overhead_dict={"feat_extract_ms_colab": 0.5, "total_decision_ms_colab": 0.7},
        tuned=tuned,
        replay_seed=0,
        tie_break_order=(0, 1, 2),
        charge_overhead=False,
    )
    res_opt = evaluate_overhead_aware_stream(
        config=OverheadAwareConfig(variant="opt_exact"),
        records=recs,
        repeat_lookup=None,
        timing_mode="median_only",
        tuned=tuned,
        replay_seed=0,
        tie_break_order=(0, 1, 2),
        charge_overhead=False,
    )
    assert res_opt["cum_time_ms"] == pytest.approx(res_base["cum_time_ms"], abs=1e-9)
    assert res_opt["selection_accuracy_pct"] == pytest.approx(res_base["selection_accuracy_pct"], abs=1e-9)


def test_gating_reuse_abrupt_drift_switch_and_determinism() -> None:
    tuned = _tuned_fixture()
    cfg = OverheadAwareConfig(
        variant="opt_gated",
        sample_size=2**12,
        decision_interval=4,
        max_reuse_chunks=4,
        min_expected_benefit_margin=0.01,
        estimated_switch_cost_ms=0.005,
        hysteresis_margin=0.01,
        enable_low_bins_bypass=False,
        drift_reconsider=True,
        use_fast_collision_only_when_reused=True,
    )

    chunks = [
        c
        for _, c in generate_chunks(
            "scheduled_dynamic", num_chunks=40, chunk_elements=2**15, num_bins=256, seed=2
        )
    ]

    ctrl1 = OverheadAwareController(num_bins=256, tuned=tuned, config=cfg, seed=7)
    ctrl2 = OverheadAwareController(num_bins=256, tuned=tuned, config=cfg, seed=7)

    arms_1, arms_2 = [], []
    reused_count = 0
    drift_count = 0
    for cid, ch in enumerate(chunks):
        d1 = ctrl1.select_for_chunk(ch)
        d2 = ctrl2.select_for_chunk(ch)
        assert d1.chosen_arm == d2.chosen_arm
        assert d1.reused_decision == d2.reused_decision
        assert d1.drift_flag == d2.drift_flag
        arms_1.append(d1.chosen_arm)
        arms_2.append(d2.chosen_arm)
        if d1.reused_decision:
            reused_count += 1
        if d1.drift_flag:
            drift_count += 1
        # At phase boundary 20 (extreme_skew -> moderate_skew) and 10 (uniform -> moderate_skew)
        # decision_interval=4 hits 20 directly and fast collision probe detects shift at 20/30
        if cid in (10, 20):
            assert d1.reused_decision is False

        ctrl1.observe_feedback(d1, kernel_ms=0.12 if d1.chosen_arm == 1 else 0.5)
        ctrl2.observe_feedback(d2, kernel_ms=0.12 if d2.chosen_arm == 1 else 0.5)

    assert arms_1 == arms_2
    assert reused_count > 0
    assert drift_count >= 1


def test_no_future_chunk_leakage_overhead_aware() -> None:
    recs_orig = _make_phase_shift_records()
    recs_corrupt = copy.deepcopy(recs_orig)
    # Severely corrupt suffix chunks 15..29
    for r in recs_corrupt[15:]:
        r["collision_prob"] = 0.99
        r["norm_entropy"] = 0.01
        r["jsd_prev"] = 0.99
        r["kernel_medians"] = np.array([9.9, 8.8, 0.01], dtype=np.float64)
        r["oracle_arm"] = 2

    tuned = _tuned_fixture()
    cfg = OverheadAwareConfig(variant="opt_gated", decision_interval=4, max_reuse_chunks=4)
    # Prefix run on 0..14 must be invariant to suffix corruption
    out_orig = evaluate_overhead_aware_stream(
        cfg, recs_orig[:15], None, "median_only", tuned, charge_overhead=False
    )
    out_corr = evaluate_overhead_aware_stream(
        cfg, recs_corrupt[:15], None, "median_only", tuned, charge_overhead=False
    )
    assert out_orig["cum_time_ms"] == pytest.approx(out_corr["cum_time_ms"], abs=1e-12)
    assert out_orig["strategy_switches"] == out_corr["strategy_switches"]
    assert out_orig["gated_skips"] == out_corr["gated_skips"]


def test_low_bins_bypass_and_opt_rule_fast() -> None:
    tuned = _tuned_fixture()
    cfg_bypass = OverheadAwareConfig(
        variant="opt_gated",
        enable_low_bins_bypass=True,
        skip_if_bins_below=12288,
    )
    ctrl = OverheadAwareController(num_bins=256, tuned=tuned, config=cfg_bypass, seed=1)
    dummy = np.zeros(2**14, dtype=np.int32)
    dec = ctrl.select_for_chunk(dummy)
    assert dec.bypassed_low_bins is True
    assert dec.chosen_arm == tuned.rule_default_arm
    assert dec.feat_extract_ms == 0.0

    # opt_rule_fast at 12,288 bins tracks uniform vs skewed accurately
    cfg_rf = OverheadAwareConfig(variant="opt_rule_fast", sample_size=2**14, enable_low_bins_bypass=True)
    ctrl_12k = OverheadAwareController(num_bins=12288, tuned=tuned, config=cfg_rf, seed=2)
    u_chunk = next(generate_chunks("uniform", num_chunks=1, chunk_elements=2**16, num_bins=12288, seed=2))[1]
    e_chunk = next(generate_chunks("extreme_skew", num_chunks=1, chunk_elements=2**16, num_bins=12288, seed=2))[1]
    assert ctrl_12k.select_for_chunk(u_chunk).chosen_arm == 0
    assert ctrl_12k.select_for_chunk(e_chunk).chosen_arm == 1
