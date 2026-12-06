"""Phase 8.1 tests for HybridStrategyAwareController core."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_controller import CONTEXT_DIM_6D, TunedSeed1Params
from src.data_generator import generate_chunks
from src.feature_extractor import extract_subsample_features
from src.hybrid_strategy_aware_controller import (
    HybridControllerConfig,
    HybridStrategyAwareController,
    Seed1HybridCalibration,
    evaluate_hybrid_trace_stream,
)
from src.linucb import DisjointLinUCB, RewardNormalizer
from src.validate_data import compute_histogram


def _make_gray_zone_chunk(
    num_bins: int = 12288,
    n_elem: int = 2**15,
    seed: int = 7,
) -> np.ndarray:
    """Construct a chunk whose collision probability sits inside [0.000415, 0.001661]."""
    rng = np.random.default_rng(seed)
    # ~3% elements in hot bin 0 gives collision_prob ~= 0.03^2 + 1/12288 ~= 0.00098
    n_hot = int(round(0.03 * n_elem))
    n_unif = n_elem - n_hot
    unif = rng.integers(0, num_bins, size=n_unif, dtype=np.int32)
    hot = np.zeros(n_hot, dtype=np.int32)
    combined = np.concatenate([unif, hot])
    rng.shuffle(combined)
    return combined


# ---------------------------------------------------------------------------
# 1. All four supported bin counts & Tier 0 bypass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_bins", [256, 4096, 8192, 12288])
def test_all_four_bin_counts_supported(num_bins: int) -> None:
    chunks = [
        c
        for _, c in generate_chunks(
            "uniform", num_chunks=3, chunk_elements=2**15, num_bins=num_bins, seed=2, dtype="int32"
        )
    ]
    ctrl = HybridStrategyAwareController(num_bins=num_bins, seed=11)
    for ch in chunks:
        dec = ctrl.select_for_chunk(ch)
        assert dec.chosen_arm in (0, 1, 2)
        upd_ms = ctrl.observe_feedback(dec, kernel_ms=0.1)
        assert upd_ms >= 0.0
        if num_bins < 12288:
            assert dec.tier_used == 0
            assert dec.bypassed_low_bins is True
            assert dec.chosen_arm == 1
            assert dec.used_bandit is False
        else:
            assert dec.tier_used == 2
            assert dec.bypassed_low_bins is False
            assert dec.chosen_arm == 0
            assert dec.used_bandit is False


@pytest.mark.parametrize("num_bins", [256, 4096, 8192])
def test_tier0_bypass_does_not_invoke_or_update_linucb(num_bins: int) -> None:
    chunks = [
        c
        for _, c in generate_chunks(
            "moderate_skew",
            num_chunks=5,
            chunk_elements=2**15,
            num_bins=num_bins,
            seed=2,
            dtype="int32",
        )
    ]
    ctrl = HybridStrategyAwareController(
        num_bins=num_bins,
        config=HybridControllerConfig(tier0_probe_interval=0),
        seed=5,
    )
    a_init = ctrl.bandit.A.copy()
    b_init = ctrl.bandit.b.copy()

    for ch in chunks:
        dec = ctrl.select_for_chunk(ch)
        assert dec.decision_reason == "tier0_bypass"
        assert dec.chosen_arm == 1
        assert dec.used_bandit is False
        assert dec.collision_prob is None
        upd = ctrl.observe_feedback(dec, kernel_ms=0.05)
        assert upd == 0.0

    assert ctrl.bandit_select_count == 0
    assert ctrl.bandit_update_count == 0
    assert ctrl.bandit.standardizer.count == 0
    assert ctrl.reward_norm.n_observed == 0
    assert np.array_equal(ctrl.bandit.A, a_init)
    assert np.array_equal(ctrl.bandit.b, b_init)


# ---------------------------------------------------------------------------
# 2. Periodic Tier 0 probe & reversibility
# ---------------------------------------------------------------------------


def test_tier0_periodic_probe_and_no_reversal_when_slower() -> None:
    chunks = [
        c
        for _, c in generate_chunks(
            "uniform", num_chunks=7, chunk_elements=2**14, num_bins=256, seed=3, dtype="int32"
        )
    ]
    ctrl = HybridStrategyAwareController(
        num_bins=256,
        config=HybridControllerConfig(
            tier0_probe_interval=3,
            tier0_probe_arms=(0, 2),
            tier0_probe_revert_margin_ms=0.005,
        ),
        seed=3,
    )
    reasons = []
    arms = []
    for ch in chunks:
        dec = ctrl.select_for_chunk(ch)
        reasons.append(dec.decision_reason)
        arms.append(dec.chosen_arm)
        # Default Arm 1 is fast (0.04 ms); probe arms 0 and 2 are slower (0.70, 0.06 ms)
        k_ms = 0.04 if dec.chosen_arm == 1 else (0.70 if dec.chosen_arm == 0 else 0.06)
        ctrl.observe_feedback(dec, kernel_ms=k_ms)

    assert reasons == [
        "tier0_bypass",
        "tier0_bypass",
        "tier0_probe",
        "tier0_bypass",
        "tier0_bypass",
        "tier0_probe",
        "tier0_bypass",
    ]
    assert arms == [1, 1, 0, 1, 1, 2, 1]
    assert ctrl.tier0_bypass_active is True
    assert ctrl.tier0_bypass_reversed is False
    assert ctrl.bandit_update_count == 0


def test_tier0_probe_reverses_bypass_when_alternative_arm_faster() -> None:
    chunks = [
        c
        for _, c in generate_chunks(
            "uniform", num_chunks=10, chunk_elements=2**14, num_bins=256, seed=4, dtype="int32"
        )
    ]
    ctrl = HybridStrategyAwareController(
        num_bins=256,
        config=HybridControllerConfig(
            tier0_probe_interval=3,
            tier0_probe_arms=(0, 2),
            tier0_probe_revert_margin_ms=0.01,
            tier0_probe_confirmations=1,
        ),
        seed=4,
    )

    decisions = []
    for ch in chunks:
        dec = ctrl.select_for_chunk(ch)
        decisions.append(dec)
        # Synthetic shift: Arm 0 becomes much faster than Arm 1
        k_ms = 0.05 if dec.chosen_arm == 0 else 0.40
        ctrl.observe_feedback(dec, kernel_ms=k_ms)

    # Step index 2 (3rd chunk) probes Arm 0 (0.05 < 0.40 - 0.01) -> bypass reverses!
    assert decisions[2].decision_reason == "tier0_probe"
    assert decisions[2].chosen_arm == 0
    assert ctrl.tier0_bypass_reversed is True
    assert ctrl.tier0_bypass_active is False

    # Post-reversal chunks must invoke Tier 3 LinUCB rather than Tier 0 or fixed rule
    for dec in decisions[3:]:
        assert dec.tier_used == 3
        assert dec.used_bandit is True
        assert dec.decision_reason == "tier3_linucb_tier0_reversed"
    assert ctrl.bandit_update_count == len(decisions[3:])


# ---------------------------------------------------------------------------
# 3. Rule-based confident zones vs. Gray-zone LinUCB invocation
# ---------------------------------------------------------------------------


def test_rule_confident_zones_at_12288_bins_no_bandit_update() -> None:
    ctrl = HybridStrategyAwareController(num_bins=12288, seed=9)
    unif_chunks = [
        c
        for _, c in generate_chunks(
            "uniform", num_chunks=3, chunk_elements=2**15, num_bins=12288, seed=2, dtype="int32"
        )
    ]
    skew_chunks = [
        c
        for _, c in generate_chunks(
            "extreme_skew",
            num_chunks=3,
            chunk_elements=2**15,
            num_bins=12288,
            seed=2,
            dtype="int32",
        )
    ]

    for ch in unif_chunks:
        dec = ctrl.select_for_chunk(ch)
        assert dec.tier_used == 2
        assert dec.chosen_arm == 0
        assert dec.decision_reason == "tier2_rule_low_coll"
        assert dec.in_gray_zone is False
        assert dec.used_bandit is False
        assert ctrl.observe_feedback(dec, kernel_ms=0.12) == 0.0

    for ch in skew_chunks:
        dec = ctrl.select_for_chunk(ch)
        assert dec.tier_used == 2
        assert dec.chosen_arm == 1
        assert dec.decision_reason == "tier2_rule_default"
        assert dec.in_gray_zone is False
        assert dec.used_bandit is False
        assert ctrl.observe_feedback(dec, kernel_ms=0.18) == 0.0

    assert ctrl.bandit_select_count == 0
    assert ctrl.bandit_update_count == 0
    assert ctrl.bandit.standardizer.count == 0


def test_gray_zone_triggers_linucb_and_updates_only_when_invoked() -> None:
    gray = _make_gray_zone_chunk(num_bins=12288, n_elem=2**15, seed=7)
    ctrl = HybridStrategyAwareController(num_bins=12288, seed=7)
    dec = ctrl.select_for_chunk(gray)

    assert dec.collision_prob is not None
    assert ctrl.calibration.gray_zone_low <= dec.collision_prob <= ctrl.calibration.gray_zone_high
    assert dec.in_gray_zone is True
    assert dec.tier_used == 3
    assert dec.used_bandit is True
    assert dec.decision_reason == "tier3_linucb_gray_zone"

    ctrl.observe_feedback(dec, kernel_ms=0.19)
    assert ctrl.bandit_select_count == 1
    assert ctrl.bandit_update_count == 1
    assert ctrl.bandit.standardizer.count == 1

    # Disabling gray-zone bandit falls back to Tier 2 rule even on the exact same chunk
    ctrl_off = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(enable_gray_zone_bandit=False),
        seed=7,
    )
    dec_off = ctrl_off.select_for_chunk(gray)
    assert dec_off.tier_used == 2
    assert dec_off.used_bandit is False
    ctrl_off.observe_feedback(dec_off, kernel_ms=0.19)
    assert ctrl_off.bandit_update_count == 0


# ---------------------------------------------------------------------------
# 4. Arm 2 masking and reversibility (probe win & latency degradation)
# ---------------------------------------------------------------------------


def test_arm2_masked_by_default_even_with_arm2_first_tie_break() -> None:
    gray = _make_gray_zone_chunk(num_bins=12288, n_elem=2**15, seed=13)
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(
            enable_arm2_masking=True,
            tie_break_order=(2, 0, 1),
        ),
        seed=13,
    )
    dec = ctrl.select_for_chunk(gray)
    assert dec.tier_used == 3
    assert dec.arm2_masked is True
    assert dec.eligible_arms == (0, 1)
    assert dec.chosen_arm == 0  # tie_break skips masked Arm 2 -> selects 0


def test_arm2_unmasks_via_periodic_probe_when_arm2_wins() -> None:
    gray = _make_gray_zone_chunk(num_bins=12288, n_elem=2**15, seed=21)
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(
            enable_arm2_masking=True,
            arm2_probe_interval=3,
            arm2_unmask_margin_ms=0.01,
            arm2_unmask_confirmations=1,
            tie_break_order=(2, 0, 1),
        ),
        seed=21,
    )
    # Chunk 0 & 1 establish Arm 0 / Arm 1 EMA around 0.25 ms; Arm 2 still masked
    for _ in range(2):
        dec = ctrl.select_for_chunk(gray)
        assert dec.chosen_arm in (0, 1)
        ctrl.observe_feedback(dec, kernel_ms=0.25)

    assert ctrl.arm2_masked is True

    # Chunk 2 (3rd Tier-3 step) probes Arm 2 and observes 0.08 ms (< 0.25 - 0.01) -> unmask!
    dec_probe = ctrl.select_for_chunk(gray)
    assert dec_probe.decision_reason == "tier3_arm2_probe"
    assert dec_probe.chosen_arm == 2
    assert dec_probe.probe_triggered is True
    ctrl.observe_feedback(dec_probe, kernel_ms=0.08)

    assert ctrl.arm2_masked is False
    assert ctrl.arm2_mask_reversed is True

    dec_after = ctrl.select_for_chunk(gray)
    assert dec_after.eligible_arms == (0, 1, 2)
    assert dec_after.arm2_masked is False
    ctrl.observe_feedback(dec_after, kernel_ms=0.05 if dec_after.chosen_arm == 2 else 0.25)

    # Verify Arm 2 is genuinely selectable and chosen once unmasked
    post_unmask_arms = []
    for _ in range(6):
        d = ctrl.select_for_chunk(gray)
        assert d.eligible_arms == (0, 1, 2)
        post_unmask_arms.append(d.chosen_arm)
        ctrl.observe_feedback(d, kernel_ms=0.05 if d.chosen_arm == 2 else 0.25)
    assert 2 in post_unmask_arms


def test_arm2_unmasks_on_latency_degradation() -> None:
    gray = _make_gray_zone_chunk(num_bins=12288, n_elem=2**15, seed=31)
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(
            enable_arm2_masking=True,
            arm2_probe_interval=0,
            arm2_unmask_degradation_ratio=1.25,
            arm2_unmask_margin_ms=0.01,
            arm2_unmask_confirmations=1,
        ),
        seed=31,
    )
    dec0 = ctrl.select_for_chunk(gray)
    ctrl.observe_feedback(dec0, kernel_ms=0.10)
    assert ctrl.arm2_masked is True

    # Sudden latency spike (> 0.10 * 1.25 + 0.01 = 0.135) unmasks Arm 2
    dec1 = ctrl.select_for_chunk(gray)
    ctrl.observe_feedback(dec1, kernel_ms=0.50)
    assert ctrl.arm2_masked is False
    assert ctrl.arm2_mask_reversed is True


# ---------------------------------------------------------------------------
# 5. Determinism, no future-chunk leakage, parity, and malformed inputs
# ---------------------------------------------------------------------------


def test_deterministic_behavior_across_identical_controllers() -> None:
    gray = _make_gray_zone_chunk(num_bins=12288, n_elem=2**15, seed=99)
    unif = next(generate_chunks("uniform", 1, 2**15, 12288, seed=2, dtype="int32"))[1]
    skew = next(generate_chunks("moderate_skew", 1, 2**15, 12288, seed=2, dtype="int32"))[1]
    stream = [unif, gray, skew, gray, unif]

    c1 = HybridStrategyAwareController(num_bins=12288, seed=42)
    c2 = HybridStrategyAwareController(num_bins=12288, seed=42)

    for ch in stream:
        d1 = c1.select_for_chunk(ch)
        d2 = c2.select_for_chunk(ch)
        assert d1.chosen_arm == d2.chosen_arm
        assert d1.decision_reason == d2.decision_reason
        assert d1.used_bandit == d2.used_bandit
        assert d1.collision_prob == pytest.approx(d2.collision_prob, abs=0.0)
        k = 0.12 if d1.chosen_arm == 0 else 0.18
        c1.observe_feedback(d1, kernel_ms=k)
        c2.observe_feedback(d2, kernel_ms=k)

    assert np.allclose(c1.bandit.theta, c2.bandit.theta, atol=0.0)


def test_no_future_chunk_leakage() -> None:
    gray = _make_gray_zone_chunk(num_bins=12288, n_elem=2**15, seed=55)
    unif = next(generate_chunks("uniform", 1, 2**15, 12288, seed=2, dtype="int32"))[1]
    skew = next(generate_chunks("extreme_skew", 1, 2**15, 12288, seed=2, dtype="int32"))[1]

    clean_stream = [unif, gray, gray, skew, gray, unif, unif, skew, gray, skew]
    corrupted_future = clean_stream[:5] + [skew, skew, unif, unif, skew]

    ctrl_clean = HybridStrategyAwareController(num_bins=12288, seed=17)
    ctrl_corrupt = HybridStrategyAwareController(num_bins=12288, seed=17)

    for t in range(5):
        dc = ctrl_clean.select_for_chunk(clean_stream[t])
        df = ctrl_corrupt.select_for_chunk(corrupted_future[t])
        assert dc.chosen_arm == df.chosen_arm
        assert dc.decision_reason == df.decision_reason
        assert dc.collision_prob == df.collision_prob
        ctrl_clean.observe_feedback(dc, kernel_ms=0.15)
        ctrl_corrupt.observe_feedback(df, kernel_ms=0.15)


@pytest.mark.parametrize("num_bins", [256, 4096, 8192, 12288])
@pytest.mark.parametrize("pattern", ["uniform", "moderate_skew", "extreme_skew"])
def test_baseline_numerical_parity_across_all_bin_counts(num_bins: int, pattern: str) -> None:
    chunks = [
        c
        for _, c in generate_chunks(
            pattern, num_chunks=2, chunk_elements=2**15, num_bins=num_bins, seed=5, dtype="int32"
        )
    ]
    # Disable Tier 0 bypass so collision/feature paths are exercised for all 4 bin counts
    ctrl = HybridStrategyAwareController(
        num_bins=num_bins,
        config=HybridControllerConfig(enable_tier0_bypass=False),
        seed=10,
    )
    for idx, ch in enumerate(chunks):
        # Histogram parity with baseline validate_data.compute_histogram
        h_ref = compute_histogram(ch, num_bins=num_bins)
        assert int(h_ref.sum()) == ch.size

        dec = ctrl.select_for_chunk(ch)
        step_seed = np.random.SeedSequence([10, idx])
        feats_ref, _ = extract_subsample_features(
            ch, num_bins=num_bins, sample_size=2**14, rng_or_seed=step_seed
        )
        assert dec.collision_prob == pytest.approx(
            feats_ref["collision_prob"], abs=1e-12, rel=1e-12
        )
        ctrl.observe_feedback(dec, kernel_ms=0.15)


def test_tier3_linucb_score_parity_with_baseline_when_unmasked() -> None:
    gray = _make_gray_zone_chunk(num_bins=12288, n_elem=2**15, seed=77)
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(
            enable_tier0_bypass=False,
            enable_arm2_masking=False,
            linucb_alpha=0.5,
        ),
        seed=8,
    )
    lin_base = DisjointLinUCB(
        num_arms=3,
        context_dim=CONTEXT_DIM_6D,
        alpha=0.5,
        reg_lambda=1.0,
        standardize=True,
        enable_alpha_boost=False,
        enable_decay=False,
        tie_break_order=(0, 1, 2),
    )
    rn_base = RewardNormalizer(use_running_bounds=True)

    prev_p = None
    for idx in range(4):
        dec = ctrl.select_for_chunk(gray)
        feats_b, prev_p = extract_subsample_features(
            gray,
            num_bins=12288,
            sample_size=2**14,
            rng_or_seed=np.random.SeedSequence([8, idx]),
            prev_probs=prev_p,
        )
        ctx_b = np.array(
            [
                1.0,
                feats_b["collision_prob"],
                feats_b["normalized_entropy"],
                feats_b["max_bin_share"],
                feats_b["jsd_prev"],
                float(np.log2(12288.0)),
            ],
            dtype=np.float64,
        )
        arm_b, info_b = lin_base.select_arm(ctx_b, drift_flag=False)
        assert dec.chosen_arm == arm_b
        assert np.allclose(np.asarray(ctrl.bandit._scores_buf), np.asarray(info_b.scores), atol=1e-10)

        k_ms = 0.14 + 0.02 * dec.chosen_arm
        ctrl.observe_feedback(dec, kernel_ms=k_ms)
        lin_base.update(arm_b, rn_base.compute_reward(kernel_ms=k_ms), context=ctx_b)


def test_empty_chunk_invalid_bin_counts_and_malformed_inputs() -> None:
    with pytest.raises(ValueError):
        HybridStrategyAwareController(num_bins=1)
    with pytest.raises(ValueError):
        HybridStrategyAwareController(num_bins=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Seed1HybridCalibration(gray_zone_low=0.01, rule_coll_cutoff=0.005)
    with pytest.raises(ValueError):
        HybridControllerConfig(tie_break_order=(0, 0, 1))

    ctrl_low = HybridStrategyAwareController(num_bins=256, seed=1)
    dec_empty = ctrl_low.select_for_chunk(np.array([], dtype=np.int32))
    assert dec_empty.decision_reason == "empty_chunk_fallback"
    assert dec_empty.chosen_arm == 1
    assert dec_empty.used_bandit is False
    assert ctrl_low.observe_feedback(dec_empty, kernel_ms=0.01) == 0.0
    assert ctrl_low.bandit_update_count == 0

    with pytest.raises(ValueError):
        ctrl_low.select_for_chunk(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ctrl_low.select_for_chunk(np.ones((2, 4), dtype=np.int32))
    with pytest.raises(ValueError):
        ctrl_low.select_for_chunk(np.array([1.0, 2.0], dtype=np.float64))
    with pytest.raises(ValueError):
        ctrl_low.select_for_chunk(np.array([True, False]))

    ctrl_hi = HybridStrategyAwareController(num_bins=12288, seed=1)
    with pytest.raises(ValueError):
        ctrl_hi.select_for_chunk(np.array([-1, 5], dtype=np.int32))
    with pytest.raises(ValueError):
        ctrl_hi.select_for_chunk(np.array([0, 12288], dtype=np.int32))

    # Invalid kernel_ms or stale observe_feedback raises cleanly
    valid_dec = ctrl_low.select_for_chunk(np.array([1, 2, 3], dtype=np.int32))
    with pytest.raises(ValueError):
        ctrl_low.observe_feedback(valid_dec, kernel_ms=-0.1)
    with pytest.raises(ValueError):
        ctrl_low.observe_feedback(valid_dec, kernel_ms=float("nan"))
    assert ctrl_low.observe_feedback(valid_dec, kernel_ms=0.04) == 0.0
    with pytest.raises(ValueError):
        ctrl_low.observe_feedback(valid_dec, kernel_ms=0.04)  # stale double-call rejected


def test_from_tuned_seed1_params_and_trace_stream_helper() -> None:
    tuned = TunedSeed1Params(
        jsd_threshold=0.423,
        jsd_thresholds_by_bins={12288: 0.423},
        sample_once_k=3,
        rule_bins_cutoff=12288,
        rule_coll_cutoff=0.0008303442597389249,
        rule_high_bins_low_coll_arm=0,
        rule_default_arm=1,
        linucb_alpha=0.5,
        alpha_boost_factor=1.5,
        alpha_boost_chunks=5,
        decay_gamma=0.5,
        decay_cooldown_chunks=15,
    )
    cal = Seed1HybridCalibration.from_tuned_seed1_params(tuned)
    assert cal.bypass_bins_cutoff == 12288
    assert cal.gray_zone_low == pytest.approx(0.5 * tuned.rule_coll_cutoff)
    assert cal.gray_zone_high == pytest.approx(2.0 * tuned.rule_coll_cutoff)

    recs = [
        {
            "workload": "uniform",
            "num_bins": 12288,
            "seed": 2,
            "chunk_id": 0,
            "collision_prob": 0.000144,
            "norm_entropy": 0.99,
            "max_bin_share": 0.0004,
            "jsd_prev": 0.0,
            "kernel_medians": [0.12, 0.19, 0.21],
        },
        {
            "workload": "scheduled_dynamic",
            "num_bins": 12288,
            "seed": 2,
            "chunk_id": 10,
            "collision_prob": 0.00090,  # gray zone
            "norm_entropy": 0.90,
            "max_bin_share": 0.03,
            "jsd_prev": 0.45,
            "kernel_medians": [0.22, 0.18, 0.21],
        },
        {
            "workload": "extreme_skew",
            "num_bins": 12288,
            "seed": 2,
            "chunk_id": 20,
            "collision_prob": 0.18,
            "norm_entropy": 0.25,
            "max_bin_share": 0.40,
            "jsd_prev": 0.03,
            "kernel_medians": [0.85, 0.18, 0.21],
        },
    ]
    res = evaluate_hybrid_trace_stream(recs, num_bins=12288, calibration=cal, seed=3)
    assert res["decision_reasons"] == [
        "tier2_rule_low_coll",
        "tier3_linucb_gray_zone",
        "tier2_rule_default",
    ]
    assert res["used_bandits"] == [False, True, False]
    assert res["chosen_arms"][0] == 0
    assert res["chosen_arms"][2] == 1
