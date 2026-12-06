"""Phase 8.3 integration tests: HybridStrategyAwareController + StrategyRelevanceDriftDetector."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.hybrid_strategy_aware_controller as hybrid_mod
from src.data_generator import generate_chunks
from src.hybrid_strategy_aware_controller import (
    HybridControllerConfig,
    HybridStrategyAwareController,
    Seed1HybridCalibration,
    evaluate_hybrid_trace_stream,
)
from src.strategy_relevance_drift_detector import StrategyRelevanceDriftConfig


def _decision_semantic_tuple(d):
    return (
        d.chosen_arm,
        d.decision_reason,
        d.tier_used,
        d.used_bandit,
        d.bypassed_low_bins,
        d.probe_triggered,
        d.arm2_masked,
        d.eligible_arms,
        d.in_gray_zone,
        d.collision_prob,
        d.drift_detector_ran,
        d.drift_detected,
        d.strategy_relevant_drift,
        d.drift_reason,
        d.reevaluation_triggered,
        d.linucb_invoked_on_reeval,
        d.latency_anomaly_contributed,
        d.executed_arm,
    )


def _assert_decisions_equal(d1, d2) -> None:
    assert _decision_semantic_tuple(d1) == _decision_semantic_tuple(d2)


def _make_collision_chunk(
    num_bins: int,
    hot_fraction: float,
    n_elem: int = 2**15,
    seed: int = 7,
) -> np.ndarray:
    """Create a deterministic chunk with controllable hot-bin skew."""
    rng = np.random.default_rng(seed)
    n_hot = int(round(hot_fraction * n_elem))
    n_unif = n_elem - n_hot
    unif = rng.integers(0, num_bins, size=n_unif, dtype=np.int32)
    hot = np.zeros(n_hot, dtype=np.int32)
    arr = np.concatenate([unif, hot])
    rng.shuffle(arr)
    return arr


def _make_confident_low_chunk(num_bins: int = 12288, seed: int = 11) -> np.ndarray:
    return next(
        generate_chunks(
            "uniform", num_chunks=1, chunk_elements=2**15, num_bins=num_bins, seed=seed, dtype="int32"
        )
    )[1]


def _make_gray_zone_chunk(num_bins: int = 12288, seed: int = 7) -> np.ndarray:
    # hot_fraction=0.03 -> coll ~= 0.03^2 + 1/12288 ~= 0.00098 in [0.000415, 0.001661]
    return _make_collision_chunk(num_bins=num_bins, hot_fraction=0.03, seed=seed)


def _make_confident_high_chunk(num_bins: int = 12288, hot_fraction: float = 0.08, seed: int = 21) -> np.ndarray:
    # hot_fraction=0.08 -> coll ~= 0.0064 >> gray_zone_high (0.001661)
    return _make_collision_chunk(num_bins=num_bins, hot_fraction=hot_fraction, seed=seed)


# ---------------------------------------------------------------------------
# 1. Detector disabled -> exact Phase 8.1 decision parity
# ---------------------------------------------------------------------------


def test_detector_disabled_preserves_exact_phase81_parity() -> None:
    unif = _make_confident_low_chunk(12288, seed=2)
    gray = _make_gray_zone_chunk(12288, seed=7)
    skew = _make_confident_high_chunk(12288, 0.12, seed=5)
    stream = [unif, gray, skew, gray, unif]

    ctrl_default = HybridStrategyAwareController(num_bins=12288, seed=42)
    ctrl_disabled = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(enable_drift_detector=False),
        seed=42,
    )
    assert ctrl_default.drift_detector is None
    assert ctrl_disabled.drift_detector is None

    for ch in stream:
        d1 = ctrl_default.select_for_chunk(ch)
        d2 = ctrl_disabled.select_for_chunk(ch)
        _assert_decisions_equal(d1, d2)
        assert d1.drift_detector_ran is False
        assert d1.drift_detected is False
        assert d1.strategy_relevant_drift is False
        assert d1.reevaluation_triggered is False
        assert d1.linucb_invoked_on_reeval is False
        assert d1.latency_anomaly_contributed is False
        assert d1.executed_arm == d1.chosen_arm
        k = 0.12 if d1.chosen_arm == 0 else 0.18
        ctrl_default.observe_feedback(d1, kernel_ms=k)
        ctrl_disabled.observe_feedback(d2, kernel_ms=k)

    assert ctrl_default.drift_check_count == 0
    assert ctrl_default.latency_feedback_count == 0
    assert np.allclose(ctrl_default.bandit.theta, ctrl_disabled.bandit.theta, atol=0.0)


# ---------------------------------------------------------------------------
# 2. Stationary & 3. Rotating hot-bin workloads (no LinUCB churn / switching)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("workload", ["uniform", "rotating_dynamic"])
def test_stationary_and_rotating_workloads_avoid_churn(workload: str) -> None:
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(enable_drift_detector=True),
        seed=1,
    )
    chunks = [
        ch
        for _, ch in generate_chunks(
            workload, chunk_elements=2**15, num_chunks=25, num_bins=12288, seed=1, dtype="int32"
        )
    ]
    arms: List[int] = []
    for ch in chunks:
        dec = ctrl.select_for_chunk(ch)
        arms.append(dec.chosen_arm)
        assert dec.drift_detector_ran is True
        assert dec.drift_detected is False
        assert dec.strategy_relevant_drift is False
        assert dec.reevaluation_triggered is False
        assert dec.used_bandit is False
        assert dec.tier_used == 2
        k_ms = 0.12 if dec.chosen_arm == 0 else 0.18
        ctrl.observe_feedback(dec, kernel_ms=k_ms)

    expected_arm = 0 if workload == "uniform" else 1
    assert all(a == expected_arm for a in arms)
    assert ctrl.bandit_select_count == 0
    assert ctrl.bandit_update_count == 0
    assert ctrl.drift_detected_count == 0
    assert ctrl.strategy_relevant_drift_count == 0
    assert ctrl.reevaluation_count == 0
    assert ctrl.drift_check_count == 25
    assert ctrl.subsample_extract_count == 25
    assert ctrl.latency_feedback_count == 25


# ---------------------------------------------------------------------------
# 4. Non-relevant drift (moderate->extreme & confident-zone shifts) no churn
# ---------------------------------------------------------------------------


def test_moderate_to_extreme_skew_and_confident_shifts_do_not_churn() -> None:
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(
            enable_drift_detector=True,
            drift_config=StrategyRelevanceDriftConfig(
                sample_size=2**14,
                delta_log_coll_threshold=0.15,
                delta_entropy_threshold=0.05,
            ),
        ),
        seed=1,
    )
    mod = [
        ch
        for _, ch in generate_chunks(
            "moderate_skew", chunk_elements=2**15, num_chunks=4, num_bins=12288, seed=1, dtype="int32"
        )
    ]
    ext = [
        ch
        for _, ch in generate_chunks(
            "extreme_skew", chunk_elements=2**15, num_chunks=4, num_bins=12288, seed=1, dtype="int32"
        )
    ]

    for ch in mod:
        d = ctrl.select_for_chunk(ch)
        assert d.chosen_arm == 1
        assert d.used_bandit is False
        ctrl.observe_feedback(d, kernel_ms=0.18)

    d_jump = ctrl.select_for_chunk(ext[0])
    assert d_jump.drift_detector_ran is True
    assert d_jump.drift_detected is True
    assert d_jump.strategy_relevant_drift is False
    assert d_jump.drift_reason == "contention_drift_strategy_invariant"
    assert d_jump.reevaluation_triggered is False
    assert d_jump.linucb_invoked_on_reeval is False
    assert d_jump.used_bandit is False
    assert d_jump.tier_used == 2
    assert d_jump.chosen_arm == 1
    ctrl.observe_feedback(d_jump, kernel_ms=0.19)

    assert ctrl.bandit_select_count == 0
    assert ctrl.bandit_update_count == 0
    assert ctrl.drift_detected_count >= 1
    assert ctrl.strategy_relevant_drift_count == 0


# ---------------------------------------------------------------------------
# 5. Uniform->Moderate transition at 12,288 bins & 6. Gray-zone entry/exit
# ---------------------------------------------------------------------------


def test_uniform_to_moderate_transition_and_gray_zone_entry_exit() -> None:
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(enable_drift_detector=True),
        seed=1,
    )

    # Scheduled dynamic (16 chunks -> phase switch at chunk 4: uniform -> moderate_skew)
    sched = [
        ch
        for _, ch in generate_chunks(
            "scheduled_dynamic", chunk_elements=2**15, num_chunks=16, num_bins=12288, seed=1, dtype="int32"
        )
    ]
    sched_decisions = []
    for ch in sched[:8]:
        d = ctrl.select_for_chunk(ch)
        sched_decisions.append(d)
        k_ms = 0.12 if d.chosen_arm == 0 else 0.18
        ctrl.observe_feedback(d, kernel_ms=k_ms)

    assert all(d.chosen_arm == 0 and not d.strategy_relevant_drift for d in sched_decisions[:4])
    d_trans = sched_decisions[4]
    assert d_trans.drift_detected is True
    assert d_trans.strategy_relevant_drift is True
    assert d_trans.reevaluation_triggered is True
    # Rule zone recalculated cleanly to confident_high -> Arm 1 without forced LinUCB churn
    assert d_trans.chosen_arm == 1
    assert d_trans.tier_used == 2
    assert d_trans.used_bandit is False
    assert d_trans.linucb_invoked_on_reeval is False

    # Now reset and verify gray-zone entry -> interior -> exit cascade
    ctrl.reset()
    c_low = _make_confident_low_chunk(12288, seed=3)
    c_gray_a = _make_collision_chunk(12288, hot_fraction=0.028, seed=5)  # ~0.00086
    c_gray_b = _make_collision_chunk(12288, hot_fraction=0.031, seed=6)  # ~0.00104 (still gray zone)
    c_high = _make_confident_high_chunk(12288, hot_fraction=0.09, seed=8)  # ~0.0082

    d0 = ctrl.select_for_chunk(c_low)
    assert d0.tier_used == 2 and d0.chosen_arm == 0
    ctrl.observe_feedback(d0, kernel_ms=0.12)

    d_enter = ctrl.select_for_chunk(c_gray_a)
    assert d_enter.in_gray_zone is True
    assert d_enter.drift_detected is True
    assert d_enter.strategy_relevant_drift is True
    assert d_enter.drift_reason == "strategy_relevant_gray_zone_entered"
    assert d_enter.reevaluation_triggered is True
    assert d_enter.used_bandit is True
    assert d_enter.linucb_invoked_on_reeval is True
    assert d_enter.tier_used == 3
    ctrl.observe_feedback(d_enter, kernel_ms=0.19)
    assert ctrl.bandit_update_count == 1

    # Staying inside gray zone continues Tier 3 LinUCB without spurious drift trigger
    d_inside = ctrl.select_for_chunk(c_gray_b)
    assert d_inside.in_gray_zone is True
    assert d_inside.strategy_relevant_drift is False
    assert d_inside.reevaluation_triggered is False
    assert d_inside.used_bandit is True
    assert d_inside.linucb_invoked_on_reeval is False
    ctrl.observe_feedback(d_inside, kernel_ms=0.19)
    assert ctrl.bandit_update_count == 2

    # Exiting gray zone to confident_high triggers relevant exit & returns to Tier 2 rule
    d_exit = ctrl.select_for_chunk(c_high)
    assert d_exit.in_gray_zone is False
    assert d_exit.drift_detected is True
    assert d_exit.strategy_relevant_drift is True
    assert d_exit.drift_reason == "strategy_relevant_gray_zone_exited"
    assert d_exit.reevaluation_triggered is True
    assert d_exit.tier_used == 2
    assert d_exit.chosen_arm == 1
    assert d_exit.used_bandit is False
    assert d_exit.linucb_invoked_on_reeval is False
    ctrl.observe_feedback(d_exit, kernel_ms=0.18)
    assert ctrl.bandit_update_count == 2  # Tier 2 exit did not update LinUCB!


# ---------------------------------------------------------------------------
# 7. Stable contention + post-exec anomaly & 8. Strictly next decision
# ---------------------------------------------------------------------------


def test_latency_anomaly_triggers_next_decision_only_and_keeps_arm2_masked() -> None:
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(
            enable_drift_detector=True,
            enable_arm2_masking=True,
            drift_config=StrategyRelevanceDriftConfig(
                min_latency_observations=3,
                latency_kappa=4.0,
                latency_min_relative_margin=0.25,
                latency_min_abs_margin_ms=0.01,
            ),
        ),
        seed=1,
    )
    identical_chunk = _make_confident_low_chunk(12288, seed=19)

    # Establish stable Arm 0 baseline over 4 nominal executions
    for _ in range(4):
        d = ctrl.select_for_chunk(identical_chunk)
        assert d.chosen_arm == 0
        assert d.tier_used == 2
        assert d.latency_anomaly_contributed is False
        ctrl.observe_feedback(d, kernel_ms=0.120)

    assert ctrl.bandit_select_count == 0
    assert ctrl.latency_anomaly_count == 0

    # Step 4 (current chunk): selected BEFORE observing latency! Cannot know chunk 4 is slow yet.
    d_curr = ctrl.select_for_chunk(identical_chunk)
    assert d_curr.chosen_arm == 0
    assert d_curr.tier_used == 2
    assert d_curr.used_bandit is False
    assert d_curr.latency_anomaly_contributed is False
    assert d_curr.reevaluation_triggered is False

    # Post-execution latency anomaly reported for chunk 4 on executed arm 0
    ctrl.observe_feedback(d_curr, kernel_ms=0.450)
    assert ctrl.latency_anomaly_count == 1
    assert d_curr.latency_anomaly_contributed is False  # Decision record for chunk 4 stays immutable

    # Step 5 (next decision): triggers LinUCB reevaluation while Arm 2 remains safely masked!
    d_next = ctrl.select_for_chunk(identical_chunk)
    assert d_next.latency_anomaly_contributed is True
    assert d_next.drift_detected is True
    assert d_next.strategy_relevant_drift is True
    assert d_next.reevaluation_triggered is True
    assert d_next.used_bandit is True
    assert d_next.linucb_invoked_on_reeval is True
    assert d_next.tier_used == 3
    assert d_next.decision_reason == "tier3_linucb_latency_anomaly"
    assert d_next.arm2_masked is True
    assert d_next.eligible_arms == (0, 1)

    # Normal recovery latency preserves Arm 2 masking
    ctrl.observe_feedback(d_next, kernel_ms=0.130)
    assert ctrl.arm2_masked is True

    # Next chunk without further anomaly returns cleanly to confident rule zone (Tier 2)
    d_post = ctrl.select_for_chunk(identical_chunk)
    assert d_post.latency_anomaly_contributed is False
    assert d_post.reevaluation_triggered is False
    assert d_post.tier_used == 2
    assert d_post.used_bandit is False
    ctrl.observe_feedback(d_post, kernel_ms=0.120)


# ---------------------------------------------------------------------------
# 9. Missing & zero latency feedback
# ---------------------------------------------------------------------------


def test_missing_and_zero_latency_feedback_safe() -> None:
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(enable_drift_detector=True),
        seed=5,
    )
    assert ctrl.drift_detector is not None
    ch = _make_confident_low_chunk(12288, seed=5)

    d0 = ctrl.select_for_chunk(ch)
    assert ctrl.observe_feedback(d0, kernel_ms=None) == 0.0
    assert ctrl._arm_ema_ms[d0.chosen_arm] is None
    assert ctrl.latency_feedback_count == 1
    assert ctrl.latency_anomaly_count == 0

    d1 = ctrl.select_for_chunk(ch)
    assert ctrl.observe_feedback(d1, kernel_ms=0.0) == 0.0
    assert ctrl.latency_feedback_count == 2
    assert ctrl.latency_anomaly_count == 0

    # Malformed latencies reject atomically without incrementing latency_feedback_count
    d2 = ctrl.select_for_chunk(ch)
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            ctrl.observe_feedback(d2, kernel_ms=bad)  # type: ignore[arg-type]
    assert ctrl.latency_feedback_count == 2
    ctrl.observe_feedback(d2, kernel_ms=0.12)
    assert ctrl.latency_feedback_count == 3


# ---------------------------------------------------------------------------
# 10. Tier 0 free of telemetry/LinUCB & 11. Periodic / anomaly probes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_bins", [256, 4096, 8192])
def test_tier0_free_of_telemetry_and_probes_work(num_bins: int) -> None:
    ctrl = HybridStrategyAwareController(
        num_bins=num_bins,
        config=HybridControllerConfig(
            enable_drift_detector=True,
            tier0_probe_interval=4,
            tier0_probe_arms=(0, 2),
            tier0_probe_revert_margin_ms=0.01,
        ),
        seed=3,
    )
    chunks = [
        ch
        for _, ch in generate_chunks(
            "rotating_dynamic", chunk_elements=2**14, num_chunks=6, num_bins=num_bins, seed=2, dtype="int32"
        )
    ]

    reasons = []
    for ch in chunks:
        dec = ctrl.select_for_chunk(ch)
        reasons.append(dec.decision_reason)
        assert dec.tier_used == 0
        assert dec.used_bandit is False
        assert dec.feat_extract_ms == 0.0
        assert dec.drift_detector_ran is False
        k = 0.04 if dec.chosen_arm == 1 else 0.20
        ctrl.observe_feedback(dec, kernel_ms=k)

    assert reasons == [
        "tier0_bypass",
        "tier0_bypass",
        "tier0_bypass",
        "tier0_probe",
        "tier0_bypass",
        "tier0_bypass",
    ]
    assert ctrl.subsample_extract_count == 0
    assert ctrl.drift_check_count == 0
    assert ctrl.bandit_select_count == 0
    assert ctrl.bandit_update_count == 0
    assert ctrl.tier0_probe_count == 1
    assert ctrl.latency_feedback_count == 6

    # Verify a Tier-0 latency spike triggers a lightweight Tier-0 probe (zero telemetry, zero LinUCB)
    d_spike_obs = ctrl.select_for_chunk(chunks[0])
    ctrl.observe_feedback(d_spike_obs, kernel_ms=0.40)  # Spike on Arm 1 after stable 0.04 baseline
    assert ctrl.latency_anomaly_count == 1

    d_probe_react = ctrl.select_for_chunk(chunks[1])
    assert d_probe_react.tier_used == 0
    assert d_probe_react.decision_reason == "tier0_probe"
    assert d_probe_react.reevaluation_triggered is True
    assert d_probe_react.latency_anomaly_contributed is True
    assert d_probe_react.used_bandit is False
    assert d_probe_react.feat_extract_ms == 0.0
    assert ctrl.subsample_extract_count == 0
    assert ctrl.drift_check_count == 0
    ctrl.observe_feedback(d_probe_react, kernel_ms=0.20)


# ---------------------------------------------------------------------------
# 12. Arm 2 masking safeguards under degradation vs recovery
# ---------------------------------------------------------------------------


def test_arm2_stays_masked_until_recovery_condition_met() -> None:
    gray = _make_gray_zone_chunk(12288, seed=17)
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(
            enable_drift_detector=True,
            enable_arm2_masking=True,
            arm2_probe_interval=0,
            arm2_unmask_degradation_ratio=1.25,
            arm2_unmask_margin_ms=0.01,
            arm2_unmask_confirmations=1,
            tie_break_order=(2, 0, 1),
        ),
        seed=17,
    )
    d0 = ctrl.select_for_chunk(gray)
    assert d0.eligible_arms == (0, 1)
    assert d0.chosen_arm == 0
    ctrl.observe_feedback(d0, kernel_ms=0.10)
    assert ctrl.arm2_masked is True

    # Severe degradation (> 0.10 * 1.25 + 0.01) triggers existing recovery unmasking
    d1 = ctrl.select_for_chunk(gray)
    ctrl.observe_feedback(d1, kernel_ms=0.45)
    assert ctrl.arm2_masked is False
    assert ctrl.arm2_mask_reversed is True

    d2 = ctrl.select_for_chunk(gray)
    assert d2.eligible_arms == (0, 1, 2)
    ctrl.observe_feedback(d2, kernel_ms=0.05)


# ---------------------------------------------------------------------------
# 13. No duplicate latency obs & 14. No duplicate feature extraction (call counts)
# ---------------------------------------------------------------------------


def test_no_duplicate_latency_or_feature_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {
        "subsample": 0,
        "coll_only": 0,
        "jsd": 0,
        "det_update": 0,
        "det_lat_non_none": 0,
    }

    orig_sub = hybrid_mod.fast_extract_subsample_features
    orig_coll = hybrid_mod.extract_collision_prob_only
    orig_jsd = hybrid_mod.fast_jensen_shannon_divergence

    def wrap_sub(*args, **kwargs):
        calls["subsample"] += 1
        return orig_sub(*args, **kwargs)

    def wrap_coll(*args, **kwargs):
        calls["coll_only"] += 1
        return orig_coll(*args, **kwargs)

    def wrap_jsd(*args, **kwargs):
        calls["jsd"] += 1
        return orig_jsd(*args, **kwargs)

    monkeypatch.setattr(hybrid_mod, "fast_extract_subsample_features", wrap_sub)
    monkeypatch.setattr(hybrid_mod, "extract_collision_prob_only", wrap_coll)
    monkeypatch.setattr(hybrid_mod, "fast_jensen_shannon_divergence", wrap_jsd)

    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(enable_drift_detector=True),
        seed=8,
    )
    assert ctrl.drift_detector is not None
    orig_det_update = ctrl.drift_detector.update
    orig_det_lat = ctrl.drift_detector.observe_latency

    def wrap_det_update(*args, **kwargs):
        calls["det_update"] += 1
        assert kwargs.get("is_probs", False) is True  # Reused probs vector, never raw resampling
        assert kwargs.get("observed_latency_ms") is None  # Latency never fed during selection
        return orig_det_update(*args, **kwargs)

    def wrap_det_lat(*args, **kwargs):
        obs_lat = kwargs.get("observed_latency_ms", args[1] if len(args) > 1 else None)
        if obs_lat is not None:
            calls["det_lat_non_none"] += 1
        return orig_det_lat(*args, **kwargs)

    monkeypatch.setattr(ctrl.drift_detector, "update", wrap_det_update)
    monkeypatch.setattr(ctrl.drift_detector, "observe_latency", wrap_det_lat)

    unif = _make_confident_low_chunk(12288, seed=2)
    gray = _make_gray_zone_chunk(12288, seed=7)
    skew = _make_confident_high_chunk(12288, 0.10, seed=9)
    stream = [unif, unif, gray, gray, skew]  # 3 Tier-2 chunks, 2 Tier-3 chunks

    for ch in stream:
        d = ctrl.select_for_chunk(ch)
        assert calls["det_lat_non_none"] == ctrl.latency_feedback_count
        ctrl.observe_feedback(d, kernel_ms=0.14)

    # Strictly 1 subsample per chunk, ZERO duplicate coll_only, JSD only on Tier 3 (2 calls),
    # and strictly 1 drift update + 1 latency observation per chunk (never during selection).
    assert calls["subsample"] == 5
    assert ctrl.subsample_extract_count == 5
    assert calls["coll_only"] == 0
    assert calls["jsd"] == 2
    assert calls["det_update"] == 5
    assert calls["det_lat_non_none"] == 5
    assert ctrl.latency_feedback_count == 5


# ---------------------------------------------------------------------------
# 15. Determinism, 16. Reset, 17. No future leakage, 18. Trace compatibility
# ---------------------------------------------------------------------------


def test_determinism_reset_no_future_leakage_and_trace_stream() -> None:
    unif = _make_confident_low_chunk(12288, seed=2)
    gray = _make_gray_zone_chunk(12288, seed=7)
    skew = _make_confident_high_chunk(12288, 0.11, seed=4)

    stream_a = [unif, unif, gray, gray, skew, gray, unif]
    stream_b = stream_a[:4] + [skew, skew, unif]
    lats = [0.12, 0.12, 0.19, 0.50, 0.18, 0.19, 0.12]

    cfg = HybridControllerConfig(enable_drift_detector=True)
    c1 = HybridStrategyAwareController(num_bins=12288, config=cfg, seed=11)
    c2 = HybridStrategyAwareController(num_bins=12288, config=cfg, seed=11)
    c_prefix = HybridStrategyAwareController(num_bins=12288, config=cfg, seed=11)

    res1 = []
    res2 = []
    res_pref = []
    for ch1, ch_b, k in zip(stream_a, stream_b, lats):
        d1 = c1.select_for_chunk(ch1)
        d2 = c2.select_for_chunk(ch1)
        dp = c_prefix.select_for_chunk(ch_b)
        res1.append(d1)
        res2.append(d2)
        res_pref.append(dp)
        c1.observe_feedback(d1, kernel_ms=k)
        c2.observe_feedback(d2, kernel_ms=k)
        c_prefix.observe_feedback(dp, kernel_ms=k)

    for x, y in zip(res1, res2):
        _assert_decisions_equal(x, y)
    for x, y in zip(res1[:4], res_pref[:4]):
        _assert_decisions_equal(x, y)
    assert np.allclose(c1.bandit.theta, c2.bandit.theta, atol=0.0)
    assert c1.drift_detector is not None and c2.drift_detector is not None
    assert c1.drift_detector.reference_signature == c2.drift_detector.reference_signature

    # Reset clears BOTH controller and drift detector state completely
    c1.reset()
    assert c1.drift_detector.state == "UNINITIALIZED"
    assert c1.drift_detector.reference_signature is None
    assert c1.bandit_update_count == 0
    assert c1.drift_check_count == 0
    assert c1.latency_feedback_count == 0
    assert c1.subsample_extract_count == 0

    fresh_after_reset = []
    for ch, k in zip(stream_a, lats):
        d = c1.select_for_chunk(ch)
        fresh_after_reset.append(d)
        c1.observe_feedback(d, kernel_ms=k)
    for x, y in zip(fresh_after_reset, res2):
        _assert_decisions_equal(x, y)

    # Trace stream helper with enable_drift_detector=True
    records = [
        {"workload": "uniform", "num_bins": 12288, "seed": 2, "chunk_id": i, "chunk": ch, "kernel_medians": [0.12, 0.18, 0.21]}
        for i, ch in enumerate(stream_a)
    ]
    trace = evaluate_hybrid_trace_stream(records, num_bins=12288, config=cfg, seed=11)
    assert len(trace["chosen_arms"]) == len(stream_a)
    assert trace["executed_arms"] == trace["chosen_arms"]
    assert all(trace["drift_detector_ran"])
    assert trace["strategy_relevant_drift_count"] >= 2

    # Precomputed scalar feature path works with drift detector enabled
    ctrl_pre = HybridStrategyAwareController(
        num_bins=12288,
        calibration=Seed1HybridCalibration(),
        config=cfg,
        seed=11,
    )
    rec0 = {
        "collision_prob": 0.00014,
        "norm_entropy": 0.99,
        "max_bin_share": 0.0004,
        "jsd_prev": 0.0,
    }
    rec1 = {
        "collision_prob": 0.0030,
        "norm_entropy": 0.85,
        "max_bin_share": 0.05,
        "jsd_prev": 0.45,
    }
    dp0 = ctrl_pre.select_from_precomputed_features(rec0)
    ctrl_pre.observe_feedback(dp0, kernel_ms=0.12)
    dp1 = ctrl_pre.select_from_precomputed_features(rec1)
    assert dp1.drift_detector_ran is True
    assert dp1.strategy_relevant_drift is True
    assert dp1.reevaluation_triggered is True
    assert dp1.chosen_arm == 1
