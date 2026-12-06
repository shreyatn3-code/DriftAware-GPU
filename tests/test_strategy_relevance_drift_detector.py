"""Phase 8.2 tests for StrategyRelevanceDriftDetector (unit, parity, stability, adversarial)."""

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

from src.adaptive_controller import TunedSeed1Params
from src.data_generator import generate_chunks
from src.optimized_drift_detector import OptimizedJSDDriftDetector
from src.strategy_relevance_drift_detector import (
    ContentionSignature,
    Seed1ContentionCalibration,
    StrategyRelevanceDriftConfig,
    StrategyRelevanceDriftDetector,
    compute_contention_signature,
)
from src.validate_data import (
    collision_probability,
    compute_histogram,
    compute_probabilities,
    max_bin_share,
    normalized_entropy,
)


def _uniform_like_probs(num_bins: int) -> np.ndarray:
    return np.full(num_bins, 1.0 / float(num_bins), dtype=np.float64)


def _probs_with_collision(num_bins: int, target_coll: float) -> np.ndarray:
    """Construct a valid sparse+tail probability vector matching ``target_coll`` cleanly."""
    # Single hot bin of weight w with remaining mass spread evenly over residual bins:
    # sum(p^2) = w^2 + (1 - w)^2 / (B - 1) ~ w^2 when w^2 >> 1/B.
    assert 1.0 / float(num_bins) < target_coll < 0.99
    # Solve w^2 + (1-w)^2/(B-1) = target_coll numerically via quadratic formula.
    b_rem = float(num_bins - 1)
    a = 1.0 + 1.0 / b_rem
    b = -2.0 / b_rem
    c = 1.0 / b_rem - target_coll
    disc = math.sqrt(max(0.0, b * b - 4.0 * a * c))
    w = (-b + disc) / (2.0 * a)
    p = np.full(num_bins, (1.0 - w) / b_rem, dtype=np.float64)
    p[0] = w
    p /= p.sum()
    return p


# ---------------------------------------------------------------------------
# 1. Identical consecutive chunks & 2. Bin-label permutation invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_bins", [256, 12288])
def test_identical_consecutive_chunks(num_bins: int) -> None:
    det = StrategyRelevanceDriftDetector(
        num_bins=num_bins,
        config=StrategyRelevanceDriftConfig(sample_size=None),
        seed=1,
    )
    rng = np.random.default_rng(100 + num_bins)
    chunk = rng.integers(0, num_bins, size=16_384, dtype=np.int32)

    r0 = det.update(chunk)
    assert r0.state_before == "UNINITIALIZED"
    assert r0.state_after == "STABLE"
    assert r0.decision_reason == "initial_reference_established"
    assert r0.drift_detected is False
    assert r0.strategy_relevant is False

    for step in range(1, 5):
        rk = det.update(chunk.copy())
        assert rk.step_index == step
        assert rk.drift_detected is False
        assert rk.strategy_relevant is False
        assert rk.decision_reason == "stationary"
        assert rk.delta_log_collision_prob == pytest.approx(0.0, abs=1e-12)
        assert rk.delta_normalized_entropy == pytest.approx(0.0, abs=1e-12)
        assert rk.delta_collision_prob == pytest.approx(0.0, abs=1e-12)
        assert rk.delta_max_bin_share == pytest.approx(0.0, abs=1e-12)
        assert rk.latency_anomaly is False


@pytest.mark.parametrize("num_bins", [256, 4096, 8192, 12288])
def test_bin_label_permutation_invariance(num_bins: int) -> None:
    rng = np.random.default_rng(2026 + num_bins)
    raw = rng.zipf(1.6, size=20_000) % num_bins
    raw = raw.astype(np.int32)

    perm = rng.permutation(num_bins).astype(np.int32)
    permuted_raw = perm[raw]

    sig_orig, ok_orig = compute_contention_signature(raw, num_bins=num_bins)
    sig_perm, ok_perm = compute_contention_signature(permuted_raw, num_bins=num_bins)
    assert ok_orig and ok_perm
    assert sig_orig.collision_prob == pytest.approx(sig_perm.collision_prob, abs=1e-12, rel=1e-12)
    assert sig_orig.log10_collision_prob == pytest.approx(
        sig_perm.log10_collision_prob, abs=1e-12, rel=1e-12
    )
    assert sig_orig.normalized_entropy == pytest.approx(
        sig_perm.normalized_entropy, abs=1e-12, rel=1e-12
    )
    assert sig_orig.max_bin_share == pytest.approx(sig_perm.max_bin_share, abs=1e-12, rel=1e-12)

    # Full-chunk sequential permutation preserves signature and stability (< 1e-12).
    det_full = StrategyRelevanceDriftDetector(
        num_bins=num_bins, config=StrategyRelevanceDriftConfig(sample_size=None), seed=7
    )
    r0 = det_full.update(raw)
    r1 = det_full.update(permuted_raw)
    assert r0.drift_detected is False
    assert r1.drift_detected is False
    assert r1.strategy_relevant is False
    assert r1.delta_log_collision_prob == pytest.approx(0.0, abs=1e-12)
    assert r1.delta_normalized_entropy == pytest.approx(0.0, abs=1e-12)

    # Seeded subsample comparison at identical step index preserves permutation invariance too.
    det_sub_a = StrategyRelevanceDriftDetector(num_bins=num_bins, seed=7)
    det_sub_b = StrategyRelevanceDriftDetector(num_bins=num_bins, seed=7)
    ra = det_sub_a.update(raw)
    rb = det_sub_b.update(permuted_raw)
    assert ra.current_signature.collision_prob == pytest.approx(
        rb.current_signature.collision_prob, abs=1e-12
    )

    # Sequential subsampled stream over permuted copies still stays non-drifting.
    det_seq = StrategyRelevanceDriftDetector(num_bins=num_bins, seed=7)
    det_seq.update(raw)
    r_seq = det_seq.update(permuted_raw)
    assert r_seq.drift_detected is False
    assert r_seq.strategy_relevant is False

    probs = compute_probabilities(compute_histogram(raw, num_bins=num_bins))
    probs_perm = probs[rng.permutation(num_bins)]
    det_p = StrategyRelevanceDriftDetector(num_bins=num_bins, seed=7)
    det_p.update(probs, is_probs=True)
    rp = det_p.update(probs_perm, is_probs=True)
    assert rp.drift_detected is False
    assert rp.strategy_relevant is False
    assert rp.delta_log_collision_prob == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Rotating hot-bin workloads vs JSD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_bins", [256, 12288])
def test_rotating_dynamic_workloads_suppress_label_churn(num_bins: int) -> None:
    det_rel = StrategyRelevanceDriftDetector(num_bins=num_bins, seed=1)
    jsd_thresh = 0.0989 if num_bins == 256 else 0.4230
    det_jsd = OptimizedJSDDriftDetector(
        num_bins=num_bins, threshold=jsd_thresh, sample_size=16_384, seed=1
    )

    rel_triggers = 0
    drift_triggers = 0
    jsd_triggers = 0
    for _, chunk in generate_chunks(
        "rotating_dynamic", chunk_elements=32_768, num_chunks=25, num_bins=num_bins, seed=1
    ):
        res_rel = det_rel.update(chunk)
        res_jsd = det_jsd.update(chunk)
        drift_triggers += int(res_rel.drift_detected)
        rel_triggers += int(res_rel.strategy_relevant)
        jsd_triggers += int(res_jsd.drift_flag)

    assert jsd_triggers >= 20
    assert drift_triggers == 0
    assert rel_triggers == 0


# ---------------------------------------------------------------------------
# 4. Uniform->Moderate & 5. Moderate->Extreme transitions
# ---------------------------------------------------------------------------


def test_uniform_to_moderate_skew_transition_by_bin_regime() -> None:
    # At 12288 bins: scheduled_dynamic (16 chunks => phase switches at 4, 8, 12).
    # Chunk 4 transitions uniform -> moderate_skew across rule_coll_cutoff -> relevant.
    det_hi = StrategyRelevanceDriftDetector(num_bins=12288, seed=1)
    chunks_sched = list(
        generate_chunks(
            "scheduled_dynamic", chunk_elements=32_768, num_chunks=16, num_bins=12288, seed=1
        )
    )
    results_hi = [det_hi.update(chunk) for _, chunk in chunks_sched]
    # Stationary uniform chunks [0..3] stay quiet; chunk 4 triggers relevant transition.
    assert all(not results_hi[i].strategy_relevant for i in range(4))
    assert results_hi[4].drift_detected is True
    assert results_hi[4].strategy_relevant is True
    assert results_hi[4].boundary_crossed is True
    assert results_hi[4].decision_reason in (
        "strategy_relevant_cutoff_crossed",
        "strategy_relevant_gray_zone_exited",
        "strategy_relevant_zone_transition",
    )

    # At 256 bins (below bypass_bins_cutoff): contention changes (drift_detected=True)
    # while preferred strategy remains Arm 1 (strategy_relevant=False).
    det_low = StrategyRelevanceDriftDetector(num_bins=256, seed=1)
    chunks_low = list(
        generate_chunks(
            "scheduled_dynamic", chunk_elements=32_768, num_chunks=16, num_bins=256, seed=1
        )
    )
    results_low = [det_low.update(chunk) for _, chunk in chunks_low]
    assert results_low[4].drift_detected is True
    assert results_low[4].strategy_relevant is False
    assert results_low[4].decision_reason == "contention_drift_low_bins_bypass"


def test_moderate_to_extreme_skew_is_not_strategy_relevant() -> None:
    det = StrategyRelevanceDriftDetector(num_bins=12288, seed=1)
    mod_chunks = [
        ch
        for _, ch in generate_chunks(
            "moderate_skew", chunk_elements=32_768, num_chunks=4, num_bins=12288, seed=1
        )
    ]
    ext_chunks = [
        ch
        for _, ch in generate_chunks(
            "extreme_skew", chunk_elements=32_768, num_chunks=4, num_bins=12288, seed=1
        )
    ]
    for ch in mod_chunks:
        r = det.update(ch)
        assert r.strategy_relevant is False

    r_jump = det.update(ext_chunks[0])
    assert r_jump.drift_detected is True
    assert r_jump.contention_shift_detected is True
    assert r_jump.strategy_relevant is False
    assert r_jump.zone_before == "confident_high"
    assert r_jump.zone_after == "confident_high"
    assert r_jump.decision_reason == "contention_drift_strategy_invariant"
    assert r_jump.state_after == "NON_RELEVANT_DRIFT"


# ---------------------------------------------------------------------------
# 6. Gray-zone entry and exit
# ---------------------------------------------------------------------------


def test_gray_zone_entry_interior_stability_and_exit() -> None:
    cal = Seed1ContentionCalibration()
    det = StrategyRelevanceDriftDetector(
        num_bins=12288,
        calibration=cal,
        config=StrategyRelevanceDriftConfig(sample_size=None, beta=0.2),
        seed=1,
    )
    p_low = _uniform_like_probs(12288)  # coll ~ 8.1e-5 < gray_zone_low (4.15e-4)
    p_gray_1 = _probs_with_collision(12288, cal.rule_coll_cutoff * 0.9)  # inside gray zone
    p_gray_2 = _probs_with_collision(12288, cal.rule_coll_cutoff * 1.05)  # still gray zone
    p_high = _probs_with_collision(12288, cal.gray_zone_high * 2.0)  # confident_high

    r0 = det.update(p_low, is_probs=True)
    assert r0.zone_after == "confident_low"
    assert r0.strategy_relevant is False

    r_enter = det.update(p_gray_1, is_probs=True)
    assert r_enter.drift_detected is True
    assert r_enter.strategy_relevant is True
    assert r_enter.zone_before == "confident_low"
    assert r_enter.zone_after == "gray_zone"
    assert r_enter.decision_reason == "strategy_relevant_gray_zone_entered"

    # Small fluctuation remaining strictly inside gray zone must not re-trigger.
    r_inside = det.update(p_gray_2, is_probs=True)
    assert r_inside.zone_after == "gray_zone"
    assert r_inside.strategy_relevant is False

    # Exit gray zone into confident_high.
    r_exit_hi = det.update(p_high, is_probs=True)
    assert r_exit_hi.drift_detected is True
    assert r_exit_hi.strategy_relevant is True
    assert r_exit_hi.zone_before == "gray_zone"
    assert r_exit_hi.zone_after == "confident_high"
    assert r_exit_hi.decision_reason == "strategy_relevant_gray_zone_exited"

    # Enter gray zone from high and exit back to confident_low.
    r_reenter = det.update(p_gray_1, is_probs=True)
    assert r_reenter.strategy_relevant is True
    assert r_reenter.decision_reason == "strategy_relevant_gray_zone_entered"

    r_exit_lo = det.update(p_low, is_probs=True)
    assert r_exit_lo.strategy_relevant is True
    assert r_exit_lo.zone_after == "confident_low"
    assert r_exit_lo.decision_reason == "strategy_relevant_gray_zone_exited"


# ---------------------------------------------------------------------------
# 7. Latency anomaly & 8. Missing latency feedback
# ---------------------------------------------------------------------------


def test_latency_anomaly_with_stable_contention_and_missing_feedback() -> None:
    det = StrategyRelevanceDriftDetector(
        num_bins=12288,
        config=StrategyRelevanceDriftConfig(
            sample_size=None,
            min_latency_observations=3,
            latency_kappa=4.0,
            latency_min_relative_margin=0.25,
            latency_min_abs_margin_ms=0.01,
        ),
        seed=1,
    )
    chunk = np.arange(12288, dtype=np.int32)

    # First missing latency feedback: should never trigger latency anomaly.
    r0 = det.update(chunk, arm_id=0, observed_latency_ms=None)
    assert r0.latency_anomaly is False
    assert r0.latency_observation is not None
    assert r0.latency_observation.reason == "missing_latency_feedback"

    # Build causal baseline (3 nominal observations; still below threshold during warmup).
    for k_ms in (0.120, 0.122, 0.119, 0.121):
        rk = det.update(chunk, arm_id=0, observed_latency_ms=k_ms)
        assert rk.drift_detected is False
        assert rk.strategy_relevant is False
        assert rk.latency_anomaly is False

    # Contention remains completely identical, but observed execution latency spikes.
    # Confirms detection reacts post-execution on feedback rather than zero-chunk prediction.
    r_spike = det.update(chunk, arm_id=0, observed_latency_ms=0.350)
    assert r_spike.contention_shift_detected is False
    assert r_spike.delta_log_collision_prob == pytest.approx(0.0, abs=1e-12)
    assert r_spike.delta_normalized_entropy == pytest.approx(0.0, abs=1e-12)
    assert r_spike.latency_anomaly is True
    assert r_spike.drift_detected is True
    assert r_spike.strategy_relevant is True
    assert r_spike.decision_reason == "latency_anomaly_stable_contention"
    assert r_spike.state_after == "RELEVANT_TRANSITION_RESET"
    assert r_spike.latency_observation is not None
    assert r_spike.latency_observation.history_count == 4  # Outlier did not poison baseline.

    # Separate standalone observe_latency check on an arm with constant history (MAD=0).
    for _ in range(4):
        obs_c = det.observe_latency(arm_id=1, observed_latency_ms=0.150)
        assert obs_c.anomaly_detected is False
    assert det.observe_latency(arm_id=1, observed_latency_ms=0.151).anomaly_detected is False
    assert det.observe_latency(arm_id=1, observed_latency_ms=0.300).anomaly_detected is True


def test_missing_latency_across_entire_stream() -> None:
    det = StrategyRelevanceDriftDetector(num_bins=12288, seed=2)
    for _, ch in generate_chunks(
        "uniform", chunk_elements=16_384, num_chunks=6, num_bins=12288, seed=2
    ):
        res = det.update(ch)
        assert res.latency_anomaly is False


# ---------------------------------------------------------------------------
# 9. Zero and malformed input handling
# ---------------------------------------------------------------------------


def test_zero_empty_and_malformed_inputs_fail_safely() -> None:
    with pytest.raises(ValueError):
        StrategyRelevanceDriftDetector(num_bins=1)
    with pytest.raises(ValueError):
        StrategyRelevanceDriftDetector(num_bins=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        StrategyRelevanceDriftConfig(beta=0.0)
    with pytest.raises(ValueError):
        StrategyRelevanceDriftConfig(beta=1.2)
    with pytest.raises(ValueError):
        StrategyRelevanceDriftConfig(delta_log_coll_threshold=-0.1)
    with pytest.raises(ValueError):
        Seed1ContentionCalibration(gray_zone_low=0.01, rule_coll_cutoff=0.005)

    det = StrategyRelevanceDriftDetector(num_bins=256, seed=1)

    # Empty chunk before init preserves UNINITIALIZED state.
    r_empty = det.update(np.array([], dtype=np.int32))
    assert r_empty.decision_reason == "empty_or_zero_input"
    assert r_empty.drift_detected is False
    assert r_empty.strategy_relevant is False
    assert det.state == "UNINITIALIZED"
    assert det.reference_signature is None

    # Establish reference using valid array, including valid bin-0 extreme skew (all zeros).
    all_bin0 = np.zeros(1024, dtype=np.int32)
    r_init = det.update(all_bin0, arm_id=1, observed_latency_ms=0.0)  # zero latency ignored safely
    assert det.state == "STABLE"
    assert r_init.current_signature.collision_prob == pytest.approx(1.0)
    assert r_init.current_signature.normalized_entropy == pytest.approx(0.0)
    assert r_init.current_signature.max_bin_share == pytest.approx(1.0)
    assert r_init.latency_anomaly is False
    ref_snapshot = det.reference_signature

    # All-zero probability vector returns safe zero-drift without altering reference.
    r_zero_probs = det.update(np.zeros(256, dtype=np.float64), is_probs=True)
    assert r_zero_probs.decision_reason == "empty_or_zero_input"
    assert det.reference_signature == ref_snapshot

    # Malformed inputs raise ValueError atomically without mutating reference.
    for bad in (
        None,
        np.ones((2, 4), dtype=np.int32),
        np.array([1.5, 2.5], dtype=np.float64),
        np.array([True, False]),
        np.array([-1, 0], dtype=np.int32),
        np.array([0, 256], dtype=np.int32),
    ):
        with pytest.raises(ValueError):
            det.update(bad)  # type: ignore[arg-type]

    for bad_probs in (
        np.zeros(128, dtype=np.float64),
        np.array([-0.1] + [0.0] * 255, dtype=np.float64),
        np.array([np.nan] + [0.0] * 255, dtype=np.float64),
    ):
        with pytest.raises(ValueError):
            det.update(bad_probs, is_probs=True)

    for bad_lat, aid in ((-0.5, 1), (float("nan"), 1), (float("inf"), 1), (0.2, None)):
        with pytest.raises(ValueError):
            det.update(all_bin0, arm_id=aid, observed_latency_ms=bad_lat)

    assert det.reference_signature == ref_snapshot


# ---------------------------------------------------------------------------
# 10. Reference smoothing & 11. Reset after relevant drift
# ---------------------------------------------------------------------------


def test_reference_smoothing_and_reset_on_relevant_drift() -> None:
    beta = 0.25
    det = StrategyRelevanceDriftDetector(
        num_bins=12288,
        config=StrategyRelevanceDriftConfig(
            sample_size=None,
            beta=beta,
            delta_log_coll_threshold=0.25,
            delta_entropy_threshold=0.10,
            reset_on_relevant_drift=True,
        ),
        seed=1,
    )
    p0 = _probs_with_collision(12288, 0.00015)
    p1 = _probs_with_collision(12288, 0.00019)  # stationary jitter inside confident_low

    det.update(p0, is_probs=True)
    sig0 = det.reference_signature
    assert sig0 is not None

    r1 = det.update(p1, is_probs=True)
    assert r1.drift_detected is False
    expected_coll = (1.0 - beta) * sig0.collision_prob + beta * r1.current_signature.collision_prob
    expected_ent = (1.0 - beta) * sig0.normalized_entropy + beta * r1.current_signature.normalized_entropy
    assert det.reference_signature is not None
    assert det.reference_signature.collision_prob == pytest.approx(expected_coll, abs=1e-12)
    assert det.reference_signature.normalized_entropy == pytest.approx(expected_ent, abs=1e-12)

    # Trigger strategy-relevant jump to confident_high -> reference resets cleanly to curr.
    p_hi = _probs_with_collision(12288, 0.010)
    r_jump = det.update(p_hi, is_probs=True)
    assert r_jump.strategy_relevant is True
    assert r_jump.state_after == "RELEVANT_TRANSITION_RESET"
    assert det.reference_signature == r_jump.current_signature

    # Subsequent chunk at p_hi should immediately see stationary state.
    r_post = det.update(p_hi, is_probs=True)
    assert r_post.drift_detected is False
    assert r_post.strategy_relevant is False
    assert r_post.state_before == "RELEVANT_TRANSITION_RESET"
    assert r_post.state_after == "STABLE"

    det.reset_arm_latency(0)
    det.reset_reference()
    assert det.state == "UNINITIALIZED"
    assert det.reference_signature is None

    det.reset()
    assert det.step_index == 0


# ---------------------------------------------------------------------------
# 12. Determinism & 13. No future-chunk leakage
# ---------------------------------------------------------------------------


def test_deterministic_behavior_and_no_future_chunk_leakage() -> None:
    stream_a: List[np.ndarray] = [
        ch
        for _, ch in generate_chunks(
            "scheduled_dynamic", chunk_elements=20_000, num_chunks=16, num_bins=12288, seed=2
        )
    ]
    stream_b = list(stream_a[:8]) + [
        ch
        for _, ch in generate_chunks(
            "extreme_skew", chunk_elements=20_000, num_chunks=8, num_bins=12288, seed=4
        )
    ]

    det1 = StrategyRelevanceDriftDetector(num_bins=12288, seed=99)
    det2 = StrategyRelevanceDriftDetector(num_bins=12288, seed=99)
    det_alt = StrategyRelevanceDriftDetector(num_bins=12288, seed=99)

    latencies = [0.12 + 0.001 * (i % 3) for i in range(16)]
    res1 = [det1.update(ch, arm_id=0, observed_latency_ms=lat) for ch, lat in zip(stream_a, latencies)]
    res2 = [det2.update(ch, arm_id=0, observed_latency_ms=lat) for ch, lat in zip(stream_a, latencies)]
    res_alt = [
        det_alt.update(ch, arm_id=0, observed_latency_ms=lat) for ch, lat in zip(stream_b, latencies)
    ]

    assert res1 == res2
    # Prefix [0..7] must be bit-identical regardless of what chunks arrive after step 7.
    assert res1[:8] == res_alt[:8]


# ---------------------------------------------------------------------------
# 14. Configurable thresholds, beta, & Seed1ContentionCalibration
# ---------------------------------------------------------------------------


def test_configurable_thresholds_beta_and_calibration_conversion() -> None:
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
    cal = Seed1ContentionCalibration.from_tuned_seed1_params(tuned)
    assert cal.rule_coll_cutoff == pytest.approx(tuned.rule_coll_cutoff)
    assert cal.gray_zone_low == pytest.approx(0.5 * tuned.rule_coll_cutoff)
    assert cal.gray_zone_high == pytest.approx(2.0 * tuned.rule_coll_cutoff)

    # Tight vs loose delta_log_coll_threshold changes detection sensitivity deterministically.
    p_a = _probs_with_collision(12288, 0.0030)
    p_b = _probs_with_collision(12288, 0.0045)  # delta_log10 ~ 0.176

    det_tight = StrategyRelevanceDriftDetector(
        num_bins=12288,
        calibration=cal,
        config=StrategyRelevanceDriftConfig(delta_log_coll_threshold=0.10, sample_size=None),
    )
    det_loose = StrategyRelevanceDriftDetector(
        num_bins=12288,
        calibration=cal,
        config=StrategyRelevanceDriftConfig(delta_log_coll_threshold=0.30, sample_size=None),
    )
    det_tight.update(p_a, is_probs=True)
    det_loose.update(p_a, is_probs=True)
    assert det_tight.update(p_b, is_probs=True).drift_detected is True
    assert det_loose.update(p_b, is_probs=True).drift_detected is False

    # Disabling respect_low_bins_bypass lets threshold crossings at custom cutoff count as relevant.
    cal_256 = Seed1ContentionCalibration(
        bypass_bins_cutoff=12288,
        rule_bins_cutoff=256,
        rule_coll_cutoff=0.015,
        gray_zone_low=0.008,
        gray_zone_high=0.030,
    )
    det_nobypass = StrategyRelevanceDriftDetector(
        num_bins=256,
        calibration=cal_256,
        config=StrategyRelevanceDriftConfig(respect_low_bins_bypass=False, sample_size=None),
    )
    det_nobypass.update(_uniform_like_probs(256), is_probs=True)  # coll=0.0039 < 0.008
    r_cross = det_nobypass.update(_probs_with_collision(256, 0.05), is_probs=True)
    assert r_cross.strategy_relevant is True


# ---------------------------------------------------------------------------
# 15. Numerical stability & baseline parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_bins", [256, 12288])
def test_numerical_stability_sparse_and_highly_skewed(num_bins: int) -> None:
    single = np.zeros(num_bins, dtype=np.float64)
    single[min(42, num_bins - 1)] = 1.0

    two_bin = np.zeros(num_bins, dtype=np.float64)
    two_bin[0] = 0.5
    two_bin[num_bins - 1] = 0.5

    subnormal_tail = np.zeros(num_bins, dtype=np.float64)
    subnormal_tail[0] = 1.0 - 1e-15
    subnormal_tail[1] = 1e-15

    for vec in (single, two_bin, subnormal_tail):
        sig, valid = compute_contention_signature(vec, num_bins=num_bins, is_probs=True)
        assert valid is True
        assert math.isfinite(sig.collision_prob)
        assert math.isfinite(sig.log10_collision_prob)
        assert math.isfinite(sig.normalized_entropy)
        assert math.isfinite(sig.max_bin_share)
        assert 1.0 / float(num_bins) - 1e-15 <= sig.collision_prob <= 1.0 + 1e-15
        assert 0.0 <= sig.normalized_entropy <= 1.0
        assert sig.collision_prob == pytest.approx(collision_probability(vec), abs=1e-12)
        assert sig.normalized_entropy == pytest.approx(
            normalized_entropy(vec, num_bins=num_bins), abs=1e-12
        )
        assert sig.max_bin_share == pytest.approx(max_bin_share(vec), abs=1e-12)


# ---------------------------------------------------------------------------
# 16. Synthetic adversarial tests: signature changes, preferred strategy fixed
# ---------------------------------------------------------------------------


def test_synthetic_adversarial_signature_changes_without_strategy_change() -> None:
    cal = Seed1ContentionCalibration()
    det = StrategyRelevanceDriftDetector(
        num_bins=12288,
        calibration=cal,
        config=StrategyRelevanceDriftConfig(
            sample_size=None,
            delta_log_coll_threshold=0.15,
            delta_entropy_threshold=0.05,
        ),
        seed=1,
    )

    # Case A: Both vectors strictly in confident_low (< gray_zone_low ~ 4.15e-4),
    # yet collision probability jumps 3x (log10 delta ~ 0.48 > 0.15) -> Arm 0 stays optimal.
    p_low_a = _probs_with_collision(12288, 0.00010)
    p_low_b = _probs_with_collision(12288, 0.00032)
    det.update(p_low_a, is_probs=True)
    res_a = det.update(p_low_b, is_probs=True)
    assert res_a.drift_detected is True
    assert res_a.strategy_relevant is False
    assert res_a.zone_before == "confident_low"
    assert res_a.zone_after == "confident_low"
    assert res_a.decision_reason == "contention_drift_strategy_invariant"

    # Case B: Equal-collision entropy-only collapse strictly in confident_high (> gray_zone_high).
    # p_many: 100 equal bins -> coll = 0.01, entropy = log2(100)/log2(12288) ~ 0.489.
    # p_one_heavy: 1 hot bin (~0.095) + remaining mass over 12287 uniform bins ->
    # coll ~ 0.01 also, but entropy jumps to ~0.94!
    det.reset()
    p_many = np.zeros(12288, dtype=np.float64)
    p_many[:100] = 0.01
    p_one_heavy = _probs_with_collision(12288, 0.010)

    r_init = det.update(p_many, is_probs=True)
    r_adv = det.update(p_one_heavy, is_probs=True)
    assert abs(r_adv.delta_log_collision_prob) < 0.05
    assert abs(r_adv.delta_normalized_entropy) > 0.30
    assert r_adv.drift_detected is True
    assert r_adv.strategy_relevant is False
    assert r_init.zone_after == "confident_high"
    assert r_adv.zone_after == "confident_high"
    assert r_adv.decision_reason == "contention_drift_strategy_invariant"
