"""Phase 8.5 Optimization Tests: Precomputed Contention Signature & Fast Exact MAD."""

from __future__ import annotations

import math
import py_compile
import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.strategy_relevance_drift_detector as det_mod
from src.data_generator import generate_chunks
from src.hybrid_strategy_aware_controller import (
    HybridControllerConfig,
    HybridStrategyAwareController,
)
from src.strategy_relevance_drift_detector import (
    ContentionSignature,
    StrategyRelevanceDriftConfig,
    StrategyRelevanceDriftDetector,
    compute_contention_signature,
    compute_rolling_median_mad,
    validate_contention_signature,
)


def _assert_drift_results_equivalent(r_prob, r_sig, atol: float = 1e-12) -> None:
    assert r_sig.drift_detected == r_prob.drift_detected
    assert r_sig.strategy_relevant == r_prob.strategy_relevant
    assert r_sig.decision_reason == r_prob.decision_reason
    assert r_sig.state_before == r_prob.state_before
    assert r_sig.state_after == r_prob.state_after
    assert r_sig.contention_shift_detected == r_prob.contention_shift_detected
    assert r_sig.boundary_crossed == r_prob.boundary_crossed
    assert r_sig.zone_before == r_prob.zone_before
    assert r_sig.zone_after == r_prob.zone_after
    assert r_sig.latency_anomaly == r_prob.latency_anomaly
    assert r_sig.step_index == r_prob.step_index
    assert r_sig.current_signature.collision_prob == pytest.approx(
        r_prob.current_signature.collision_prob, abs=atol
    )
    assert r_sig.current_signature.normalized_entropy == pytest.approx(
        r_prob.current_signature.normalized_entropy, abs=atol
    )
    assert r_sig.current_signature.max_bin_share == pytest.approx(
        r_prob.current_signature.max_bin_share, abs=atol
    )
    if r_prob.reference_signature is not None:
        assert r_sig.reference_signature is not None
        assert r_sig.reference_signature.collision_prob == pytest.approx(
            r_prob.reference_signature.collision_prob, abs=atol
        )
        assert r_sig.reference_signature.normalized_entropy == pytest.approx(
            r_prob.reference_signature.normalized_entropy, abs=atol
        )


# ---------------------------------------------------------------------------
# Optimization A: Module Compilation, Precomputed Signature Equivalence & Validation
# ---------------------------------------------------------------------------


def test_modules_compile_and_original_probs_api_compatible() -> None:
    py_compile.compile(
        str(PROJECT_ROOT / "src" / "strategy_relevance_drift_detector.py"),
        doraise=True,
    )
    py_compile.compile(
        str(PROJECT_ROOT / "src" / "hybrid_strategy_aware_controller.py"),
        doraise=True,
    )
    det = StrategyRelevanceDriftDetector(num_bins=256, seed=1)
    p = np.full(256, 1.0 / 256.0, dtype=np.float64)
    r_pos = det.update(p, True)
    r_kw = det.update(p, is_probs=True)
    assert r_pos.decision_reason == "initial_reference_established"
    assert r_kw.drift_detected is False
    assert r_kw.state_after == "STABLE"
    assert det.step_index == 2


@pytest.mark.parametrize("num_bins", [256, 12288])
@pytest.mark.parametrize("workload", ["scheduled_dynamic", "rotating_dynamic"])
def test_precomputed_signature_matches_probs_update_exactly(num_bins: int, workload: str) -> None:
    chunks = [
        ch
        for _, ch in generate_chunks(
            workload, chunk_elements=2**15, num_chunks=16, num_bins=num_bins, seed=2, dtype="int32"
        )
    ]
    cfg = StrategyRelevanceDriftConfig(sample_size=None)
    det_prob = StrategyRelevanceDriftDetector(num_bins=num_bins, config=cfg, seed=2)
    det_sig_api = StrategyRelevanceDriftDetector(num_bins=num_bins, config=cfg, seed=2)
    det_sig_kw = StrategyRelevanceDriftDetector(num_bins=num_bins, config=cfg, seed=2)

    for step, ch in enumerate(chunks):
        hist = np.bincount(ch, minlength=num_bins).astype(np.float64)
        probs = hist / hist.sum()
        sig, valid = compute_contention_signature(probs, num_bins=num_bins, is_probs=True)
        assert valid is True

        r_prob = det_prob.update(probs, is_probs=True)
        r_api = det_sig_api.update_from_signature(sig)
        r_kw = det_sig_kw.update(probs, is_probs=True, precomputed_signature=sig)

        _assert_drift_results_equivalent(r_prob, r_api)
        _assert_drift_results_equivalent(r_prob, r_kw)
        assert det_sig_api.state == det_prob.state == det_sig_kw.state
        assert det_sig_api.step_index == det_prob.step_index == det_sig_kw.step_index == step + 1
        assert det_sig_api.reference_signature is not None and det_prob.reference_signature is not None
        assert det_sig_kw.reference_signature is not None
        assert det_sig_api.reference_signature.collision_prob == pytest.approx(
            det_prob.reference_signature.collision_prob, abs=1e-12
        )
        assert det_sig_kw.reference_signature.normalized_entropy == pytest.approx(
            det_prob.reference_signature.normalized_entropy, abs=1e-12
        )


def test_precomputed_signature_gray_zone_transitions() -> None:
    cal_det_a = StrategyRelevanceDriftDetector(num_bins=12288, seed=1)
    cal_det_b = StrategyRelevanceDriftDetector(num_bins=12288, seed=1)
    cal = cal_det_a.calibration

    # Build deterministic probabilities spanning confident_low -> gray_zone -> confident_high -> confident_low
    p_low = np.full(12288, 1.0 / 12288.0, dtype=np.float64)
    p_gray = np.full(12288, 0.97 / 12287.0, dtype=np.float64)
    p_gray[0] = 0.03
    p_gray /= p_gray.sum()
    p_high = np.full(12288, 0.90 / 12287.0, dtype=np.float64)
    p_high[0] = 0.10
    p_high /= p_high.sum()

    for vec in (p_low, p_gray, p_high, p_low):
        sig, _ = compute_contention_signature(vec, num_bins=12288, is_probs=True)
        r_p = cal_det_a.update(vec, is_probs=True)
        r_s = cal_det_b.update_from_signature(sig)
        _assert_drift_results_equivalent(r_p, r_s)
        assert (r_s.zone_after == "gray_zone") == (cal.gray_zone_low <= sig.collision_prob <= cal.gray_zone_high)


def test_precomputed_signature_validation_rejects_malformed_safely() -> None:
    det = StrategyRelevanceDriftDetector(num_bins=12288, seed=1)
    p_unif = np.full(12288, 1.0 / 12288.0, dtype=np.float64)
    sig_ok, _ = compute_contention_signature(p_unif, num_bins=12288, is_probs=True)
    det.update_from_signature(sig_ok, arm_id=0, observed_latency_ms=0.12)
    ref_snap = det.reference_signature
    state_snap = det.state
    step_snap = det.step_index

    bad_sigs = [
        "not_a_signature",
        ContentionSignature(float("nan"), -3.0, 0.5, 0.1),
        ContentionSignature(0.01, float("inf"), 0.5, 0.1),
        ContentionSignature(-0.01, -2.0, 0.5, 0.1),  # negative collision_prob
        ContentionSignature(0.01, -2.0, -0.1, 0.1),  # negative entropy
        ContentionSignature(0.01, -2.0, 0.5, -0.1),  # negative max_bin_share
        ContentionSignature(1.5, math.log10(1.5), 0.5, 0.1),  # > 1.0
        ContentionSignature(0.01, -2.0, 1.2, 0.1),  # entropy > 1.0
        ContentionSignature(1e-6, -6.0, 0.99, 1e-3),  # coll < 1 / 12288
        ContentionSignature(0.01, -2.0, 0.99, 1e-5),  # mshare < 1 / 12288
        ContentionSignature(0.001, -3.0, 0.8, 0.10),  # mshare^2 (0.01) > coll (0.001)
        ContentionSignature(0.10, -1.0, 0.5, 0.05),  # coll (0.10) > mshare (0.05)
        ContentionSignature(0.85, math.log10(0.85), 0.1, 0.9),  # coll > 0.9^2 + 0.1^2 = 0.82
        ContentionSignature(0.25, math.log10(0.25), 0.0, 0.5),  # zero entropy when mshare < 1
        ContentionSignature(1.0, 0.0, 0.5, 1.0),  # positive entropy when mshare == 1
        ContentionSignature(0.0, math.log10(1e-12), 0.5, 0.0),  # zero coll with positive entropy
        ContentionSignature(0.001, -3.0, 0.05, 0.01),  # entropy below Renyi-2 lower bound
        ContentionSignature(0.5, math.log10(0.5), 0.99, 0.5),  # entropy above H_max(0.5, 12288)
        ContentionSignature(0.05, -3.0, 0.7, 0.10),  # wrong log10_collision_prob
        ContentionSignature(0.0, -5.0, 0.0, 0.0),  # inconsistent zero signature
    ]
    for bad in bad_sigs:
        with pytest.raises(ValueError):
            det.update_from_signature(bad)  # type: ignore[arg-type]
        assert det.reference_signature == ref_snap
        assert det.state == state_snap
        assert det.step_index == step_snap

    # Malformed latency with valid precomputed signature must not mutate detector state either
    for bad_lat, aid in ((-0.5, 0), (float("nan"), 0), (float("inf"), 0), (0.2, None)):
        with pytest.raises(ValueError):
            det.update_from_signature(sig_ok, arm_id=aid, observed_latency_ms=bad_lat)
        assert det.reference_signature == ref_snap
        assert det.state == state_snap
        assert det.step_index == step_snap

    # Exact valid zero signature handled cleanly without altering reference
    r_zero = det.update_from_signature(ContentionSignature.zero(log_eps=det.config.log_eps))
    assert r_zero.decision_reason == "empty_or_zero_input"
    assert det.reference_signature == ref_snap
    assert det.step_index == step_snap + 1


def test_precomputed_signature_skips_probability_vector_recomputation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid(*args, **kwargs):
        raise AssertionError("Probability vector should not be scanned/sorted on precomputed path!")

    monkeypatch.setattr(det_mod, "compute_contention_signature_from_probs", _forbid)
    monkeypatch.setattr(det_mod, "compute_contention_signature", _forbid)

    # Standalone detector check
    det = StrategyRelevanceDriftDetector(num_bins=12288, seed=1)
    sig = ContentionSignature.from_metrics(0.00014, 0.99, 0.0004, log_eps=det.config.log_eps)
    r = det.update_from_signature(sig)
    assert r.decision_reason == "initial_reference_established"

    # Integrated controller check at 12,288 bins: both raw chunk & precomputed feature paths
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(enable_drift_detector=True),
        seed=2,
    )
    ctrl_pre = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(enable_drift_detector=True),
        seed=2,
    )
    assert ctrl.drift_detector is not None and ctrl_pre.drift_detector is not None

    chunk_sigs: List[ContentionSignature] = []
    pre_sigs: List[ContentionSignature] = []
    orig_u1 = ctrl.drift_detector.update
    orig_u2 = ctrl_pre.drift_detector.update

    def spy_u1(*args, **kwargs):
        assert kwargs.get("precomputed_signature") is not None
        chunk_sigs.append(kwargs["precomputed_signature"])
        return orig_u1(*args, **kwargs)

    def spy_u2(*args, **kwargs):
        assert kwargs.get("precomputed_signature") is not None
        pre_sigs.append(kwargs["precomputed_signature"])
        return orig_u2(*args, **kwargs)

    monkeypatch.setattr(ctrl.drift_detector, "update", spy_u1)
    monkeypatch.setattr(ctrl_pre.drift_detector, "update", spy_u2)

    chunks = [
        ch
        for _, ch in generate_chunks(
            "scheduled_dynamic", chunk_elements=2**15, num_chunks=8, num_bins=12288, seed=2, dtype="int32"
        )
    ]
    for idx, ch in enumerate(chunks):
        dec = ctrl.select_for_chunk(ch)
        assert dec.drift_detector_ran is True
        ctrl.observe_feedback(dec, kernel_ms=0.14)

        # Equivalent input passed to select_from_precomputed_features (even with probs included)
        s = chunk_sigs[-1]
        dummy_probs = np.zeros(12288, dtype=np.float64)
        dec_pre = ctrl_pre.select_from_precomputed_features(
            {
                "collision_prob": s.collision_prob,
                "norm_entropy": s.normalized_entropy,
                "max_bin_share": s.max_bin_share,
                "jsd_prev": 0.0,
                "probs": dummy_probs,
            }
        )
        assert dec_pre.drift_detector_ran is True
        assert pre_sigs[-1] == s
        ctrl_pre.observe_feedback(dec_pre, kernel_ms=0.14)
        assert len(chunk_sigs) == idx + 1
        assert len(pre_sigs) == idx + 1

    assert ctrl.subsample_extract_count == 8
    assert ctrl.drift_check_count == 8
    assert ctrl_pre.drift_check_count == 8


def test_tier0_skips_drift_detector_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    ctrl = HybridStrategyAwareController(
        num_bins=256,
        config=HybridControllerConfig(
            enable_drift_detector=True,
            tier0_probe_interval=3,
        ),
        seed=2,
    )
    assert ctrl.drift_detector is not None
    det_calls = 0

    def spy_update(*args, **kwargs):
        nonlocal det_calls
        det_calls += 1
        return None

    monkeypatch.setattr(ctrl.drift_detector, "update", spy_update)

    rng = np.random.default_rng(2)
    chunks = [rng.integers(0, 256, size=2**14, dtype=np.int32) for _ in range(6)]
    for ch in chunks:
        dec = ctrl.select_for_chunk(ch)
        assert dec.tier_used == 0
        assert dec.drift_detector_ran is False
        assert dec.drift_check_ms == 0.0
        ctrl.observe_feedback(dec, kernel_ms=0.04)

    assert det_calls == 0
    assert ctrl.drift_check_count == 0
    assert ctrl.subsample_extract_count == 0
    assert ctrl.drift_detector.step_index == 0


# ---------------------------------------------------------------------------
# Optimization B: Exact Rolling Median/MAD Latency Anomaly Parity & Boundaries
# ---------------------------------------------------------------------------


def test_rolling_median_mad_exact_parity_with_numpy_across_window_sizes() -> None:
    rng = np.random.default_rng(314)
    # Cover odd, even, duplicate, constant (MAD=0), and heterogeneous windows
    cases = [
        [0.15],
        [0.15, 0.15, 0.15],
        [0.12, 0.18, 0.14, 0.16],
        [0.10, 0.10, 0.25, 0.25, 0.15],
    ] + [rng.uniform(0.05, 0.50, size=w).tolist() for w in range(1, 22)]

    for vals in cases:
        arr = np.asarray(vals, dtype=np.float64)
        np_med = float(np.median(arr))
        np_mad = float(np.median(np.abs(arr - np_med)))
        py_med, py_mad = compute_rolling_median_mad(vals)
        assert py_med == pytest.approx(np_med, abs=1e-15, rel=1e-15)
        assert py_mad == pytest.approx(np_mad, abs=1e-15, rel=1e-15)
    with pytest.raises(ValueError):
        compute_rolling_median_mad([])


def test_latency_anomaly_thresholds_eviction_and_tier0_causal_retention() -> None:
    cfg = StrategyRelevanceDriftConfig(
        latency_window_size=5,
        min_latency_observations=3,
        latency_kappa=4.0,
        latency_min_relative_margin=0.25,
        latency_min_abs_margin_ms=0.01,
        update_latency_on_anomaly=False,
    )
    det = StrategyRelevanceDriftDetector(num_bins=256, config=cfg, seed=1)

    # Seed 5 observations [0.10, 0.11, 0.09, 0.10, 0.12]
    for v in (0.10, 0.11, 0.09, 0.10, 0.12):
        obs = det.observe_latency(arm_id=1, observed_latency_ms=v)
        assert obs.anomaly_detected is False

    # Verify eviction: push 5 higher nominal readings (within band, e.g., 0.125)
    # Note: prior ema ~ 0.107; threshold = max(4*1.4826*0.01=0.0593, 0.25*0.107, 0.01) = 0.0593.
    for _ in range(5):
        obs_evict = det.observe_latency(arm_id=1, observed_latency_ms=0.14)
        assert obs_evict.anomaly_detected is False
    assert len(det._arm_latency[1].history) == 5
    assert list(det._arm_latency[1].history) == [0.14] * 5

    # Now history is constant [0.14]*5 -> MAD=0 -> floor = max(0.25 * ema, 0.01)
    prior_ema = det._arm_latency[1].ema_ms
    assert prior_ema is not None
    thresh = max(0.25 * prior_ema, 0.01)
    # Just below threshold -> NOT anomalous; just above -> ANOMALOUS (and does not poison history)
    obs_ok = det.observe_latency(arm_id=1, observed_latency_ms=prior_ema + thresh * 0.90)
    assert obs_ok.anomaly_detected is False

    pre_spike_ema = det._arm_latency[1].ema_ms
    assert pre_spike_ema is not None
    pre_spike_count = det._arm_latency[1].count
    thresh_now = max(4.0 * 1.4826 * compute_rolling_median_mad(det._arm_latency[1].history)[1], 0.25 * pre_spike_ema, 0.01)
    obs_spike = det.observe_latency(arm_id=1, observed_latency_ms=pre_spike_ema + thresh_now + 0.02)
    assert obs_spike.anomaly_detected is True
    assert det._arm_latency[1].count == pre_spike_count  # Baseline protected

    # Tier-0 controller still collects latency diagnostics and triggers anomaly probe causally on t+1
    ctrl = HybridStrategyAwareController(
        num_bins=256,
        config=HybridControllerConfig(enable_drift_detector=True, tier0_probe_interval=0),
        seed=5,
    )
    ch = np.arange(256, dtype=np.int32)
    for _ in range(4):
        d = ctrl.select_for_chunk(ch)
        assert d.tier_used == 0 and d.decision_reason == "tier0_bypass"
        ctrl.observe_feedback(d, kernel_ms=0.04)
    assert ctrl.latency_feedback_count == 4

    d_t = ctrl.select_for_chunk(ch)
    assert d_t.latency_anomaly_contributed is False
    ctrl.observe_feedback(d_t, kernel_ms=0.40)
    d_next = ctrl.select_for_chunk(ch)
    assert d_next.tier_used == 0
    assert d_next.decision_reason == "tier0_probe"
    assert d_next.latency_anomaly_contributed is True
    assert d_next.reevaluation_triggered is True
    ctrl.observe_feedback(d_next, kernel_ms=0.20)
