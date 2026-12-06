"""Phase 8.4 Correctness, Coverage-Gap, and Reproducibility Audit Tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_phase8_4_audit import (
    ALL_WORKLOADS,
    HELD_OUT_SEEDS,
    detect_hardware_and_gpu,
    run_audit_benchmarks,
    seed_clustered_bootstrap_ci,
    summarize_ms,
)
from src.feature_extractor import extract_subsample_features
from src.hybrid_strategy_aware_controller import (
    HybridControllerConfig,
    HybridStrategyAwareController,
    evaluate_hybrid_trace_stream,
)
from src.strategy_relevance_drift_detector import StrategyRelevanceDriftConfig


def _make_chunk_with_hot(num_bins: int, hot_fraction: float, n_elem: int = 2**15, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_hot = int(round(hot_fraction * n_elem))
    n_unif = n_elem - n_hot
    unif = rng.integers(0, num_bins, size=n_unif, dtype=np.int32)
    hot = np.zeros(n_hot, dtype=np.int32)
    arr = np.concatenate([unif, hot])
    rng.shuffle(arr)
    return arr


# ---------------------------------------------------------------------------
# 1. Coverage-matrix gap closures for Phase 8.3 & Section 4 requirements
# ---------------------------------------------------------------------------


def test_reevaluation_does_not_force_arm_switch_when_prior_arm_wins() -> None:
    """Section 4A: strategy_relevant=True reevaluates cleanly without blindly flipping arms."""
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(
            enable_drift_detector=True,
            tie_break_order=(0, 1, 2),
        ),
        seed=3,
    )
    c_low = _make_chunk_with_hot(12288, hot_fraction=0.0, seed=10)
    c_gray = _make_chunk_with_hot(12288, hot_fraction=0.03, seed=11)  # gray zone

    d0 = ctrl.select_for_chunk(c_low)
    assert d0.chosen_arm == 0
    ctrl.observe_feedback(d0, kernel_ms=0.12)

    # Enters gray zone -> strategy_relevant_drift & reevaluation triggered -> cold-start
    # LinUCB with tie_break (0, 1, 2) evaluates context and keeps Arm 0 (no forced flip).
    d1 = ctrl.select_for_chunk(c_gray)
    assert d1.strategy_relevant_drift is True
    assert d1.reevaluation_triggered is True
    assert d1.linucb_invoked_on_reeval is True
    assert d1.chosen_arm == 0
    ctrl.observe_feedback(d1, kernel_ms=0.12)

    # Exiting gray zone back to confident_low reevaluates cleanly back to Tier 2 Arm 0
    d2 = ctrl.select_for_chunk(c_low)
    assert d2.strategy_relevant_drift is True
    assert d2.drift_reason == "strategy_relevant_gray_zone_exited"
    assert d2.reevaluation_triggered is True
    assert d2.tier_used == 2
    assert d2.used_bandit is False
    assert d2.chosen_arm == 0
    ctrl.observe_feedback(d2, kernel_ms=0.12)


def test_deterministic_subsampling_parity_when_detector_enabled() -> None:
    """Section 4C: integrated single-pass subsampling matches baseline extract_subsample_features."""
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(enable_drift_detector=True),
        seed=23,
    )
    rng = np.random.default_rng(7)
    chunks = [
        rng.integers(0, 12288, size=2**15, dtype=np.int32),
        _make_chunk_with_hot(12288, hot_fraction=0.03, seed=9),
        _make_chunk_with_hot(12288, hot_fraction=0.10, seed=12),
    ]
    for step_idx, ch in enumerate(chunks):
        dec = ctrl.select_for_chunk(ch)
        feats_base, _ = extract_subsample_features(
            ch,
            num_bins=12288,
            sample_size=ctrl.config.sample_size,
            rng_or_seed=np.random.SeedSequence([23, step_idx]),
        )
        assert dec.collision_prob == pytest.approx(
            feats_base["collision_prob"], abs=1e-12, rel=1e-12
        )
        ctrl.observe_feedback(dec, kernel_ms=0.15)


def test_tier0_probe_reversal_with_drift_detector_enabled() -> None:
    """Section 4A: Tier 0 periodic probe reversal continues functioning with detector enabled."""
    ctrl = HybridStrategyAwareController(
        num_bins=256,
        config=HybridControllerConfig(
            enable_drift_detector=True,
            tier0_probe_interval=3,
            tier0_probe_arms=(0, 2),
            tier0_probe_revert_margin_ms=0.01,
            tier0_probe_confirmations=1,
        ),
        seed=4,
    )
    rng = np.random.default_rng(4)
    chunks = [rng.integers(0, 256, size=2**14, dtype=np.int32) for _ in range(6)]
    decs = []
    for ch in chunks:
        d = ctrl.select_for_chunk(ch)
        decs.append(d)
        ctrl.observe_feedback(d, kernel_ms=0.05 if d.chosen_arm == 0 else 0.40)

    assert decs[2].decision_reason == "tier0_probe"
    assert ctrl.tier0_bypass_reversed is True
    assert ctrl.tier0_bypass_active is False
    for d in decs[3:]:
        assert d.tier_used == 3
        assert d.used_bandit is True
        assert d.drift_detector_ran is True


def test_arm2_periodic_probe_unmask_with_drift_detector_enabled() -> None:
    """Section 4A: Arm 2 periodic recovery probe works with detector enabled."""
    gray = _make_chunk_with_hot(12288, hot_fraction=0.03, seed=41)
    ctrl = HybridStrategyAwareController(
        num_bins=12288,
        config=HybridControllerConfig(
            enable_drift_detector=True,
            enable_arm2_masking=True,
            arm2_probe_interval=3,
            arm2_unmask_margin_ms=0.01,
            tie_break_order=(2, 0, 1),
        ),
        seed=41,
    )
    for _ in range(2):
        d = ctrl.select_for_chunk(gray)
        assert d.arm2_masked is True
        ctrl.observe_feedback(d, kernel_ms=0.25)

    d_probe = ctrl.select_for_chunk(gray)
    assert d_probe.decision_reason == "tier3_arm2_probe"
    assert d_probe.chosen_arm == 2
    ctrl.observe_feedback(d_probe, kernel_ms=0.05)
    assert ctrl.arm2_masked is False
    assert ctrl.arm2_mask_reversed is True


def test_trace_compatibility_phase81_and_phase83_fields() -> None:
    """Section 4D: evaluate_hybrid_trace_stream preserves Phase 8.1 keys and adds Phase 8.3 trace fields."""
    ch_low = _make_chunk_with_hot(12288, hot_fraction=0.0, seed=1)
    ch_high = _make_chunk_with_hot(12288, hot_fraction=0.10, seed=2)
    records = [
        {"workload": "uniform", "num_bins": 12288, "seed": 2, "chunk_id": 0, "chunk": ch_low, "kernel_medians": [0.12, 0.19, 0.22]},
        {"workload": "extreme_skew", "num_bins": 12288, "seed": 2, "chunk_id": 1, "chunk": ch_high, "kernel_medians": [0.85, 0.18, 0.22]},
    ]
    tr_off = evaluate_hybrid_trace_stream(
        records, num_bins=12288, config=HybridControllerConfig(enable_drift_detector=False), seed=2
    )
    tr_on = evaluate_hybrid_trace_stream(
        records, num_bins=12288, config=HybridControllerConfig(enable_drift_detector=True), seed=2
    )
    for key in (
        "chosen_arms",
        "executed_arms",
        "oracle_arms",
        "decision_reasons",
        "used_bandits",
        "drift_detector_ran",
        "drift_detected",
        "strategy_relevant_drift",
        "drift_reasons",
        "reevaluation_triggered",
        "linucb_invoked_on_reeval",
        "latency_anomaly_contributed",
        "drift_count",
        "strategy_relevant_drift_count",
        "cum_time_ms",
        "oracle_total_ms",
        "selection_accuracy_pct",
    ):
        assert key in tr_off
        assert key in tr_on

    assert tr_off["chosen_arms"] == [0, 1]
    assert tr_on["chosen_arms"] == [0, 1]
    assert tr_off["drift_detector_ran"] == [False, False]
    assert tr_on["drift_detector_ran"] == [True, True]
    assert tr_on["strategy_relevant_drift"] == [False, True]
    assert tr_on["reevaluation_triggered"] == [False, True]


# ---------------------------------------------------------------------------
# 2. Audit statistical helpers & smoke benchmark reproducibility in tmp_path
# ---------------------------------------------------------------------------


def test_audit_statistical_helpers_and_smoke_benchmark(tmp_path: Path) -> None:
    assert 1 not in HELD_OUT_SEEDS
    assert set(ALL_WORKLOADS) == {
        "uniform",
        "moderate_skew",
        "extreme_skew",
        "scheduled_dynamic",
        "rotating_dynamic",
    }
    stats = summarize_ms([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["median_ms"] == pytest.approx(3.0)
    assert stats["mean_ms"] == pytest.approx(3.0)
    assert stats["min_ms"] == pytest.approx(1.0)
    assert stats["max_ms"] == pytest.approx(5.0)

    ci = seed_clustered_bootstrap_ci([0.1, 0.2, 0.3], n_boot=500, seed=7)
    assert 0.1 <= ci["ci95_low_ms"] <= ci["mean_diff_ms"] <= ci["ci95_high_ms"] <= 0.3

    hw = detect_hardware_and_gpu()
    assert "python_version" in hw
    assert "nvidia_gpu_available" in hw

    out_dir = tmp_path / "phase8_4_smoke"
    meta = run_audit_benchmarks(
        out_dir=out_dir,
        seeds=(2, 3),
        workloads=("uniform", "rotating_dynamic"),
        num_bins_list=(256, 12288),
        chunk_elements=2**15,
        chunks_per_stream=6,
        gray_chunks_per_seed=4,
        sample_size=2**12,
        warmup_reps=1,
        measured_reps=2,
    )
    for fname in meta["output_files"]:
        assert (out_dir / fname).exists()

    summary_df = pd.read_csv(out_dir / "phase8_4_controller_summary.csv")
    paired_df = pd.read_csv(out_dir / "phase8_4_paired_seed_comparison.csv")
    iso_df = pd.read_csv(out_dir / "phase8_4_isolated_components.csv")
    assert set(summary_df["tier_bucket"].unique()) == {
        "tier0_low_bins",
        "tier2_confident_high_bins",
        "tier3_gray_zone",
    }
    assert set(paired_df["n_independent_seeds"].unique()) == {2}
    assert len(iso_df) > 0
    with open(out_dir / "phase8_4_metadata.json", "r", encoding="utf-8") as fh:
        loaded = json.load(fh)
    assert loaded["configuration"]["calibration_seed_excluded"] == 1
