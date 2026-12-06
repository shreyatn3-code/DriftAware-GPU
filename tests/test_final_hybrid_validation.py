"""Tests for Final Hybrid Controller Trace-Replay Validation harness (held-out seed 2)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_f3_ablation import load_frozen_seed1_params
from experiments.run_final_hybrid_validation import (
    _baseline_run_from_k_mat,
    _hybrid_run_from_k_mat,
    count_switches,
    run_final_hybrid_validation,
    sample_stream_latencies,
)
from src.adaptive_controller import build_chunk_records, load_validated_setting_data
from src.config import EXPERIMENT_CHUNK_ELEMENTS, EXPERIMENT_WORKLOADS, PROCESSED_RESULTS_DIR, RAW_RESULTS_DIR
from src.data_generator import generate_chunks
from src.hybrid_strategy_aware_controller import Seed1HybridCalibration


def test_count_switches_and_sampling_validation() -> None:
    assert count_switches([]) == 0
    assert count_switches([1]) == 0
    assert count_switches([1, 1, 1]) == 0
    assert count_switches([1, 1, 0, 0, 2, 2, 1]) == 3

    with pytest.raises(ValueError, match="Unsupported timing_mode"):
        sample_stream_latencies([], None, "invalid_mode", 0)

    with pytest.raises(ValueError, match="Unsupported input_mode"):
        _hybrid_run_from_k_mat([], np.zeros((0, 3)), False, (0, 1, 2), input_mode="bad")

    with pytest.raises(ValueError, match="raw_chunks required"):
        _hybrid_run_from_k_mat([], np.zeros((0, 3)), False, (0, 1, 2), input_mode="raw_chunk")


def test_baseline_parity_with_historical_f2_replay() -> None:
    frozen = load_frozen_seed1_params(PROCESSED_RESULTS_DIR / "replay_seed1_tuning_params.csv")
    df_s2, rep_s2 = load_validated_setting_data(
        (12288,),
        chunk_size=EXPERIMENT_CHUNK_ELEMENTS,
        workloads=EXPERIMENT_WORKLOADS,
        seed=2,
        raw_dir=RAW_RESULTS_DIR,
    )
    rec_s2 = build_chunk_records(df_s2, EXPERIMENT_WORKLOADS, (12288,), seed=2)
    tuned = frozen["bins_12288_at_2p20"]

    k_med = sample_stream_latencies(rec_s2, None, "median_only", 0)
    res_s1 = _baseline_run_from_k_mat("static_1", rec_s2, k_med, tuned, (0, 1, 2))
    res_rb = _baseline_run_from_k_mat("rule_based", rec_s2, k_med, tuned, (0, 1, 2))
    assert np.isclose(res_s1["cum_time_ms"], 37.549696043133736, atol=1e-9)
    assert np.isclose(res_rb["cum_time_ms"], 33.91502404212952, atol=1e-9)
    assert np.isclose(res_rb["accuracy_pct"], 100.0, atol=1e-9)

    k_rep0 = sample_stream_latencies(rec_s2, rep_s2, "repeat_sampled", 0)
    k_rep0_again = sample_stream_latencies(rec_s2, rep_s2, "repeat_sampled", 0)
    assert np.array_equal(k_rep0, k_rep0_again)


def test_hybrid_replay_zero_future_chunk_leakage() -> None:
    rng = np.random.default_rng(123)
    raw_chunks = []
    recs_orig = []
    for cid, arr in generate_chunks("scheduled_dynamic", chunk_elements=20_000, num_chunks=16, num_bins=12288, seed=2):
        raw_chunks.append(arr)
        is_uniform = cid < 4
        k_med = np.array([0.12, 0.19, 0.21] if is_uniform else [0.55, 0.18, 0.22], dtype=np.float64)
        recs_orig.append(
            {
                "workload": "scheduled_dynamic",
                "num_bins": 12288,
                "seed": 2,
                "chunk_id": cid,
                "collision_prob": 0.00014 if is_uniform else 0.012,
                "norm_entropy": 0.95 if is_uniform else 0.52,
                "max_bin_share": 0.0005 if is_uniform else 0.08,
                "jsd_prev": 0.0 if cid == 0 else (0.50 if cid in (4, 8, 12) else 0.05),
                "kernel_medians": k_med,
            }
        )

    k_mat_orig = np.vstack([r["kernel_medians"] for r in recs_orig])
    recs_corrupt = [dict(r) for r in recs_orig]
    k_mat_corrupt = k_mat_orig.copy()
    raw_corrupt = list(raw_chunks)
    for cid in range(8, 16):
        k_mat_corrupt[cid] = np.array([9.9, 9.8, 0.1], dtype=np.float64)
        recs_corrupt[cid]["collision_prob"] = 0.009
        recs_corrupt[cid]["max_bin_share"] = 0.08
        recs_corrupt[cid]["jsd_prev"] = 0.99
        raw_corrupt[cid] = rng.integers(0, 12288, size=20_000, dtype=np.int32)

    for det_on in (False, True):
        for mode, rc_o, rc_c in (
            ("precomputed_features", None, None),
            ("raw_chunk", raw_chunks, raw_corrupt),
        ):
            r_o = _hybrid_run_from_k_mat(
                recs_orig, k_mat_orig, det_on, (0, 1, 2), input_mode=mode, raw_chunks=rc_o, controller_seed=7
            )
            r_c = _hybrid_run_from_k_mat(
                recs_corrupt, k_mat_corrupt, det_on, (0, 1, 2), input_mode=mode, raw_chunks=rc_c, controller_seed=7
            )
            assert r_o["chosen_arms"][:8] == r_c["chosen_arms"][:8]
            assert r_o["tier_used"][:8] == r_c["tier_used"][:8]
            assert r_o["step_times_ms"][:8] == r_c["step_times_ms"][:8]


def test_hybrid_pooled_determinism_and_bin_isolation() -> None:
    df_s2, _ = load_validated_setting_data(
        (256, 12288),
        chunk_size=EXPERIMENT_CHUNK_ELEMENTS,
        workloads=("uniform", "scheduled_dynamic"),
        seed=2,
        raw_dir=RAW_RESULTS_DIR,
    )
    recs = build_chunk_records(df_s2, ("uniform", "scheduled_dynamic"), (256, 12288), seed=2)
    k_mat = sample_stream_latencies(recs, None, "median_only", 0)

    r1 = _hybrid_run_from_k_mat(recs, k_mat, True, (0, 1, 2), input_mode="precomputed_features", controller_seed=4)
    r2 = _hybrid_run_from_k_mat(recs, k_mat, True, (0, 1, 2), input_mode="precomputed_features", controller_seed=4)
    assert r1["chosen_arms"] == r2["chosen_arms"]
    assert r1["tier_used"] == r2["tier_used"]
    assert r1["switches"] == r2["switches"]
    assert np.isclose(r1["cum_time_ms"], r2["cum_time_ms"], atol=1e-12)
    # Verify 256-bin slice ran in Tier 0 and 12288-bin slice ran in Tier 2/3
    n_256 = sum(1 for r in recs if r["num_bins"] == 256)
    assert all(t == 0 for t in r1["tier_used"][:n_256])
    assert all(t in (2, 3) for t in r1["tier_used"][n_256:])


def test_run_final_hybrid_validation_smoke_precomputed_in_tmp(tmp_path: Path) -> None:
    cal = Seed1HybridCalibration()
    assert cal.bypass_bins_cutoff == 12288
    assert cal.rule_bins_cutoff == 12288

    out = run_final_hybrid_validation(
        raw_dir=RAW_RESULTS_DIR,
        processed_dir=PROCESSED_RESULTS_DIR,
        out_dir=tmp_path,
        include_raw_chunks=False,
        settings_filter=("bins_12288_at_2p20",),
    )
    assert not out["summary"].empty
    assert not out["paired"].empty
    assert not out["per_workload"].empty
    for fname in out["metadata"]["output_files"]:
        assert (tmp_path / fname).exists()
    assert out["metadata"]["live_gpu_executed"] is False
    assert out["metadata"]["seed_calibration_provenance"]["tuned_on_seed"] == 1
    assert out["metadata"]["seed_calibration_provenance"]["evaluated_on_seed"] == 2
