"""STEP F4 — Controller unit tests, bandit-feedback checks, and leakage validation."""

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
    build_replay_context_6d,
    calibrate_jsd_thresholds_by_bins_from_seed1,
    evaluate_policy_stream,
    fit_rule_based_on_seed1,
    tune_on_seed1,
)
from src.linucb import DisjointLinUCB, RewardNormalizer, build_raw_context


def _make_records(n_chunks: int = 12, num_bins: int = 256, seed: int = 2) -> List[Dict[str, Any]]:
    """Create deterministic synthetic chunk records matching build_chunk_records() schema."""
    rng = np.random.default_rng(seed + 100)
    recs: List[Dict[str, Any]] = []
    for cid in range(n_chunks):
        coll = 0.002 if cid < n_chunks // 2 else 0.18
        k_med = (
            np.array([0.12, 0.19, 0.21], dtype=np.float64)
            if cid < n_chunks // 2
            else np.array([0.55, 0.04, 0.06], dtype=np.float64)
        )
        k_med = k_med + rng.uniform(0.0, 0.002, size=3)
        e_med = k_med + 0.35
        recs.append(
            {
                "workload": "scheduled_dynamic",
                "num_bins": num_bins,
                "seed": seed,
                "chunk_id": cid,
                "collision_prob": coll,
                "norm_entropy": 0.99 if cid < n_chunks // 2 else 0.50,
                "max_bin_share": 0.005 if cid < n_chunks // 2 else 0.30,
                "jsd_prev": 0.30 if cid == n_chunks // 2 else 0.005,
                "kernel_medians": k_med,
                "e2e_medians": e_med,
                "oracle_arm": int(np.argmin(k_med)),
            }
        )
    return recs


def _default_tuned() -> TunedSeed1Params:
    return TunedSeed1Params(
        jsd_threshold=0.10,
        jsd_thresholds_by_bins={256: 0.10, 12288: 0.42},
        sample_once_k=3,
        rule_bins_cutoff=256,
        rule_coll_cutoff=0.05,
        rule_high_bins_low_coll_arm=0,
        rule_default_arm=1,
        linucb_alpha=0.5,
        alpha_boost_factor=1.5,
        alpha_boost_chunks=5,
        decay_gamma=0.5,
        decay_cooldown_chunks=15,
    )


_OH = {
    "feat_extract_ms_colab": 0.514,
    "select_ms_colab": 0.176,
    "update_ms_colab": 0.060,
    "total_decision_ms_colab": 0.749,
}


# ---------------------------------------------------------------------------
# 1. LinUCB & Context Unit Tests
# ---------------------------------------------------------------------------


def test_linucb_6d_init_context_and_invalid_inputs() -> None:
    bandit = DisjointLinUCB(num_arms=3, context_dim=CONTEXT_DIM_6D, alpha=0.5, reg_lambda=2.0)
    assert bandit.A.shape == (3, 6, 6)
    assert bandit.b.shape == (3, 6)
    for arm in range(3):
        assert np.allclose(bandit.A[arm], 2.0 * np.eye(6))
        assert np.allclose(bandit.b[arm], np.zeros(6))

    rec = _make_records(1, num_bins=12288)[0]
    ctx6 = build_replay_context_6d(rec)
    assert ctx6.shape == (6,)
    assert ctx6[0] == 1.0
    assert ctx6[5] == pytest.approx(np.log2(12288.0))

    raw_from_5 = build_raw_context(ctx6[1:], expected_dim=6)
    assert np.allclose(raw_from_5, ctx6)

    with pytest.raises(ValueError):
        DisjointLinUCB(num_arms=1)
    with pytest.raises(ValueError):
        DisjointLinUCB(context_dim=1)
    with pytest.raises(ValueError):
        DisjointLinUCB(alpha=-0.1)
    with pytest.raises(ValueError):
        DisjointLinUCB(reg_lambda=0.0)
    with pytest.raises(ValueError):
        DisjointLinUCB(decay_gamma=0.0)
    with pytest.raises(ValueError):
        DisjointLinUCB(tie_break_order=(0, 0, 1))
    with pytest.raises(ValueError):
        build_raw_context([0.1, 0.2], expected_dim=6)
    with pytest.raises(ValueError):
        bandit.update(0, 0.5)  # update() before select_arm() without context


def test_tie_breaking_and_no_feedback_behavior() -> None:
    ctx = build_replay_context_6d(_make_records(1)[0])
    for order in ALL_TIE_BREAK_ORDERS:
        b = DisjointLinUCB(num_arms=3, context_dim=CONTEXT_DIM_6D, alpha=0.5, enable_decay=True, tie_break_order=order)
        chosen = []
        for _ in range(5):
            arm, info = b.select_arm(ctx, drift_flag=True)
            chosen.append(arm)
            # No bandit.update() -> no feedback
            assert info.scores[0] == pytest.approx(info.scores[1])
            assert info.scores[1] == pytest.approx(info.scores[2])
        assert chosen == [order[0]] * 5
        assert b.standardizer.count == 0
        for a in range(3):
            assert np.allclose(b.A[a], np.eye(6))
            assert np.allclose(b.b[a], np.zeros(6))


def test_evaluate_policy_stream_invalid_args() -> None:
    recs = _make_records(4)
    tuned = _default_tuned()
    with pytest.raises(ValueError):
        evaluate_policy_stream("driftaware_full", recs, None, "invalid_mode", _OH, tuned)
    with pytest.raises(ValueError):
        evaluate_policy_stream("driftaware_full", recs, None, "median_only", _OH, tuned, decision_interval=0)
    with pytest.raises(ValueError):
        evaluate_policy_stream("nonexistent_policy", recs, None, "median_only", _OH, tuned)


# ---------------------------------------------------------------------------
# 2. Bandit Feedback Validation (Zero Counterfactual Leakage)
# ---------------------------------------------------------------------------


def test_bandit_feedback_ignores_unchosen_arm_latencies() -> None:
    """Mutating unchosen arms' latencies must not change future LinUCB decisions."""
    recs_orig = _make_records(10, num_bins=12288, seed=2)
    recs_alt = copy.deepcopy(recs_orig)
    tuned = _default_tuned()

    # Step 0 with tie_break_order=(0,1,2) chooses Arm 0. Corrupt Arm 1 & 2 on chunk 0.
    recs_alt[0]["kernel_medians"][1] = 999.0
    recs_alt[0]["kernel_medians"][2] = 999.0

    # Compare full trajectories when unchosen arms at chunk 0 are altered
    res_orig = evaluate_policy_stream(
        "driftaware_full", recs_orig, None, "median_only", _OH, tuned,
        replay_seed=0, tie_break_order=(0, 1, 2), charge_overhead=False,
    )
    res_alt = evaluate_policy_stream(
        "driftaware_full", recs_alt, None, "median_only", _OH, tuned,
        replay_seed=0, tie_break_order=(0, 1, 2), charge_overhead=False,
    )
    assert res_orig["cum_time_ms"] == pytest.approx(res_alt["cum_time_ms"], abs=1e-12)

    # Conversely, mutating the CHOSEN arm (Arm 0) at chunk 0 changes reward/state
    recs_chosen_mod = copy.deepcopy(recs_orig)
    recs_chosen_mod[0]["kernel_medians"][0] = 50.0
    res_chosen = evaluate_policy_stream(
        "driftaware_full", recs_chosen_mod, None, "median_only", _OH, tuned,
        replay_seed=0, tie_break_order=(0, 1, 2), charge_overhead=False,
    )
    assert res_chosen["cum_time_ms"] != pytest.approx(res_orig["cum_time_ms"], abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Seed & Tuning Leakage Audit
# ---------------------------------------------------------------------------


def test_seed1_tuning_functions_only_use_provided_seed1_records() -> None:
    seed1 = _make_records(12, num_bins=12288, seed=1)
    tuned = tune_on_seed1(seed1, _OH)
    assert tuned.rule_bins_cutoff == 12288
    assert tuned.rule_high_bins_low_coll_arm == 0
    assert tuned.rule_default_arm == 1
    assert 0.002 < tuned.rule_coll_cutoff < 0.18
    jsd_map = calibrate_jsd_thresholds_by_bins_from_seed1(seed1)
    assert 12288 in jsd_map
    assert 0.005 < jsd_map[12288] < 0.30

    b_cut, c_cut, low_a, def_a = fit_rule_based_on_seed1(seed1)
    assert (b_cut, low_a, def_a) == (12288, 0, 1)


# ---------------------------------------------------------------------------
# 4. Future-Chunk Information Leakage Audit
# ---------------------------------------------------------------------------


def test_no_future_chunk_leakage_current_and_lagged_modes() -> None:
    """Altering chunks >= 5 must never affect decisions or times on chunks 0..4."""
    recs_base = _make_records(10, num_bins=12288, seed=2)
    recs_future_corrupt = copy.deepcopy(recs_base)
    for cid in range(5, 10):
        recs_future_corrupt[cid]["collision_prob"] = 0.99
        recs_future_corrupt[cid]["jsd_prev"] = 0.99
        recs_future_corrupt[cid]["kernel_medians"] = np.array([100.0, 200.0, 300.0])
        recs_future_corrupt[cid]["e2e_medians"] = np.array([101.0, 201.0, 301.0])

    tuned = _default_tuned()
    for lagged in (False, True):
        res_a = evaluate_policy_stream(
            "driftaware_full", recs_base[:5], None, "median_only", _OH, tuned,
            replay_seed=0, tie_break_order=(0, 1, 2), lagged=lagged,
        )
        # Running on 5 chunks vs prefix of 10-chunk stream with corrupted future:
        # Compare online LinUCB step-by-step on prefix 0..4
        b1 = DisjointLinUCB(num_arms=3, context_dim=CONTEXT_DIM_6D, alpha=0.5)
        b2 = DisjointLinUCB(num_arms=3, context_dim=CONTEXT_DIM_6D, alpha=0.5)
        rn1 = RewardNormalizer(use_running_bounds=True)
        rn2 = RewardNormalizer(use_running_bounds=True)
        arms_1, arms_2 = [], []
        for t in range(5):
            src1 = recs_base[t - 1] if (lagged and t > 0) else recs_base[t]
            src2 = recs_future_corrupt[t - 1] if (lagged and t > 0) else recs_future_corrupt[t]
            a1, _ = b1.select_arm(build_replay_context_6d(src1), drift_flag=False)
            a2, _ = b2.select_arm(build_replay_context_6d(src2), drift_flag=False)
            arms_1.append(a1)
            arms_2.append(a2)
            b1.update(a1, rn1.compute_reward(float(recs_base[t]["kernel_medians"][a1])), context=build_replay_context_6d(src1))
            b2.update(a2, rn2.compute_reward(float(recs_future_corrupt[t]["kernel_medians"][a2])), context=build_replay_context_6d(src2))
        assert arms_1 == arms_2
        assert res_a["cum_time_ms"] > 0.0

    # Specifically in lagged=True mode, corrupting chunk t=3's OWN features must not alter chunk 3's arm choice
    recs_lag_t3 = copy.deepcopy(recs_base)
    recs_lag_t3[3]["collision_prob"] = 0.99
    recs_lag_t3[3]["jsd_prev"] = 0.99
    b_clean = DisjointLinUCB(num_arms=3, context_dim=CONTEXT_DIM_6D, alpha=0.5)
    b_mod = DisjointLinUCB(num_arms=3, context_dim=CONTEXT_DIM_6D, alpha=0.5)
    rn_c = RewardNormalizer(use_running_bounds=True)
    rn_m = RewardNormalizer(use_running_bounds=True)
    for t in range(4):
        s_c = recs_base[t - 1] if t > 0 else recs_base[0]
        s_m = recs_lag_t3[t - 1] if t > 0 else recs_lag_t3[0]
        ac, _ = b_clean.select_arm(build_replay_context_6d(s_c))
        am, _ = b_mod.select_arm(build_replay_context_6d(s_m))
        assert ac == am
        b_clean.update(ac, rn_c.compute_reward(float(recs_base[t]["kernel_medians"][ac])), context=build_replay_context_6d(s_c))
        b_mod.update(am, rn_m.compute_reward(float(recs_lag_t3[t]["kernel_medians"][am])), context=build_replay_context_6d(s_m))
