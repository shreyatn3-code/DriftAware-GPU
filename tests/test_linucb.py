"""Tests for Stage D DisjointLinUCB, RewardNormalizer, and SYNTHETIC bandit verification."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.linucb import CONTEXT_DIM, DisjointLinUCB, RewardNormalizer, RunningStandardizer
from src.synthetic_bandit import _run_controller_on_stream, _generate_synthetic_stream


def _make_context(coll: float, ent: float = 0.8, max_b: float = 0.1, jsd: float = 0.01) -> dict:
    return {
        "collision_prob": coll,
        "normalized_entropy": ent,
        "max_bin_share": max_b,
        "jsd_prev": jsd,
    }


def test_shapes_solve_vs_inv_and_chosen_arm_only_update() -> None:
    """Verify matrix shapes, np.linalg.solve accuracy vs inv, and single-arm updates."""
    bandit = DisjointLinUCB(num_arms=3, context_dim=CONTEXT_DIM, alpha=1.0, reg_lambda=1.5, standardize=False)
    assert bandit.A.shape == (3, CONTEXT_DIM, CONTEXT_DIM)
    assert bandit.b.shape == (3, CONTEXT_DIM)

    ctx = _make_context(0.12, 0.72, 0.18, 0.02)
    arm, info = bandit.select_arm(ctx)
    assert arm == 0  # deterministic lowest-index tie break when all arms equal
    assert info.standardized_x.shape == (CONTEXT_DIM,)
    assert info.standardized_x[0] == 1.0

    A_before = bandit.A.copy()
    b_before = bandit.b.copy()
    bandit.update(arm, reward=0.75)

    # Chosen arm updated, unchosen arms untouched
    assert not np.allclose(bandit.A[arm], A_before[arm])
    assert not np.allclose(bandit.b[arm], b_before[arm])
    for other in (1, 2):
        assert np.array_equal(bandit.A[other], A_before[other])
        assert np.array_equal(bandit.b[other], b_before[other])

    # Cross-check np.linalg.solve UCB score against explicit np.linalg.inv
    ctx2 = _make_context(0.25, 0.55, 0.35, 0.04)
    _, info2 = bandit.select_arm(ctx2)
    x2 = info2.standardized_x
    A_inv_direct = np.linalg.inv(bandit.A[0])
    theta_direct = A_inv_direct @ bandit.b[0]
    expected_score = float(theta_direct @ x2 + bandit.alpha * np.sqrt(x2 @ A_inv_direct @ x2))
    assert info2.scores[0] == pytest.approx(expected_score, abs=1e-10)


def test_spd_preserved_across_updates_and_many_decays() -> None:
    """A_a must stay symmetric positive definite with min eigenvalue >= reg_lambda."""
    reg_lambda = 1.25
    bandit = DisjointLinUCB(
        num_arms=3,
        reg_lambda=reg_lambda,
        enable_decay=True,
        decay_gamma=0.5,
        decay_cooldown_chunks=0,
    )
    rng = np.random.default_rng(7)
    for t in range(150):
        ctx = _make_context(
            float(rng.uniform(0.0, 0.4)),
            float(rng.uniform(0.3, 1.0)),
            float(rng.uniform(0.01, 0.5)),
            float(rng.uniform(0.0, 0.3)),
        )
        arm, _ = bandit.select_arm(ctx, drift_flag=True)
        bandit.update(arm, float(rng.uniform(0.0, 1.0)))

    for arm in range(3):
        A_a = bandit.A[arm]
        assert np.allclose(A_a, A_a.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(A_a)
        assert float(eigvals.min()) >= reg_lambda - 1e-10


def test_determinism_and_greedy_alpha_zero() -> None:
    """Same inputs produce identical choices; alpha=0 picks greedy argmax theta^T x."""
    b1 = DisjointLinUCB(alpha=0.5, reg_lambda=1.0)
    b2 = DisjointLinUCB(alpha=0.5, reg_lambda=1.0)
    stream = [_make_context(0.01 * i, 0.9 - 0.02 * i, 0.02 * i, 0.01) for i in range(15)]

    choices_1, choices_2 = [], []
    for i, ctx in enumerate(stream):
        a1, _ = b1.select_arm(ctx)
        a2, _ = b2.select_arm(ctx)
        choices_1.append(a1)
        choices_2.append(a2)
        r = 0.2 if (i % 2 == 0) else 0.9
        b1.update(a1, r)
        b2.update(a2, r)
    assert choices_1 == choices_2

    # Greedy alpha=0 test: arm 2 has highest reward on identical feature direction,
    # even though arm 1 was pulled fewer times (so UCB bonus would differ if alpha > 0).
    greedy = DisjointLinUCB(alpha=0.0, reg_lambda=1.0, standardize=False)
    c_same = _make_context(0.1, 0.8, 0.1, 0.0)
    greedy.update(0, 0.2, context=c_same)
    greedy.update(1, 0.5, context=c_same)
    greedy.update(2, 0.9, context=c_same)
    greedy.update(2, 0.9, context=c_same)
    arm_g, info_g = greedy.select_arm(c_same)
    assert arm_g == 2
    assert info_g.effective_alpha == 0.0


def test_running_standardizer_zero_leakage() -> None:
    """Standardizing x_t must use strictly stats from 0..t-1; bias term untouched."""
    std = RunningStandardizer(dim=CONTEXT_DIM)
    x0 = np.array([1.0, 0.1, 0.9, 0.05, 0.01])
    t0 = std.transform(x0)
    assert np.array_equal(t0, x0)  # count==0 -> untouched
    std.update(x0)

    # Two trajectories at step 1 with different raw x1 must not affect x1's own mean/std before update
    bandit_a = DisjointLinUCB(standardize=True)
    bandit_b = DisjointLinUCB(standardize=True)
    c0 = _make_context(0.01, 0.95, 0.01, 0.0)
    a_a, _ = bandit_a.select_arm(c0)
    bandit_a.update(a_a, 0.5)
    a_b, _ = bandit_b.select_arm(c0)
    bandit_b.update(a_b, 0.5)

    # Before selecting on chunk 1, both standardizers have count == 1 (only chunk 0)
    assert bandit_a.standardizer.count == 1
    c1 = _make_context(0.30, 0.40, 0.40, 0.20)
    _, info1 = bandit_a.select_arm(c1)
    assert bandit_a.standardizer.count == 1  # select_arm did NOT leak c1 into standardizer
    assert info1.standardized_x[0] == 1.0


def test_drift_hook_switches_and_cooldown() -> None:
    """Verify hook options can be switched off and decay cooldown limits frequency."""
    off = DisjointLinUCB(enable_alpha_boost=False, enable_decay=False)
    c = _make_context(0.1, 0.8, 0.1, 0.2)
    off.update(0, 0.8, context=c)
    A_before = off.A.copy()
    _, info_off = off.select_arm(c, drift_flag=True)
    assert info_off.decay_applied is False
    assert info_off.effective_alpha == off.alpha
    assert np.allclose(off.A, A_before)

    cd = DisjointLinUCB(
        enable_alpha_boost=True,
        alpha_boost_factor=2.0,
        alpha_boost_chunks=2,
        enable_decay=True,
        decay_gamma=0.5,
        decay_cooldown_chunks=4,
    )
    decay_steps = []
    for step in range(9):
        arm, info = cd.select_arm(c, drift_flag=True)
        if info.decay_applied:
            decay_steps.append(step)
        cd.update(arm, 0.7)
    assert decay_steps == [0, 4, 8]


def test_drift_hooks_independent_toggle() -> None:
    """Mechanism A (alpha boost) and Mechanism B (decay) are independently togglable.

    Four variants:
      (A_off, B_off) — no drift response (default)
      (A_on,  B_off) — alpha boost only; posterior unchanged on drift
      (A_off, B_on)  — decay only; alpha not boosted on drift
      (A_on,  B_on)  — both active
    """
    c = _make_context(0.2, 0.7, 0.15, 0.25)
    rng = np.random.default_rng(42)

    def _feed(bandit: DisjointLinUCB, n: int = 10) -> None:
        for _ in range(n):
            ctx = _make_context(
                float(rng.uniform(0.0, 0.3)),
                float(rng.uniform(0.4, 1.0)),
                float(rng.uniform(0.01, 0.4)),
                float(rng.uniform(0.0, 0.3)),
            )
            arm, _ = bandit.select_arm(ctx)
            bandit.update(arm, float(rng.uniform(0.1, 0.9)))

    # (A_off, B_off): drift_flag=True → no decay, no boost
    b_none = DisjointLinUCB(enable_alpha_boost=False, enable_decay=False, alpha=0.8)
    _feed(b_none)
    A_snap = b_none.A.copy()
    _, info = b_none.select_arm(c, drift_flag=True)
    assert info.decay_applied is False
    assert info.effective_alpha == pytest.approx(0.8)
    # A_a not changed by select_arm (no decay)
    assert np.allclose(b_none.A, A_snap)

    # (A_on, B_off): drift_flag=True → boost fires, posterior unchanged
    b_boost = DisjointLinUCB(
        enable_alpha_boost=True, enable_decay=False,
        alpha=0.8, alpha_boost_factor=3.0, alpha_boost_chunks=2,
    )
    _feed(b_boost)
    A_snap2 = b_boost.A.copy()
    _, info2 = b_boost.select_arm(c, drift_flag=True)
    assert info2.decay_applied is False
    assert info2.effective_alpha == pytest.approx(0.8 * 3.0)
    assert np.allclose(b_boost.A, A_snap2)  # posterior not touched by boost alone

    # (A_off, B_on): drift_flag=True → decay fires, alpha not boosted
    b_decay = DisjointLinUCB(
        enable_alpha_boost=False, enable_decay=True,
        alpha=0.8, decay_gamma=0.6, decay_cooldown_chunks=0,
    )
    _feed(b_decay)
    A_before_decay = b_decay.A.copy()
    _, info3 = b_decay.select_arm(c, drift_flag=True)
    assert info3.decay_applied is True
    assert info3.effective_alpha == pytest.approx(0.8)   # no boost
    # Posterior WAS changed by decay
    assert not np.allclose(b_decay.A, A_before_decay)

    # (A_on, B_on): both active
    b_both = DisjointLinUCB(
        enable_alpha_boost=True, enable_decay=True,
        alpha=0.8, alpha_boost_factor=2.0, alpha_boost_chunks=3,
        decay_gamma=0.6, decay_cooldown_chunks=0,
    )
    _feed(b_both)
    A_before_both = b_both.A.copy()
    _, info4 = b_both.select_arm(c, drift_flag=True)
    assert info4.decay_applied is True
    assert info4.effective_alpha == pytest.approx(0.8 * 2.0)
    assert not np.allclose(b_both.A, A_before_both)


def test_cost_aware_reward_and_high_overhead_regime() -> None:
    """Verify bandit-only reward normalization and overhead > kernel static dominance."""
    rn = RewardNormalizer(use_running_bounds=True)
    r0 = rn.compute_reward(kernel_ms=1.0, decision_overhead_ms=0.0)
    assert r0 == 0.5  # first observed sample
    r_slower = rn.compute_reward(kernel_ms=2.0, decision_overhead_ms=0.0)
    r_faster = rn.compute_reward(kernel_ms=0.5, decision_overhead_ms=0.0)
    assert r_faster > r_slower
    assert 0.0 <= r_slower <= 1.0 and 0.0 <= r_faster <= 1.0

    # When decision_overhead_ms > kernel time, zero-overhead best static beats adaptive by construction
    contexts, timings, dflags = _generate_synthetic_stream(num_chunks=120, seed=7)
    res_zero = _run_controller_on_stream(
        "linucb_drift", contexts, timings, dflags, seed=7, decision_overhead_ms=0.0
    )
    res_high = _run_controller_on_stream(
        "linucb_drift", contexts, timings, dflags, seed=7, decision_overhead_ms=3.0
    )
    static_best = min(
        _run_controller_on_stream(f"static_{arm}", contexts, timings, dflags, seed=7)[
            "total_latency_ms"
        ]
        for arm in range(3)
    )
    assert res_zero["total_latency_ms"] < static_best
    assert static_best < res_high["total_latency_ms"]


def test_synthetic_bandit_learns_switch_and_lagged_cost() -> None:
    """SYNTHETIC: verify regret sublinearity and lagged vs current regret."""
    contexts, timings, dflags = _generate_synthetic_stream(num_chunks=240, seed=11)
    res_curr = _run_controller_on_stream("linucb_drift", contexts, timings, dflags, seed=11, lagged=False)
    res_rand = _run_controller_on_stream("random", contexts, timings, dflags, seed=11, lagged=False)
    res_lag = _run_controller_on_stream("linucb_drift", contexts, timings, dflags, seed=11, lagged=True)

    assert res_curr["final_regret"] < res_rand["final_regret"] * 0.4
    assert res_lag["final_regret"] >= res_curr["final_regret"]
    # Regret rate in second half of phase 0 (chunks 40..79) should be much smaller than initial exploration (0..19)
    early_rate = res_curr["cum_regret"][19] / 20.0
    settled_rate = (res_curr["cum_regret"][79] - res_curr["cum_regret"][39]) / 40.0
    assert settled_rate < early_rate
