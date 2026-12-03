"""Optimized DisjointLinUCB and RunningStandardizer preserving exact baseline math.

Eliminates the bottlenecks identified in the Phase 5 audit without altering the
decision equation, tie-breaking rule, reward normalization, or update order:
  1. Caches ``std()`` inside ``OptimizedRunningStandardizer`` so ``transform()``
     does not recompute ``m2 / (count - 1)``, ``sqrt``, and ``np.where`` every chunk.
  2. Replaces 6x ``np.linalg.solve`` per step with incremental rank-1
     Sherman-Morrison updates of ``A_inv[chosen_arm]`` and cached ``theta[arm]``,
     performing exact ``np.linalg.inv`` refreshes on ``apply_decay()`` and every
     ``refresh_interval`` updates to prevent floating-point drift.
  3. Reuses ``_pending_x`` and precomputed ``A_inv @ x`` between ``select_arm``
     and ``update``, avoiding redundant context reconstruction and outer/transpose copies.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple, Union

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.linucb import CONTEXT_DIM, RewardNormalizer, SelectionInfo, build_raw_context

__all__ = [
    "CONTEXT_DIM",
    "OptimizedDisjointLinUCB",
    "OptimizedRunningStandardizer",
    "RewardNormalizer",
    "SelectionInfo",
    "build_raw_context",
]


class OptimizedRunningStandardizer:
    """Welford online z-score standardizer caching per-feature std until ``update()``."""

    def __init__(self, dim: int = CONTEXT_DIM, eps: float = 1e-8) -> None:
        if dim < 2:
            raise ValueError(f"dim must be >= 2 (bias + >=1 feature), got {dim}.")
        self.dim = int(dim)
        self.eps = float(eps)
        self.count: int = 0
        self.mean: np.ndarray = np.zeros(self.dim - 1, dtype=np.float64)
        self.m2: np.ndarray = np.zeros(self.dim - 1, dtype=np.float64)
        self._cached_std: np.ndarray = np.ones(self.dim - 1, dtype=np.float64)
        self._out_buf: np.ndarray = np.empty(self.dim, dtype=np.float64)

    def reset(self) -> None:
        self.count = 0
        self.mean.fill(0.0)
        self.m2.fill(0.0)
        self._cached_std.fill(1.0)

    def std(self) -> np.ndarray:
        """Return cached per-feature standard deviation matching baseline ``RunningStandardizer``."""
        return self._cached_std.copy()

    def _recompute_std(self) -> None:
        if self.count < 2:
            self._cached_std.fill(1.0)
            return
        var = self.m2 / float(self.count - 1)
        np.maximum(var, 0.0, out=var)
        np.sqrt(var, out=var)
        np.copyto(self._cached_std, var, where=(var > self.eps))
        self._cached_std[var <= self.eps] = 1.0

    def transform(self, raw_x: np.ndarray, copy_out: bool = True) -> np.ndarray:
        """Standardize non-bias indices ``1..dim-1`` using strictly past statistics."""
        x = np.asarray(raw_x, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"Expected vector of shape ({self.dim},), got {x.shape}.")
        out = np.empty(self.dim, dtype=np.float64) if copy_out else self._out_buf
        out[0] = 1.0
        if self.count >= 1:
            out[1:] = (x[1:] - self.mean) / self._cached_std
        else:
            out[1:] = x[1:]
        return out

    def update(self, raw_x: np.ndarray) -> None:
        """Update Welford statistics after step decision and refresh cached std."""
        x = np.asarray(raw_x, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"Expected vector of shape ({self.dim},), got {x.shape}.")
        vals = x[1:]
        self.count += 1
        delta = vals - self.mean
        self.mean += delta / float(self.count)
        delta2 = vals - self.mean
        self.m2 += delta * delta2
        self._recompute_std()


class OptimizedDisjointLinUCB:
    """Sherman-Morrison accelerated DisjointLinUCB with exact baseline decision parity."""

    def __init__(
        self,
        num_arms: int = 3,
        context_dim: int = CONTEXT_DIM,
        alpha: float = 1.0,
        reg_lambda: float = 1.0,
        standardize: bool = True,
        enable_alpha_boost: bool = False,
        alpha_boost_factor: float = 2.5,
        alpha_boost_chunks: int = 5,
        enable_decay: bool = False,
        decay_gamma: float = 0.5,
        decay_cooldown_chunks: int = 15,
        tie_break_order: Optional[Sequence[int]] = None,
        refresh_interval: int = 100,
    ) -> None:
        if num_arms < 2:
            raise ValueError(f"num_arms must be >= 2, got {num_arms}.")
        if context_dim < 2:
            raise ValueError(f"context_dim must be >= 2, got {context_dim}.")
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}.")
        if reg_lambda <= 0.0:
            raise ValueError(f"reg_lambda must be > 0, got {reg_lambda}.")
        if not (0.0 < decay_gamma <= 1.0):
            raise ValueError(f"decay_gamma must lie in (0, 1], got {decay_gamma}.")
        if alpha_boost_chunks < 0 or decay_cooldown_chunks < 0:
            raise ValueError("alpha_boost_chunks and decay_cooldown_chunks must be >= 0.")

        if tie_break_order is None:
            order = tuple(range(num_arms))
        else:
            order = tuple(int(a) for a in tie_break_order)
            if sorted(order) != list(range(num_arms)):
                raise ValueError(
                    f"tie_break_order must be a permutation of 0..{num_arms - 1}, got {order}."
                )

        self.num_arms = int(num_arms)
        self.context_dim = int(context_dim)
        self.alpha = float(alpha)
        self.reg_lambda = float(reg_lambda)
        self.standardize = bool(standardize)
        self.enable_alpha_boost = bool(enable_alpha_boost)
        self.alpha_boost_factor = float(alpha_boost_factor)
        self.alpha_boost_chunks = int(alpha_boost_chunks)
        self.enable_decay = bool(enable_decay)
        self.decay_gamma = float(decay_gamma)
        self.decay_cooldown_chunks = int(decay_cooldown_chunks)
        self.tie_break_order = order
        self.refresh_interval = max(1, int(refresh_interval))

        self._identity = np.eye(self.context_dim, dtype=np.float64)
        self._prior = self.reg_lambda * self._identity
        self._inv_prior = (1.0 / self.reg_lambda) * self._identity

        self.A: np.ndarray = np.zeros(
            (self.num_arms, self.context_dim, self.context_dim), dtype=np.float64
        )
        self.A_inv: np.ndarray = np.zeros_like(self.A)
        self.b: np.ndarray = np.zeros((self.num_arms, self.context_dim), dtype=np.float64)
        self.theta: np.ndarray = np.zeros_like(self.b)
        self.standardizer = OptimizedRunningStandardizer(dim=self.context_dim)

        self._arm_updates: list[int] = [0] * self.num_arms
        self._step_idx: int = 0
        self._boost_remaining: int = 0
        self._last_effective_alpha: float = float(alpha)
        self._last_decay_step: Optional[int] = None
        self._pending_raw_x: Optional[np.ndarray] = None
        self._pending_x: Optional[np.ndarray] = None
        self._pending_arm: Optional[int] = None
        self._pending_A_inv_x: np.ndarray = np.zeros(
            (self.num_arms, self.context_dim), dtype=np.float64
        )
        self._pending_quads: np.ndarray = np.zeros(self.num_arms, dtype=np.float64)
        self._scores_buf: list[float] = [0.0] * self.num_arms
        self.reset()

    def reset(self) -> None:
        for arm in range(self.num_arms):
            self.A[arm] = self._prior
            self.A_inv[arm] = self._inv_prior
            self._arm_updates[arm] = 0
        self.b.fill(0.0)
        self.theta.fill(0.0)
        self.standardizer.reset()
        self._step_idx = 0
        self._boost_remaining = 0
        self._last_effective_alpha = self.alpha
        self._last_decay_step = None
        self._pending_raw_x = None
        self._pending_x = None
        self._pending_arm = None

    def apply_decay(self) -> None:
        """Shrink parameters toward ``lambda * I`` and recompute exact ``A_inv`` and ``theta``."""
        for arm in range(self.num_arms):
            A_a = self.A[arm]
            np.subtract(A_a, self._prior, out=A_a)
            A_a *= self.decay_gamma
            A_a += self._prior
            # Exact symmetrization & inverse refresh on infrequent decay step
            self.A[arm] = 0.5 * (A_a + A_a.T)
            self.b[arm] *= self.decay_gamma
            self.A_inv[arm] = np.linalg.inv(self.A[arm])
            self.theta[arm] = self.A_inv[arm] @ self.b[arm]
            self._arm_updates[arm] = 0

    def _prepare_context(
        self,
        context: Union[Mapping[str, float], Sequence[float], np.ndarray],
        copy_out: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if (
            isinstance(context, np.ndarray)
            and context.dtype == np.float64
            and context.shape == (self.context_dim,)
            and context[0] == 1.0
        ):
            raw_x = context
        else:
            raw_x = build_raw_context(context, expected_dim=self.context_dim)
            if raw_x.shape != (self.context_dim,):
                raise ValueError(
                    f"Expected raw context of shape ({self.context_dim},), got {raw_x.shape}."
                )
        if self.standardize:
            x_t = self.standardizer.transform(raw_x, copy_out=copy_out)
        else:
            x_t = raw_x.copy() if copy_out else raw_x
        return raw_x, x_t

    def select_arm_fast(
        self,
        context: Union[Mapping[str, float], Sequence[float], np.ndarray],
        drift_flag: bool = False,
    ) -> Tuple[int, float, float, bool]:
        """Low-allocation selection returning ``(best_arm, score_margin_ms_proxy, max_bonus, decay_applied)``."""
        raw_x, x_t = self._prepare_context(context, copy_out=True)

        decay_applied = False
        if drift_flag:
            if self.enable_decay:
                cooldown_ok = (
                    self.decay_cooldown_chunks == 0
                    or self._last_decay_step is None
                    or (self._step_idx - self._last_decay_step) >= self.decay_cooldown_chunks
                )
                if cooldown_ok:
                    self.apply_decay()
                    self._last_decay_step = self._step_idx
                    decay_applied = True
            if self.enable_alpha_boost and self.alpha_boost_chunks > 0:
                self._boost_remaining = self.alpha_boost_chunks

        effective_alpha = self.alpha
        if self._boost_remaining > 0:
            effective_alpha = self.alpha * self.alpha_boost_factor
            self._boost_remaining -= 1
        self._last_effective_alpha = effective_alpha

        scores = self._scores_buf
        max_bonus = 0.0
        for arm in range(self.num_arms):
            A_inv_x = self.A_inv[arm] @ x_t
            self._pending_A_inv_x[arm] = A_inv_x
            quad = float(x_t @ A_inv_x)
            self._pending_quads[arm] = quad
            bonus = effective_alpha * math.sqrt(quad if quad > 0.0 else 0.0)
            if bonus > max_bonus:
                max_bonus = bonus
            scores[arm] = float(self.theta[arm] @ x_t) + bonus

        best_arm = self.tie_break_order[0]
        best_score = scores[best_arm]
        second_score = float("-inf")
        for arm in self.tie_break_order[1:]:
            s = scores[arm]
            if s > best_score + 1e-12:
                second_score = best_score
                best_score = s
                best_arm = arm
            elif s > second_score:
                second_score = s

        margin = best_score - second_score if second_score > float("-inf") else 0.0

        self._pending_raw_x = raw_x
        self._pending_x = x_t
        self._pending_arm = best_arm
        self._step_idx += 1
        return best_arm, margin, max_bonus, decay_applied

    def select_arm(
        self,
        context: Union[Mapping[str, float], Sequence[float], np.ndarray],
        drift_flag: bool = False,
    ) -> Tuple[int, SelectionInfo]:
        """Select an arm using UCB scores, preserving full ``SelectionInfo`` contract."""
        t0 = time.perf_counter_ns()
        best_arm, _, _, decay_applied = self.select_arm_fast(context, drift_flag=drift_flag)
        decision_time_ms = float(time.perf_counter_ns() - t0) * 1e-6
        assert self._pending_x is not None
        info = SelectionInfo(
            chosen_arm=best_arm,
            scores=tuple(self._scores_buf),
            effective_alpha=self._last_effective_alpha,
            decision_time_ms=decision_time_ms,
            decay_applied=decay_applied,
            standardized_x=self._pending_x.copy(),
        )
        return best_arm, info

    def update(
        self,
        chosen_arm: int,
        reward: float,
        context: Optional[Union[Mapping[str, float], Sequence[float], np.ndarray]] = None,
    ) -> None:
        """Update ONLY ``chosen_arm`` via rank-1 Sherman-Morrison + exact theta refresh."""
        if not (0 <= chosen_arm < self.num_arms):
            raise ValueError(f"chosen_arm {chosen_arm} out of range [0, {self.num_arms - 1}].")

        use_cached_u = False
        if context is None:
            if self._pending_x is None or self._pending_raw_x is None:
                raise ValueError(
                    "Must call select_arm() before update() or pass context explicitly."
                )
            raw_x, x_t = self._pending_raw_x, self._pending_x
            use_cached_u = True
        elif (
            self._pending_raw_x is not None
            and self._pending_x is not None
            and isinstance(context, np.ndarray)
            and context is self._pending_raw_x
        ):
            raw_x, x_t = self._pending_raw_x, self._pending_x
            use_cached_u = True
        else:
            raw_x, x_t = self._prepare_context(context, copy_out=True)

        self.A[chosen_arm] += np.outer(x_t, x_t)
        self.b[chosen_arm] += float(reward) * x_t
        self._arm_updates[chosen_arm] += 1

        if self._arm_updates[chosen_arm] % self.refresh_interval == 0:
            self.A[chosen_arm] = 0.5 * (self.A[chosen_arm] + self.A[chosen_arm].T)
            self.A_inv[chosen_arm] = np.linalg.inv(self.A[chosen_arm])
        else:
            if use_cached_u:
                u = self._pending_A_inv_x[chosen_arm]
                denom = 1.0 + float(self._pending_quads[chosen_arm])
            else:
                u = self.A_inv[chosen_arm] @ x_t
                denom = 1.0 + float(x_t @ u)
            self.A_inv[chosen_arm] -= np.outer(u, u) / denom

        self.theta[chosen_arm] = self.A_inv[chosen_arm] @ self.b[chosen_arm]

        if self.standardize:
            self.standardizer.update(raw_x)

        self._pending_raw_x = None
        self._pending_x = None
        self._pending_arm = None
