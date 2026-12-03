"""Disjoint LinUCB contextual bandit with online standardization, drift hooks, and cost-aware reward."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CONTEXT_DIM: int = 5
NON_BIAS_FEATURES: Tuple[str, ...] = (
    "collision_prob",
    "normalized_entropy",
    "max_bin_share",
    "jsd_prev",
)


def build_raw_context(
    features: Union[Mapping[str, float], Sequence[float], np.ndarray],
    expected_dim: int = CONTEXT_DIM,
) -> np.ndarray:
    """Construct raw context vector of length ``expected_dim`` with bias ``1.0`` at index 0."""
    if isinstance(features, Mapping):
        ent = float(features.get("normalized_entropy", features.get("norm_entropy", 0.0)))
        base = [
            1.0,
            float(features["collision_prob"]),
            ent,
            float(features["max_bin_share"]),
            float(features["jsd_prev"]),
        ]
        if expected_dim == 6:
            if "log2_num_bins" in features:
                base.append(float(features["log2_num_bins"]))
            elif "num_bins" in features:
                base.append(float(np.log2(float(features["num_bins"]))))
            else:
                raise ValueError("6D mapping context requires 'log2_num_bins' or 'num_bins'.")
        vec = np.array(base, dtype=np.float64)
        if vec.shape != (expected_dim,):
            raise ValueError(
                f"Expected {expected_dim} context elements from mapping, got {vec.shape}."
            )
        return vec

    arr = np.asarray(features, dtype=np.float64)
    if arr.shape == (expected_dim - 1,):
        return np.concatenate(([1.0], arr))
    if arr.shape == (expected_dim,):
        out = arr.copy()
        out[0] = 1.0
        return out
    raise ValueError(
        f"Expected {expected_dim - 1} or {expected_dim} context elements, got shape {arr.shape}."
    )


class RunningStandardizer:
    """Welford online z-score standardizer leaving the bias term (index 0) untouched.

    To prevent future or same-step data leakage, callers MUST invoke ``transform(x_t)``
    using statistics from steps ``0..t-1`` BEFORE making the decision for step ``t``,
    and invoke ``update(x_t)`` strictly AFTER step ``t``'s decision.
    """

    def __init__(self, dim: int = CONTEXT_DIM, eps: float = 1e-8) -> None:
        if dim < 2:
            raise ValueError(f"dim must be >= 2 (bias + >=1 feature), got {dim}.")
        self.dim = int(dim)
        self.eps = float(eps)
        self.count: int = 0
        self.mean: np.ndarray = np.zeros(self.dim - 1, dtype=np.float64)
        self.m2: np.ndarray = np.zeros(self.dim - 1, dtype=np.float64)

    def reset(self) -> None:
        """Reset running mean and variance statistics."""
        self.count = 0
        self.mean.fill(0.0)
        self.m2.fill(0.0)

    def std(self) -> np.ndarray:
        """Return per-feature standard deviation (1.0 when count < 2 or near-constant)."""
        if self.count < 2:
            return np.ones(self.dim - 1, dtype=np.float64)
        var = self.m2 / float(self.count - 1)
        std = np.sqrt(np.maximum(var, 0.0))
        return np.where(std > self.eps, std, 1.0)

    def transform(self, raw_x: np.ndarray) -> np.ndarray:
        """Standardize non-bias indices ``1..dim-1`` using current past-only statistics."""
        x = np.asarray(raw_x, dtype=np.float64).copy()
        if x.shape != (self.dim,):
            raise ValueError(f"Expected vector of shape ({self.dim},), got {x.shape}.")
        x[0] = 1.0
        if self.count >= 1:
            x[1:] = (x[1:] - self.mean) / self.std()
        return x

    def update(self, raw_x: np.ndarray) -> None:
        """Update running statistics with ``raw_x[1:]`` after step decision."""
        x = np.asarray(raw_x, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"Expected vector of shape ({self.dim},), got {x.shape}.")
        vals = x[1:]
        self.count += 1
        delta = vals - self.mean
        self.mean += delta / float(self.count)
        delta2 = vals - self.mean
        self.m2 += delta * delta2


class RewardNormalizer:
    """Convert observed chosen-arm latency (ms) into a bounded reward in ``[0, 1]``.

    Formula:
        Let ``total_ms = kernel_ms + decision_overhead_ms`` (where
        ``decision_overhead_ms = feature_extraction_ms + decision_time_ms`` for
        the cost-aware variant, or ``0.0`` for kernel-only reward).
        Raw utility is ``u = -ln(max(total_ms, min_ms))``.

        - When ``use_running_bounds=True`` (default, strictly bandit feedback):
          ``u_min`` and ``u_max`` are tracked ONLY over previously observed
          chosen-arm utilities. On the very first sample (or if ``u_max - u_min < eps``),
          returns ``0.5``; otherwise returns ``clip((u - u_min) / (u_max - u_min), 0.0, 1.0)``.
        - When ``use_running_bounds=False``: maps ``u`` linearly between
          ``[-ln(ref_max_ms), -ln(ref_min_ms)]`` clipped to ``[0.0, 1.0]``.

    Limitation note:
        When ``decision_overhead_ms`` exceeds the kernel runtime (or exceeds the
        maximum per-chunk speedup achievable over a zero-overhead static arm),
        a static non-adaptive controller with zero decision overhead cannot be
        beaten in end-to-end latency by construction.
    """

    def __init__(
        self,
        use_running_bounds: bool = True,
        ref_min_ms: float = 0.05,
        ref_max_ms: float = 20.0,
        min_ms: float = 1e-6,
    ) -> None:
        if ref_min_ms <= 0.0 or ref_max_ms <= ref_min_ms:
            raise ValueError("Require 0 < ref_min_ms < ref_max_ms.")
        if min_ms <= 0.0:
            raise ValueError("min_ms must be > 0.")

        self.use_running_bounds = bool(use_running_bounds)
        self.ref_u_min = float(-np.log(ref_max_ms))
        self.ref_u_max = float(-np.log(ref_min_ms))
        self.min_ms = float(min_ms)

        self.u_min: Optional[float] = None
        self.u_max: Optional[float] = None
        self.n_observed: int = 0

    def reset(self) -> None:
        """Reset running reward bounds."""
        self.u_min = None
        self.u_max = None
        self.n_observed = 0

    def compute_reward(
        self,
        kernel_ms: float,
        decision_overhead_ms: float = 0.0,
    ) -> float:
        """Compute bounded reward ``r in [0, 1]`` from observed chosen-arm latency."""
        if kernel_ms < 0.0:
            raise ValueError(f"kernel_ms must be non-negative, got {kernel_ms}.")
        if decision_overhead_ms < 0.0:
            raise ValueError(
                f"decision_overhead_ms must be non-negative, got {decision_overhead_ms}."
            )

        total_ms = float(kernel_ms) + float(decision_overhead_ms)
        u = float(-np.log(max(total_ms, self.min_ms)))

        if not self.use_running_bounds:
            denom = self.ref_u_max - self.ref_u_min
            return float(np.clip((u - self.ref_u_min) / denom, 0.0, 1.0))

        self.n_observed += 1
        if self.u_min is None or self.u_max is None:
            self.u_min = u
            self.u_max = u
            return 0.5

        self.u_min = min(self.u_min, u)
        self.u_max = max(self.u_max, u)
        span = self.u_max - self.u_min
        if span <= 1e-12:
            return 0.5
        return float(np.clip((u - self.u_min) / span, 0.0, 1.0))


@dataclass(frozen=True)
class SelectionInfo:
    """Diagnostic metadata returned alongside the chosen arm by ``DisjointLinUCB``."""

    chosen_arm: int
    scores: Tuple[float, ...]
    effective_alpha: float
    decision_time_ms: float
    decay_applied: bool
    standardized_x: np.ndarray


class DisjointLinUCB:
    """Disjoint LinUCB contextual bandit for per-chunk CUDA strategy selection.

    Maintains per-arm ridge matrices ``A_a = lambda * I + sum(x x^T)`` and
    response vectors ``b_a = sum(r x)``. Solves ``A_a^{-1} b_a`` and
    ``A_a^{-1} x`` via ``np.linalg.solve`` (never explicit inversion).

    Tie-breaking:
        Deterministic argmax over ``tie_break_order`` (default ``(0, 1, ..., num_arms - 1)``),
        updating the winner only if ``score > best_score + 1e-12``.

    Drift hooks — two independent, separately toggleable mechanisms:

    **Mechanism A — Alpha Boost** (``enable_alpha_boost=False`` by default):
        When a drift flag fires, temporarily multiplies ``alpha`` by ``alpha_boost_factor``
        for the next ``alpha_boost_chunks`` steps.  This widens the UCB exploration bonus
        so the bandit re-explores all arms quickly after a detected regime change.
        Safe to enable alone without decay.  Toggle with ``enable_alpha_boost``.

    **Mechanism B — Posterior Decay** (``enable_decay=False`` by default):
        When a drift flag fires (subject to cooldown), shrinks the learned posterior toward
        the ridge prior via::

            A_a  <-  lambda * I  +  gamma * (A_a - lambda * I)
            b_a  <-  gamma * b_a

        This preserves SPD (minimum eigenvalue >= ``lambda > 0``) and symmetry.
        **Safety note — permanent / high-frequency drift**: if drift fires on nearly every
        chunk and ``decay_cooldown_chunks = 0``, the posterior is erased before the bandit
        can exploit it and regret is *worse* than no decay (demonstrated in SYNTHETIC
        constant-drift scenario; see ``src/synthetic_bandit.py``).  For workloads with
        persistent or very frequent drift either (a) disable decay entirely
        (``enable_decay=False``) or (b) set ``decay_cooldown_chunks`` to a value that
        limits decay to at most once per N chunks.  Toggle with ``enable_decay`` and
        ``decay_cooldown_chunks``.

    Both mechanisms are independently toggleable for ablation studies.  The defaults
    (both ``False``) give a vanilla DisjointLinUCB with no drift response, which is the
    safest baseline when the drift frequency is unknown.
    """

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
    ) -> None:
        """Create a DisjointLinUCB bandit.

        Args:
            num_arms: Number of arms (>= 2).
            context_dim: Dimension of the context vector including the bias term (>= 2).
            alpha: UCB exploration coefficient.
            reg_lambda: Ridge regularization (> 0).  Also the minimum eigenvalue of A_a.
            standardize: If True, z-score standardize features 1..d-1 online (Welford).
            enable_alpha_boost: If True, boost alpha for ``alpha_boost_chunks`` steps on
                drift. Mechanism A — safe for all drift frequencies.
            alpha_boost_factor: Multiplier for alpha during boost period.
            alpha_boost_chunks: How many steps to sustain the boosted alpha.
            enable_decay: If True, shrink posterior toward prior on drift. Mechanism B —
                **unsafe for permanent/high-frequency drift when cooldown=0**: see class
                docstring.  Defaults to False.
            decay_gamma: Retention fraction in (0, 1] for posterior decay.
            decay_cooldown_chunks: Minimum chunks between decay applications (>= 0).
                Default 15. Set to 0 for unlimited frequency (dangerous under constant drift).
            tie_break_order: Permutation of arm indices for deterministic tie-breaking.
        """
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

        self._identity = np.eye(self.context_dim, dtype=np.float64)
        self.A: np.ndarray = np.zeros(
            (self.num_arms, self.context_dim, self.context_dim), dtype=np.float64
        )
        self.b: np.ndarray = np.zeros((self.num_arms, self.context_dim), dtype=np.float64)
        self.standardizer = RunningStandardizer(dim=self.context_dim)

        self._step_idx: int = 0
        self._boost_remaining: int = 0
        self._last_decay_step: Optional[int] = None
        self._pending_raw_x: Optional[np.ndarray] = None
        self._pending_x: Optional[np.ndarray] = None
        self._pending_arm: Optional[int] = None
        self.reset()

    def reset(self) -> None:
        """Reset all arm matrices, vectors, standardizer, and drift hook timers."""
        for arm in range(self.num_arms):
            self.A[arm] = self.reg_lambda * self._identity
        self.b.fill(0.0)
        self.standardizer.reset()
        self._step_idx = 0
        self._boost_remaining = 0
        self._last_decay_step = None
        self._pending_raw_x = None
        self._pending_x = None
        self._pending_arm = None

    def apply_decay(self) -> None:
        """Shrink learned parameters toward the SPD prior ``lambda * I``."""
        prior = self.reg_lambda * self._identity
        for arm in range(self.num_arms):
            self.A[arm] = prior + self.decay_gamma * (self.A[arm] - prior)
            self.A[arm] = 0.5 * (self.A[arm] + self.A[arm].T)
            self.b[arm] = self.decay_gamma * self.b[arm]

    def _prepare_context(
        self, context: Union[Mapping[str, float], Sequence[float], np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        raw_x = build_raw_context(context, expected_dim=self.context_dim)
        if raw_x.shape != (self.context_dim,):
            raise ValueError(
                f"Expected raw context of shape ({self.context_dim},), got {raw_x.shape}."
            )
        x_t = self.standardizer.transform(raw_x) if self.standardize else raw_x.copy()
        return raw_x, x_t

    def select_arm(
        self,
        context: Union[Mapping[str, float], Sequence[float], np.ndarray],
        drift_flag: bool = False,
    ) -> Tuple[int, SelectionInfo]:
        """Select an arm using UCB scores without updating statistics with ``context`` yet."""
        t0 = time.perf_counter()
        raw_x, x_t = self._prepare_context(context)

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

        scores = [0.0] * self.num_arms
        for arm in range(self.num_arms):
            A_a = self.A[arm]
            b_a = self.b[arm]
            theta_a = np.linalg.solve(A_a, b_a)
            A_inv_x = np.linalg.solve(A_a, x_t)
            quad = float(np.dot(x_t, A_inv_x))
            bonus = effective_alpha * float(np.sqrt(max(quad, 0.0)))
            scores[arm] = float(np.dot(theta_a, x_t)) + bonus

        best_arm = self.tie_break_order[0]
        best_score = scores[best_arm]
        for arm in self.tie_break_order[1:]:
            if scores[arm] > best_score + 1e-12:
                best_score = scores[arm]
                best_arm = arm

        decision_time_ms = (time.perf_counter() - t0) * 1000.0
        self._pending_raw_x = raw_x
        self._pending_x = x_t
        self._pending_arm = best_arm
        self._step_idx += 1

        info = SelectionInfo(
            chosen_arm=best_arm,
            scores=tuple(scores),
            effective_alpha=effective_alpha,
            decision_time_ms=float(decision_time_ms),
            decay_applied=decay_applied,
            standardized_x=x_t.copy(),
        )
        return best_arm, info

    def update(
        self,
        chosen_arm: int,
        reward: float,
        context: Optional[Union[Mapping[str, float], Sequence[float], np.ndarray]] = None,
    ) -> None:
        """Update ONLY the chosen arm's ``A_a, b_a`` and advance online standardizer."""
        if not (0 <= chosen_arm < self.num_arms):
            raise ValueError(f"chosen_arm {chosen_arm} out of range [0, {self.num_arms - 1}].")

        if context is not None:
            raw_x, x_t = self._prepare_context(context)
        elif self._pending_x is not None and self._pending_raw_x is not None:
            raw_x, x_t = self._pending_raw_x, self._pending_x
        else:
            raise ValueError("Must call select_arm() before update() or pass context explicitly.")

        self.A[chosen_arm] += np.outer(x_t, x_t)
        self.A[chosen_arm] = 0.5 * (self.A[chosen_arm] + self.A[chosen_arm].T)
        self.b[chosen_arm] += float(reward) * x_t

        if self.standardize:
            self.standardizer.update(raw_x)

        self._pending_raw_x = None
        self._pending_x = None
        self._pending_arm = None
