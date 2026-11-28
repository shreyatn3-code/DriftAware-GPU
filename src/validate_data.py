"""Reusable statistical/drift metrics and Phase 2 dataset validation suite."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CHUNKS,
    N,
    NUM_BINS,
    PATTERNS,
    PROCESSED_RESULTS_DIR,
    ensure_project_directories,
    get_dataset_csv_path,
)


def compute_histogram(values: np.ndarray, num_bins: int = NUM_BINS) -> np.ndarray:
    """Compute integer bin counts over ``[0, num_bins - 1]`` using ``np.bincount``."""
    arr = np.asarray(values, dtype=np.int64)
    if arr.size == 0:
        return np.zeros(num_bins, dtype=np.int64)
    if int(arr.min()) < 0 or int(arr.max()) >= num_bins:
        raise ValueError(
            f"Values must lie in [0, {num_bins - 1}], got [{int(arr.min())}, {int(arr.max())}]."
        )
    return np.bincount(arr, minlength=num_bins).astype(np.int64)


def compute_probabilities(hist: np.ndarray) -> np.ndarray:
    """Normalize a non-negative histogram vector into a probability distribution."""
    counts = np.asarray(hist, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0.0:
        return np.zeros_like(counts, dtype=np.float64)
    return counts / total


def max_bin_share(probs: np.ndarray) -> float:
    """Return the maximum single-bin probability share."""
    p = np.asarray(probs, dtype=np.float64)
    if p.size == 0:
        return 0.0
    return float(np.max(p))


def top_k_share(probs: np.ndarray, k: int = 3) -> float:
    """Return the sum of the largest ``k`` bin probabilities."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    p = np.asarray(probs, dtype=np.float64)
    if p.size == 0:
        return 0.0
    k_eff = min(k, p.size)
    return float(np.sum(np.sort(p)[-k_eff:]))


def shannon_entropy(probs: np.ndarray) -> float:
    """Compute base-2 Shannon entropy in bits, safely ignoring zero-probability bins."""
    p = np.asarray(probs, dtype=np.float64)
    nonzero = p[p > 0.0]
    if nonzero.size == 0:
        return 0.0
    return float(-np.sum(nonzero * np.log2(nonzero)))


def normalized_entropy(probs: np.ndarray, num_bins: int = NUM_BINS) -> float:
    """Compute Shannon entropy normalized by ``log2(num_bins)`` in ``[0, 1]``."""
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
    return float(shannon_entropy(probs) / np.log2(float(num_bins)))


def collision_probability(probs: np.ndarray) -> float:
    """Compute collision probability ``sum(p_i^2)``."""
    p = np.asarray(probs, dtype=np.float64)
    return float(np.sum(p * p))


def _kl_divergence_base2(p: np.ndarray, m: np.ndarray) -> float:
    """Compute base-2 KL divergence ``sum(p * log2(p / m))`` safely over ``p > 0``."""
    mask = (p > 0.0) & (m > 0.0)
    if not np.any(mask):
        return 0.0
    return float(np.sum(p[mask] * np.log2(p[mask] / m[mask])))


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Compute base-2 Jensen-Shannon divergence bounded in ``[0, 1]`` without NaNs.

    Args:
        p: First probability distribution (1D non-negative array).
        q: Second probability distribution (1D non-negative array of same length).

    Returns:
        JSD(P, Q) in bits, clipped to ``[0.0, 1.0]``.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Shape mismatch: {p_arr.shape} vs {q_arr.shape}.")

    p_sum = float(p_arr.sum())
    q_sum = float(q_arr.sum())
    if p_sum <= 0.0 or q_sum <= 0.0:
        return 0.0

    p_norm = p_arr / p_sum
    q_norm = q_arr / q_sum
    m = 0.5 * (p_norm + q_norm)

    jsd = 0.5 * _kl_divergence_base2(p_norm, m) + 0.5 * _kl_divergence_base2(q_norm, m)
    return float(np.clip(jsd, 0.0, 1.0))


def verify_jsd_properties() -> None:
    """Assert fundamental JSD boundary properties (identity=0, disjoint=1)."""
    p = np.array([0.5, 0.25, 0.25, 0.0], dtype=np.float64)
    q_disjoint_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q_disjoint_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)

    jsd_self = jensen_shannon_divergence(p, p)
    jsd_disjoint = jensen_shannon_divergence(q_disjoint_a, q_disjoint_b)

    assert abs(jsd_self - 0.0) < 1e-12, f"Expected JSD(P, P)=0, got {jsd_self}"
    assert abs(jsd_disjoint - 1.0) < 1e-12, f"Expected disjoint JSD=1, got {jsd_disjoint}"


def compute_chunk_metrics(
    values: np.ndarray,
    num_bins: int = NUM_BINS,
    prev_probs: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute standard distribution and drift metrics for one chunk of values.

    Args:
        values: 1D integer array of values in ``[0, num_bins - 1]``.
        num_bins: Histogram bin count.
        prev_probs: Optional probability vector of the previous chunk for JSD.

    Returns:
        Tuple of ``(metrics_dict, probs)`` where ``jsd_prev`` is ``0.0`` if
        ``prev_probs`` is None.
    """
    hist = compute_histogram(values, num_bins=num_bins)
    probs = compute_probabilities(hist)
    ent = shannon_entropy(probs)
    norm_ent = normalized_entropy(probs, num_bins=num_bins)
    coll = collision_probability(probs)
    max_share = max_bin_share(probs)
    top3 = top_k_share(probs, k=3)
    jsd_prev = (
        jensen_shannon_divergence(prev_probs, probs) if prev_probs is not None else 0.0
    )

    metrics = {
        "max_bin_share": max_share,
        "top3_share": top3,
        "shannon_entropy": ent,
        "normalized_entropy": norm_ent,
        "collision_prob": coll,
        "jsd_prev": jsd_prev,
    }
    return metrics, probs


def validate_all_datasets(
    expected_n: int = N,
    num_bins: int = NUM_BINS,
    expected_chunks: int = CHUNKS,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Validate generated CSV datasets, save summary CSVs, and return results.

    Returns:
        Tuple of ``(dataset_summary_df, chunk_metrics_df, validation_report)``.
    """
    ensure_project_directories()
    verify_jsd_properties()

    dataset_rows: List[Dict[str, Any]] = []
    chunk_rows: List[Dict[str, Any]] = []
    check_results: List[Tuple[str, bool, str]] = []

    for pattern in PATTERNS:
        csv_path = get_dataset_csv_path(pattern)
        df = pd.read_csv(csv_path)

        schema_ok = list(df.columns) == ["chunk_id", "value"]
        rows_ok = len(df) == expected_n
        vals_ok = (
            int(df["value"].min()) >= 0
            and int(df["value"].max()) <= (num_bins - 1)
        )
        chunks_present = sorted(df["chunk_id"].unique().tolist())
        chunk_count_ok = chunks_present == list(range(expected_chunks))
        expected_chunk_size = expected_n // expected_chunks
        sizes_ok = bool((df["chunk_id"].value_counts() == expected_chunk_size).all())

        check_results.append(
            (
                f"{pattern}: schema/rows/range/chunks",
                schema_ok and rows_ok and vals_ok and chunk_count_ok and sizes_ok,
                f"rows={len(df)}, cols={list(df.columns)}, range=[{int(df['value'].min())},{int(df['value'].max())}]",
            )
        )

        whole_metrics, _ = compute_chunk_metrics(df["value"].to_numpy(), num_bins=num_bins)

        prev_probs: Optional[np.ndarray] = None
        consecutive_jsds: List[float] = []
        dominant_bins: List[int] = []

        for chunk_id in range(expected_chunks):
            chunk_vals = df.loc[df["chunk_id"] == chunk_id, "value"].to_numpy()
            c_metrics, probs = compute_chunk_metrics(
                chunk_vals, num_bins=num_bins, prev_probs=prev_probs
            )
            dom_bin = int(np.argmax(probs))
            dominant_bins.append(dom_bin)
            if prev_probs is not None:
                consecutive_jsds.append(c_metrics["jsd_prev"])
            prev_probs = probs

            chunk_rows.append(
                {
                    "dataset": pattern,
                    "chunk_id": chunk_id,
                    "n_rows": int(len(chunk_vals)),
                    "dominant_bin": dom_bin,
                    **c_metrics,
                }
            )

        mean_jsd = float(np.mean(consecutive_jsds)) if consecutive_jsds else 0.0
        max_jsd = float(np.max(consecutive_jsds)) if consecutive_jsds else 0.0

        dataset_rows.append(
            {
                "dataset": pattern,
                "n_rows": int(len(df)),
                "chunks": expected_chunks,
                "max_bin_share": whole_metrics["max_bin_share"],
                "top3_share": whole_metrics["top3_share"],
                "shannon_entropy": whole_metrics["shannon_entropy"],
                "normalized_entropy": whole_metrics["normalized_entropy"],
                "collision_prob": whole_metrics["collision_prob"],
                "mean_consecutive_jsd": mean_jsd,
                "max_consecutive_jsd": max_jsd,
            }
        )

    summary_df = pd.DataFrame(dataset_rows)
    chunk_df = pd.DataFrame(chunk_rows)

    by_name = summary_df.set_index("dataset")
    coll_u = float(by_name.loc["uniform", "collision_prob"])
    coll_m = float(by_name.loc["moderate_skew", "collision_prob"])
    coll_e = float(by_name.loc["extreme_skew", "collision_prob"])
    coll_ok = (coll_u < coll_m) and (coll_m < coll_e)
    check_results.append(
        (
            "collision_prob ordering (uniform < moderate < extreme)",
            coll_ok,
            f"{coll_u:.6f} < {coll_m:.6f} < {coll_e:.6f}",
        )
    )

    ent_u = float(by_name.loc["uniform", "normalized_entropy"])
    ent_m = float(by_name.loc["moderate_skew", "normalized_entropy"])
    ent_e = float(by_name.loc["extreme_skew", "normalized_entropy"])
    ent_ok = (ent_u > ent_m) and (ent_m > ent_e)
    check_results.append(
        (
            "normalized_entropy ordering (uniform > moderate > extreme)",
            ent_ok,
            f"{ent_u:.6f} > {ent_m:.6f} > {ent_e:.6f}",
        )
    )

    static_names = ["uniform", "moderate_skew", "extreme_skew"]
    static_jsds = {name: float(by_name.loc[name, "mean_consecutive_jsd"]) for name in static_names}
    max_static_jsd = max(static_jsds.values())
    dynamic_jsd = float(by_name.loc["dynamic_skew", "mean_consecutive_jsd"])

    # Data-derived threshold: midpoint between largest observed static mean JSD and dynamic mean JSD.
    jsd_threshold = 0.5 * (max_static_jsd + dynamic_jsd)
    separation_ratio = dynamic_jsd / max(max_static_jsd, 1e-12)
    static_near_zero = max_static_jsd < jsd_threshold
    dynamic_above_threshold = (dynamic_jsd > jsd_threshold) and (separation_ratio >= 5.0)

    check_results.append(
        (
            "static mean consecutive JSD below data-derived threshold",
            static_near_zero,
            f"max_static={max_static_jsd:.6f} < threshold={jsd_threshold:.6f}",
        )
    )
    check_results.append(
        (
            "dynamic_skew mean consecutive JSD above data-derived threshold (>=5x separation)",
            dynamic_above_threshold,
            f"dynamic={dynamic_jsd:.6f} > threshold={jsd_threshold:.6f} (ratio={separation_ratio:.2f}x)",
        )
    )

    summary_path = PROCESSED_RESULTS_DIR / "dataset_validation.csv"
    chunk_path = PROCESSED_RESULTS_DIR / "chunk_validation.csv"
    summary_df.to_csv(summary_path, index=False)
    chunk_df.to_csv(chunk_path, index=False)

    report = {
        "summary_csv": summary_path,
        "chunk_csv": chunk_path,
        "static_jsds": static_jsds,
        "max_static_jsd": max_static_jsd,
        "dynamic_jsd": dynamic_jsd,
        "jsd_threshold": jsd_threshold,
        "separation_ratio": separation_ratio,
        "checks": check_results,
    }
    return summary_df, chunk_df, report


def main() -> None:
    """CLI entry point to validate all Phase 2 datasets and print PASS/FAIL output."""
    summary_df, _, report = validate_all_datasets()

    print("=== Phase 2 Dataset Validation Summary ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\n=== Data-Derived JSD Threshold Reasoning ===")
    print(
        f"Observed static mean consecutive JSDs: "
        + ", ".join(f"{k}={v:.6f}" for k, v in report["static_jsds"].items())
    )
    print(f"Max static mean JSD       : {report['max_static_jsd']:.6f}")
    print(f"Dynamic mean JSD          : {report['dynamic_jsd']:.6f}")
    print(
        f"Chosen threshold (midpoint): {report['jsd_threshold']:.6f} "
        f"(separation = {report['separation_ratio']:.2f}x)"
    )

    print("\n=== Validation Checks ===")
    all_passed = True
    for label, passed, detail in report["checks"]:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {label} -> {detail}")
        if not passed:
            all_passed = False

    print(f"\nSaved dataset summary: {report['summary_csv']}")
    print(f"Saved per-chunk metrics: {report['chunk_csv']}")

    if not all_passed:
        raise AssertionError("One or more Phase 2 dataset validation checks failed.")


if __name__ == "__main__":
    main()
