"""Deterministic synthetic workload dataset generator for DriftAware GPU."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple, Union

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CHUNKS,
    EXPERIMENT_CHUNK_ELEMENTS,
    EXPERIMENT_DEFAULT_SEED,
    EXPERIMENT_DTYPE,
    EXPERIMENT_NUM_BINS,
    EXPERIMENT_NUM_CHUNKS,
    EXPERIMENT_PHASE_SCHEDULE,
    EXPERIMENT_ROTATION_STRIDE,
    EXPERIMENT_WORKLOAD_INDEX,
    EXPERIMENT_WORKLOADS,
    N,
    NUM_BINS,
    PATTERN_INDEX,
    PATTERNS,
    ROTATION_STRIDE,
    SAMPLE_ROWS_PER_CHUNK,
    SEED,
    ZIPF_S_DYNAMIC,
    ZIPF_S_EXTREME,
    ZIPF_S_MODERATE,
    ensure_project_directories,
    get_dataset_csv_path,
    get_sample_csv_path,
)

_ALLOWED_OVERRIDES = {
    "zipf_s_moderate",
    "zipf_s_extreme",
    "zipf_s_dynamic",
    "rotation_stride",
}


def build_probability_vector(
    pattern: str,
    num_bins: int,
    chunk_id: int,
    zipf_s_moderate: float = ZIPF_S_MODERATE,
    zipf_s_extreme: float = ZIPF_S_EXTREME,
    zipf_s_dynamic: float = ZIPF_S_DYNAMIC,
    rotation_stride: int = ROTATION_STRIDE,
) -> np.ndarray:
    """Build a normalized bin probability distribution for a pattern and chunk.

    Args:
        pattern: Distribution pattern name.
        num_bins: Number of discrete histogram bins.
        chunk_id: Zero-based chunk index used for dynamic rotation.
        zipf_s_moderate: Zipf exponent for moderate skew.
        zipf_s_extreme: Zipf exponent for extreme skew.
        zipf_s_dynamic: Zipf exponent for dynamic skew.
        rotation_stride: Number of bins to roll per chunk in dynamic skew.

    Returns:
        1D float64 probability vector of length ``num_bins`` summing to 1.0.
    """
    if pattern not in PATTERN_INDEX:
        raise ValueError(f"Unknown pattern '{pattern}'. Expected one of {PATTERNS}.")
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")
    if chunk_id < 0:
        raise ValueError(f"chunk_id must be >= 0, got {chunk_id}.")

    if pattern == "uniform":
        probs = np.full(num_bins, 1.0 / float(num_bins), dtype=np.float64)
        return probs

    ranks = np.arange(1, num_bins + 1, dtype=np.float64)
    if pattern == "moderate_skew":
        exponent = float(zipf_s_moderate)
    elif pattern == "extreme_skew":
        exponent = float(zipf_s_extreme)
    else:
        exponent = float(zipf_s_dynamic)

    weights = 1.0 / np.power(ranks, exponent)
    probs = weights / weights.sum()

    if pattern == "dynamic_skew":
        shift = (chunk_id * int(rotation_stride)) % num_bins
        probs = np.roll(probs, shift=shift)

    probs = probs / probs.sum()
    return probs


def generate_dataset(
    pattern: str,
    n: int = N,
    num_bins: int = NUM_BINS,
    chunks: int = CHUNKS,
    seed: int = SEED,
    **overrides: Any,
) -> pd.DataFrame:
    """Generate a reproducible chunked dataset for one skew pattern.

    Each (seed, pattern, chunk_id) tuple derives an independent RNG via
    ``np.random.SeedSequence`` so changing one dataset never alters another.

    Args:
        pattern: One of ``uniform``, ``moderate_skew``, ``extreme_skew``, ``dynamic_skew``.
        n: Total number of rows across all chunks.
        num_bins: Number of histogram bins (values generated in ``[0, num_bins - 1]``).
        chunks: Number of equal-sized chunks; must evenly divide ``n``.
        seed: Base integer seed.
        **overrides: Optional overrides among ``zipf_s_moderate``, ``zipf_s_extreme``,
            ``zipf_s_dynamic``, and ``rotation_stride``.

    Returns:
        DataFrame with exact columns ``["chunk_id", "value"]`` and ``int64`` dtypes.
    """
    unknown_keys = set(overrides.keys()) - _ALLOWED_OVERRIDES
    if unknown_keys:
        raise ValueError(f"Unsupported override keys: {sorted(unknown_keys)}")
    if pattern not in PATTERN_INDEX:
        raise ValueError(f"Unknown pattern '{pattern}'. Expected one of {PATTERNS}.")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}.")
    if chunks <= 0:
        raise ValueError(f"chunks must be positive, got {chunks}.")
    if n % chunks != 0:
        raise ValueError(f"n ({n}) must be divisible by chunks ({chunks}).")
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

    chunk_size = n // chunks
    pattern_idx = PATTERN_INDEX[pattern]

    chunk_id_parts: List[np.ndarray] = []
    value_parts: List[np.ndarray] = []

    for chunk_id in range(chunks):
        seed_seq = np.random.SeedSequence([int(seed), pattern_idx, chunk_id])
        rng = np.random.default_rng(seed_seq)
        probs = build_probability_vector(
            pattern=pattern,
            num_bins=num_bins,
            chunk_id=chunk_id,
            zipf_s_moderate=overrides.get("zipf_s_moderate", ZIPF_S_MODERATE),
            zipf_s_extreme=overrides.get("zipf_s_extreme", ZIPF_S_EXTREME),
            zipf_s_dynamic=overrides.get("zipf_s_dynamic", ZIPF_S_DYNAMIC),
            rotation_stride=overrides.get("rotation_stride", ROTATION_STRIDE),
        )
        values = rng.choice(num_bins, size=chunk_size, replace=True, p=probs).astype(np.int64)
        rng.shuffle(values)

        chunk_ids = np.full(chunk_size, chunk_id, dtype=np.int64)
        chunk_id_parts.append(chunk_ids)
        value_parts.append(values)

    df = pd.DataFrame(
        {
            "chunk_id": np.concatenate(chunk_id_parts),
            "value": np.concatenate(value_parts),
        }
    )

    assert len(df) == n, f"Expected {n} rows, got {len(df)}."
    assert list(df.columns) == ["chunk_id", "value"], f"Unexpected columns: {list(df.columns)}"
    assert int(df["value"].min()) >= 0, "Found negative value."
    assert int(df["value"].max()) < num_bins, f"Value exceeded {num_bins - 1}."
    chunk_counts = df["chunk_id"].value_counts()
    assert len(chunk_counts) == chunks and (chunk_counts == chunk_size).all(), (
        "Chunks do not all have equal size."
    )

    return df


def write_all_datasets(
    n: int = N,
    num_bins: int = NUM_BINS,
    chunks: int = CHUNKS,
    seed: int = SEED,
    **overrides: Any,
) -> Dict[str, Path]:
    """Generate and save all four datasets and small committed sample slices.

    Args:
        n: Total rows per dataset.
        num_bins: Number of histogram bins.
        chunks: Number of equal-sized chunks.
        seed: Base RNG seed.
        **overrides: Optional Zipf/rotation parameter overrides.

    Returns:
        Mapping from pattern name to the written full CSV path.
    """
    ensure_project_directories()
    written_paths: Dict[str, Path] = {}

    for pattern in PATTERNS:
        df = generate_dataset(
            pattern=pattern,
            n=n,
            num_bins=num_bins,
            chunks=chunks,
            seed=seed,
            **overrides,
        )
        out_path = get_dataset_csv_path(pattern)
        df.to_csv(out_path, index=False)
        written_paths[pattern] = out_path

        sample_df = (
            df.groupby("chunk_id", group_keys=False)
            .head(SAMPLE_ROWS_PER_CHUNK)
            .reset_index(drop=True)
        )
        sample_path = get_sample_csv_path(pattern)
        sample_df.to_csv(sample_path, index=False)

    return written_paths


def resolve_experiment_dtype(
    dtype: Union[str, np.dtype], num_bins: int
) -> np.dtype:
    """Validate and resolve the integer dtype for experiment chunk generation."""
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype("int32"), np.dtype("uint8")):
        raise ValueError(
            f"Unsupported experiment dtype '{resolved}'. Expected 'int32' or 'uint8'."
        )
    if resolved == np.dtype("uint8") and num_bins > 256:
        raise ValueError(
            f"uint8 dtype cannot represent num_bins={num_bins} > 256; use 'int32'."
        )
    return resolved


def get_workload_phase(workload: str, chunk_id: int, num_chunks: int) -> str:
    """Return the underlying distribution pattern for a workload at ``chunk_id``.

    Args:
        workload: Experiment workload name from ``EXPERIMENT_WORKLOADS``.
        chunk_id: Zero-based chunk index in ``[0, num_chunks - 1]``.
        num_chunks: Total number of chunks in the workload.

    Returns:
        Pattern name compatible with ``build_probability_vector``.
    """
    if workload not in EXPERIMENT_WORKLOAD_INDEX:
        raise ValueError(
            f"Unknown workload '{workload}'. Expected one of {EXPERIMENT_WORKLOADS}."
        )
    if chunk_id < 0 or chunk_id >= num_chunks:
        raise ValueError(f"chunk_id {chunk_id} out of range [0, {num_chunks - 1}].")

    if workload in ("uniform", "moderate_skew", "extreme_skew"):
        return workload
    if workload == "rotating_dynamic":
        return "dynamic_skew"

    num_phases = len(EXPERIMENT_PHASE_SCHEDULE)
    if num_chunks % num_phases != 0:
        raise ValueError(
            f"scheduled_dynamic requires num_chunks ({num_chunks}) divisible by {num_phases}."
        )
    phase_len = num_chunks // num_phases
    return EXPERIMENT_PHASE_SCHEDULE[chunk_id // phase_len]


def generate_chunks(
    workload: str,
    chunk_elements: int = EXPERIMENT_CHUNK_ELEMENTS,
    num_chunks: int = EXPERIMENT_NUM_CHUNKS,
    num_bins: int = EXPERIMENT_NUM_BINS,
    seed: int = EXPERIMENT_DEFAULT_SEED,
    dtype: Union[str, np.dtype] = EXPERIMENT_DTYPE,
    **overrides: Any,
) -> Iterator[Tuple[int, np.ndarray]]:
    """Lazily yield ``(chunk_id, values)`` arrays for large-scale experiments.

    Each chunk uses an independent RNG initialized from
    ``np.random.SeedSequence([seed, 100 + workload_idx, chunk_id])`` and keeps
    peak host memory bounded to a single chunk.

    Args:
        workload: One of ``uniform``, ``moderate_skew``, ``extreme_skew``,
            ``scheduled_dynamic``, or ``rotating_dynamic``.
        chunk_elements: Elements per chunk (default ``2**20``).
        num_chunks: Number of chunks to yield (default ``40``).
        num_bins: Number of histogram bins (default ``256``).
        seed: Base integer seed.
        dtype: Consistent integer array dtype (``"int32"`` or ``"uint8"``).
        **overrides: Optional overrides among ``zipf_s_moderate``, ``zipf_s_extreme``,
            ``zipf_s_dynamic``, and ``rotation_stride``.

    Yields:
        Tuples of ``(chunk_id, values)`` where ``values`` has shape
        ``(chunk_elements,)`` and values in ``[0, num_bins - 1]``.
    """
    unknown_keys = set(overrides.keys()) - _ALLOWED_OVERRIDES
    if unknown_keys:
        raise ValueError(f"Unsupported override keys: {sorted(unknown_keys)}")
    if workload not in EXPERIMENT_WORKLOAD_INDEX:
        raise ValueError(
            f"Unknown workload '{workload}'. Expected one of {EXPERIMENT_WORKLOADS}."
        )
    if chunk_elements <= 0:
        raise ValueError(f"chunk_elements must be positive, got {chunk_elements}.")
    if num_chunks <= 0:
        raise ValueError(f"num_chunks must be positive, got {num_chunks}.")
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

    resolved_dtype = resolve_experiment_dtype(dtype=dtype, num_bins=num_bins)
    workload_idx = EXPERIMENT_WORKLOAD_INDEX[workload]

    for chunk_id in range(num_chunks):
        phase_pattern = get_workload_phase(workload, chunk_id, num_chunks)
        seed_seq = np.random.SeedSequence([int(seed), 100 + workload_idx, chunk_id])
        rng = np.random.default_rng(seed_seq)
        probs = build_probability_vector(
            pattern=phase_pattern,
            num_bins=num_bins,
            chunk_id=chunk_id,
            zipf_s_moderate=overrides.get("zipf_s_moderate", ZIPF_S_MODERATE),
            zipf_s_extreme=overrides.get("zipf_s_extreme", ZIPF_S_EXTREME),
            zipf_s_dynamic=overrides.get("zipf_s_dynamic", ZIPF_S_DYNAMIC),
            rotation_stride=overrides.get("rotation_stride", EXPERIMENT_ROTATION_STRIDE),
        )
        values = rng.choice(num_bins, size=chunk_elements, replace=True, p=probs).astype(
            resolved_dtype
        )
        rng.shuffle(values)

        assert values.shape == (chunk_elements,)
        assert values.dtype == resolved_dtype
        assert int(values.min()) >= 0 and int(values.max()) < num_bins

        yield chunk_id, values


def main() -> None:
    """CLI entry point to generate all Phase 2 CSV datasets and print summaries."""
    paths = write_all_datasets()
    print(f"Generated {len(paths)} datasets (N={N}, NUM_BINS={NUM_BINS}, CHUNKS={CHUNKS}, SEED={SEED}):")
    for pattern, csv_path in paths.items():
        df = pd.read_csv(csv_path)
        size_kb = csv_path.stat().st_size / 1024.0
        print(f"\n=== {pattern} | path={csv_path} | rows={len(df)} | size={size_kb:.2f} KB ===")
        print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
