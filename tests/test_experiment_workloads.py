"""Tests for Stage B experiment workload configuration and lazy chunk generator."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import GeneratorType

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    EXPERIMENT_CHUNK_ELEMENTS,
    EXPERIMENT_NUM_BINS,
    EXPERIMENT_NUM_CHUNKS,
    EXPERIMENT_SCALING_SIZES,
    EXPERIMENT_SEED_TEST,
    EXPERIMENT_SEED_TUNING,
    EXPERIMENT_WORKLOADS,
)
from src.data_generator import generate_chunks, get_workload_phase
from src.validate_data import (
    collision_probability,
    compute_histogram,
    compute_probabilities,
)


def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


def test_experiment_config_defaults() -> None:
    """Verify Stage B experiment defaults match project specifications."""
    assert EXPERIMENT_CHUNK_ELEMENTS == 2**20
    assert EXPERIMENT_SCALING_SIZES == (2**18, 2**20, 2**22)
    assert EXPERIMENT_NUM_CHUNKS == 40
    assert EXPERIMENT_NUM_BINS == 256
    assert EXPERIMENT_SEED_TUNING == 1
    assert EXPERIMENT_SEED_TEST == 2


@pytest.mark.parametrize("workload", EXPERIMENT_WORKLOADS)
@pytest.mark.parametrize("dtype_str", ["int32", "uint8"])
def test_generate_chunks_lazy_shapes_ranges_and_reproducibility(
    workload: str, dtype_str: str
) -> None:
    """Verify lazy yielding, shape, dtype, range, and seed reproducibility."""
    n_elems = 4_096
    n_chunks = 8

    gen_a = generate_chunks(
        workload=workload,
        chunk_elements=n_elems,
        num_chunks=n_chunks,
        num_bins=EXPERIMENT_NUM_BINS,
        seed=EXPERIMENT_SEED_TUNING,
        dtype=dtype_str,
    )
    assert isinstance(gen_a, GeneratorType)

    chunks_a = list(gen_a)
    chunks_b = list(
        generate_chunks(
            workload=workload,
            chunk_elements=n_elems,
            num_chunks=n_chunks,
            num_bins=EXPERIMENT_NUM_BINS,
            seed=EXPERIMENT_SEED_TUNING,
            dtype=dtype_str,
        )
    )
    chunks_diff = list(
        generate_chunks(
            workload=workload,
            chunk_elements=n_elems,
            num_chunks=n_chunks,
            num_bins=EXPERIMENT_NUM_BINS,
            seed=EXPERIMENT_SEED_TEST,
            dtype=dtype_str,
        )
    )

    assert len(chunks_a) == n_chunks
    for cid, arr in chunks_a:
        assert arr.shape == (n_elems,)
        assert arr.dtype == np.dtype(dtype_str)
        assert int(arr.min()) >= 0
        assert int(arr.max()) < EXPERIMENT_NUM_BINS
        assert _array_sha256(arr) == _array_sha256(chunks_b[cid][1])
        assert _array_sha256(arr) != _array_sha256(chunks_diff[cid][1])


def test_uint8_rejects_more_than_256_bins() -> None:
    """uint8 cannot store bin indices >= 256 and must raise ValueError."""
    with pytest.raises(ValueError, match="uint8"):
        list(
            generate_chunks(
                workload="uniform",
                chunk_elements=1024,
                num_chunks=4,
                num_bins=512,
                dtype="uint8",
            )
        )


def test_scheduled_dynamic_phases_and_collision_progression() -> None:
    """Verify abrupt phase transitions and rising/falling collision probability."""
    n_chunks = 40
    chunk_elems = 16_384
    phase_colls = {0: [], 1: [], 2: [], 3: []}

    expected_phases = (
        ["uniform"] * 10
        + ["moderate_skew"] * 10
        + ["extreme_skew"] * 10
        + ["moderate_skew"] * 10
    )

    for cid, arr in generate_chunks(
        workload="scheduled_dynamic",
        chunk_elements=chunk_elems,
        num_chunks=n_chunks,
        num_bins=EXPERIMENT_NUM_BINS,
        seed=EXPERIMENT_SEED_TUNING,
    ):
        assert get_workload_phase("scheduled_dynamic", cid, n_chunks) == expected_phases[cid]
        probs = compute_probabilities(compute_histogram(arr, num_bins=EXPERIMENT_NUM_BINS))
        phase_colls[cid // 10].append(collision_probability(probs))

    mean_p0 = float(np.mean(phase_colls[0]))
    mean_p1 = float(np.mean(phase_colls[1]))
    mean_p2 = float(np.mean(phase_colls[2]))
    mean_p3 = float(np.mean(phase_colls[3]))

    assert mean_p0 < mean_p1 < mean_p2
    assert mean_p2 > mean_p3
    assert mean_p3 > mean_p0


def test_rotating_dynamic_shifts_hot_bin() -> None:
    """Consecutive chunks in rotating_dynamic must shift their dominant bin."""
    dominant_bins = []
    for _, arr in generate_chunks(
        workload="rotating_dynamic",
        chunk_elements=8_192,
        num_chunks=8,
        num_bins=EXPERIMENT_NUM_BINS,
        seed=EXPERIMENT_SEED_TUNING,
    ):
        hist = compute_histogram(arr, num_bins=EXPERIMENT_NUM_BINS)
        dominant_bins.append(int(np.argmax(hist)))

    for idx in range(1, len(dominant_bins)):
        assert dominant_bins[idx] != dominant_bins[idx - 1]


def test_full_2_pow_20_single_chunk_generation() -> None:
    """Verify default 2**20 chunk size generates cleanly with exact shape and range."""
    cid, arr = next(
        generate_chunks(
            workload="scheduled_dynamic",
            chunk_elements=EXPERIMENT_CHUNK_ELEMENTS,
            num_chunks=EXPERIMENT_NUM_CHUNKS,
            num_bins=EXPERIMENT_NUM_BINS,
            seed=EXPERIMENT_SEED_TUNING,
        )
    )
    assert cid == 0
    assert arr.shape == (2**20,)
    assert int(arr.min()) >= 0 and int(arr.max()) < 256
