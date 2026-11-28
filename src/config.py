"""Central configuration for DriftAware GPU Phase 2 dataset generation and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Core directory paths
DATASETS_DIR: Path = PROJECT_ROOT / "datasets"
SAMPLE_DATASETS_DIR: Path = DATASETS_DIR / "sample"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
PLOTS_DIR: Path = EXPERIMENTS_DIR / "plots"
RESULTS_DIR: Path = EXPERIMENTS_DIR / "results"
RAW_RESULTS_DIR: Path = RESULTS_DIR / "raw"
PROCESSED_RESULTS_DIR: Path = RESULTS_DIR / "processed"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
APP_DIR: Path = PROJECT_ROOT / "app"

# Phase 2 validation dataset defaults
N: int = 100_000
NUM_BINS: int = 256
CHUNKS: int = 10
SEED: int = 42

ZIPF_S_MODERATE: float = 0.8
ZIPF_S_EXTREME: float = 1.5
ZIPF_S_DYNAMIC: float = 1.2
ROTATION_STRIDE: int = 25

SAMPLE_ROWS_PER_CHUNK: int = 20

PATTERNS: Tuple[str, ...] = (
    "uniform",
    "moderate_skew",
    "extreme_skew",
    "dynamic_skew",
)

PATTERN_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(PATTERNS)}

# ---------------------------------------------------------------------------
# Stage B+ Experiment Configuration (separate from Phase 2 validation defaults)
# ---------------------------------------------------------------------------
EXPERIMENT_CHUNK_ELEMENTS: int = 2**20  # 1,048,576 elements per chunk
EXPERIMENT_SCALING_SIZES: Tuple[int, ...] = (2**18, 2**20, 2**22)
EXPERIMENT_NUM_CHUNKS: int = 40
EXPERIMENT_NUM_BINS: int = 256
EXPERIMENT_DTYPE: str = "int32"  # Accommodates num_bins=256 and larger sweeps (e.g. 4096)
EXPERIMENT_ROTATION_STRIDE: int = 25

EXPERIMENT_SEED_TUNING: int = 1
EXPERIMENT_SEED_TEST: int = 2
EXPERIMENT_DEFAULT_SEED: int = EXPERIMENT_SEED_TUNING

EXPERIMENT_WORKLOADS: Tuple[str, ...] = (
    "uniform",
    "moderate_skew",
    "extreme_skew",
    "scheduled_dynamic",
    "rotating_dynamic",
)
EXPERIMENT_WORKLOAD_INDEX: Dict[str, int] = {
    name: idx for idx, name in enumerate(EXPERIMENT_WORKLOADS)
}
EXPERIMENT_PHASE_SCHEDULE: Tuple[str, ...] = (
    "uniform",
    "moderate_skew",
    "extreme_skew",
    "moderate_skew",
)

EXPERIMENT_CONFIG: Dict[str, object] = {
    "chunk_elements": EXPERIMENT_CHUNK_ELEMENTS,
    "scaling_sizes": EXPERIMENT_SCALING_SIZES,
    "num_chunks": EXPERIMENT_NUM_CHUNKS,
    "num_bins": EXPERIMENT_NUM_BINS,
    "dtype": EXPERIMENT_DTYPE,
    "rotation_stride": EXPERIMENT_ROTATION_STRIDE,
    "seed_tuning": EXPERIMENT_SEED_TUNING,
    "seed_test": EXPERIMENT_SEED_TEST,
    "workloads": EXPERIMENT_WORKLOADS,
    "phase_schedule": EXPERIMENT_PHASE_SCHEDULE,
}


def get_dataset_dir(pattern: str) -> Path:
    """Return the directory path for a given dataset pattern."""
    if pattern not in PATTERN_INDEX:
        raise ValueError(f"Unknown pattern '{pattern}'. Expected one of {PATTERNS}.")
    return DATASETS_DIR / pattern


def get_dataset_csv_path(pattern: str) -> Path:
    """Return the CSV path for a given dataset pattern."""
    return get_dataset_dir(pattern) / f"{pattern}.csv"


def get_sample_csv_path(pattern: str) -> Path:
    """Return the committed sample CSV path for a given dataset pattern."""
    if pattern not in PATTERN_INDEX:
        raise ValueError(f"Unknown pattern '{pattern}'. Expected one of {PATTERNS}.")
    return SAMPLE_DATASETS_DIR / f"{pattern}_sample.csv"


def ensure_project_directories() -> None:
    """Create standard Phase 2 output directories if they do not exist."""
    dirs = [
        DATASETS_DIR,
        SAMPLE_DATASETS_DIR,
        PLOTS_DIR,
        RAW_RESULTS_DIR,
        PROCESSED_RESULTS_DIR,
        NOTEBOOKS_DIR,
        APP_DIR,
    ]
    for pattern in PATTERNS:
        dirs.append(get_dataset_dir(pattern))
    for path in dirs:
        path.mkdir(parents=True, exist_ok=True)
