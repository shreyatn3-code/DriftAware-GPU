"""Python ctypes harness, CUDA build helper, and raw CSV schema/resume utilities.

Status:
    CUDA kernels are "Implemented, not compiled" until Colab output confirms
    ``correct == True`` across all arms, dtypes, and bin counts.

Timing & L2 Cache Policy:
    - ``kernel_ms`` excludes ``cudaMemsetAsync(d_hist, 0, ...)``, H2D, and D2H.
    - ``e2e_ms`` = ``h2d_ms + memset_ms + kernel_ms + d2h_ms``.
    - Repeated runs on a stationary ``d_input`` buffer may be L2-cache-warm on
      smaller chunks (e.g. 2**18 int32 = 1 MB fits inside T4's 4 MB L2).
      ``run_randomized_arm_benchmark`` randomizes arm order per repeat round, and
      ``measure_cache_warm_vs_cold`` provides an explicit rotating-buffer check.
"""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RAW_RESULTS_DIR

CUDA_SRC_DIR: Path = Path(__file__).resolve().parent / "cuda"
DEFAULT_SHARED_LIB_PATH: Path = CUDA_SRC_DIR / "libdriftaware_hist.so"

DA_DTYPE_UINT8: int = 0
DA_DTYPE_INT32: int = 1

DTYPE_TO_CODE: Dict[str, int] = {
    "uint8": DA_DTYPE_UINT8,
    "int32": DA_DTYPE_INT32,
}

RAW_TIMING_COLUMNS: Tuple[str, ...] = (
    "workload",
    "seed",
    "chunk_id",
    "arm",
    "kernel_ms_median",
    "kernel_ms_iqr",
    "e2e_ms_median",
    "correct",
    "n_elements",
    "num_bins",
    "dtype",
    "gpu_name",
    "driver",
    "cuda_version",
    "block_size",
    "grid_size",
    "repeats",
    "collision_prob",
    "norm_entropy",
    "max_bin_share",
    "jsd_prev",
    "feat_extract_ms_colab",
)

RAW_REPEAT_COLUMNS: Tuple[str, ...] = (
    "workload",
    "seed",
    "chunk_id",
    "arm",
    "repeat_idx",
    "kernel_ms",
)


@dataclass(frozen=True)
class GpuEnvironmentInfo:
    """Detected GPU and CUDA toolchain metadata."""

    gpu_name: str
    driver: str
    compute_cap: str
    arch_flag: str
    cuda_version: str
    sm_clock_mhz: str


def detect_gpu_environment() -> GpuEnvironmentInfo:
    """Detect NVIDIA GPU and nvcc toolchain; raise RuntimeError if either is missing."""
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError(
            "nvidia-smi not found on PATH. A CUDA-capable GPU runtime (e.g. Google Colab GPU) "
            "is required; simulated timings are never used."
        )
    if shutil.which("nvcc") is None:
        raise RuntimeError(
            "nvcc not found on PATH. CUDA toolkit is required to compile the kernels."
        )

    smi_proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=compute_cap,name,driver_version,clocks.current.sm",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if smi_proc.returncode != 0 or not smi_proc.stdout.strip():
        raise RuntimeError(
            f"nvidia-smi failed (rc={smi_proc.returncode}): {smi_proc.stderr.strip()}"
        )

    first_line = smi_proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 3:
        raise RuntimeError(f"Unexpected nvidia-smi output: {first_line!r}")

    compute_cap = parts[0]
    gpu_name = parts[1]
    driver = parts[2]
    sm_clock = parts[3] if len(parts) >= 4 else "unknown"

    cc_digits = compute_cap.replace(".", "")
    if not cc_digits.isdigit():
        raise RuntimeError(f"Invalid compute capability {compute_cap!r} from nvidia-smi.")
    arch_flag = f"-arch=sm_{cc_digits}"

    nvcc_proc = subprocess.run(
        ["nvcc", "--version"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if nvcc_proc.returncode != 0:
        raise RuntimeError(f"nvcc --version failed: {nvcc_proc.stderr.strip()}")
    match = re.search(r"release\s+([0-9]+\.[0-9]+)", nvcc_proc.stdout)
    cuda_version = match.group(1) if match else nvcc_proc.stdout.strip().splitlines()[-1]

    return GpuEnvironmentInfo(
        gpu_name=gpu_name,
        driver=driver,
        compute_cap=compute_cap,
        arch_flag=arch_flag,
        cuda_version=cuda_version,
        sm_clock_mhz=sm_clock,
    )


def compile_cuda_library(
    cuda_dir: Path = CUDA_SRC_DIR,
    out_path: Path = DEFAULT_SHARED_LIB_PATH,
    arch_flag: Optional[str] = None,
) -> Path:
    """Compile all CUDA kernel files into one shared library using detected -arch."""
    env_info = detect_gpu_environment() if arch_flag is None else None
    resolved_arch = arch_flag or env_info.arch_flag  # type: ignore[union-attr]

    sources = [
        cuda_dir / "global_atomic.cu",
        cuda_dir / "shared_histogram.cu",
        cuda_dir / "privatized_histogram.cu",
        cuda_dir / "histogram_api.cu",
    ]
    for src in sources:
        if not src.exists():
            raise FileNotFoundError(f"Missing CUDA source file: {src}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "nvcc",
        "-O3",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        resolved_arch,
        *[str(s) for s in sources],
        "-o",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(
            f"nvcc compilation failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return out_path


class CudaHistogramRunner:
    """ctypes wrapper around ``libdriftaware_hist.so``."""

    def __init__(self, lib_path: Path = DEFAULT_SHARED_LIB_PATH) -> None:
        if not Path(lib_path).exists():
            raise FileNotFoundError(f"Compiled CUDA shared library not found: {lib_path}")
        self._lib = ctypes.CDLL(str(lib_path))
        self._configure_signatures()
        self._initialized = False
        self._num_bins = 0
        self._dtype = ""

    def _configure_signatures(self) -> None:
        self._lib.da_init.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self._lib.da_init.restype = ctypes.c_int

        self._lib.da_upload_chunk.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self._lib.da_upload_chunk.restype = ctypes.c_int

        self._lib.da_run_arm.argtypes = [
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self._lib.da_run_arm.restype = ctypes.c_int

        self._lib.da_download_hist.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self._lib.da_download_hist.restype = ctypes.c_int

        self._lib.da_get_device_info.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self._lib.da_get_device_info.restype = ctypes.c_int

        self._lib.da_free.argtypes = []
        self._lib.da_free.restype = None

    def init(
        self,
        num_bins: int,
        dtype: str,
        max_n: int,
        block_size: int = 256,
        grid_size: int = 256,
    ) -> None:
        if dtype not in DTYPE_TO_CODE:
            raise ValueError(f"Unsupported dtype {dtype!r}; expected 'uint8' or 'int32'.")
        err_buf = ctypes.create_string_buffer(512)
        rc = self._lib.da_init(
            int(num_bins),
            DTYPE_TO_CODE[dtype],
            ctypes.c_size_t(int(max_n)),
            int(block_size),
            int(grid_size),
            err_buf,
            512,
        )
        if rc != 0:
            raise RuntimeError(f"da_init failed: {err_buf.value.decode('utf-8', errors='replace')}")
        self._initialized = True
        self._num_bins = int(num_bins)
        self._dtype = dtype

    def upload_chunk(self, chunk: np.ndarray) -> float:
        arr = np.ascontiguousarray(chunk)
        expected_dtype = np.uint8 if self._dtype == "uint8" else np.int32
        if arr.dtype != expected_dtype:
            arr = arr.astype(expected_dtype, copy=False)
        err_buf = ctypes.create_string_buffer(512)
        h2d_ms = ctypes.c_double(0.0)
        rc = self._lib.da_upload_chunk(
            arr.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_size_t(arr.size),
            ctypes.byref(h2d_ms),
            err_buf,
            512,
        )
        if rc != 0:
            raise RuntimeError(
                f"da_upload_chunk failed: {err_buf.value.decode('utf-8', errors='replace')}"
            )
        return float(h2d_ms.value)

    def run_arm(self, arm: int, n: int, warmup: int = 5, repeats: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        err_buf = ctypes.create_string_buffer(512)
        kernel_arr = np.zeros(repeats, dtype=np.float32)
        memset_arr = np.zeros(repeats, dtype=np.float32)
        rc = self._lib.da_run_arm(
            int(arm),
            ctypes.c_size_t(int(n)),
            int(warmup),
            int(repeats),
            kernel_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            memset_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            err_buf,
            512,
        )
        if rc != 0:
            raise RuntimeError(
                f"da_run_arm(arm={arm}) failed: {err_buf.value.decode('utf-8', errors='replace')}"
            )
        return kernel_arr.astype(np.float64), memset_arr.astype(np.float64)

    def download_hist(self) -> Tuple[np.ndarray, float]:
        err_buf = ctypes.create_string_buffer(512)
        hist = np.zeros(self._num_bins, dtype=np.uint32)
        d2h_ms = ctypes.c_double(0.0)
        rc = self._lib.da_download_hist(
            hist.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(d2h_ms),
            err_buf,
            512,
        )
        if rc != 0:
            raise RuntimeError(
                f"da_download_hist failed: {err_buf.value.decode('utf-8', errors='replace')}"
            )
        return hist, float(d2h_ms.value)

    def free(self) -> None:
        if getattr(self, "_lib", None) is not None:
            self._lib.da_free()
        self._initialized = False

    def __enter__(self) -> "CudaHistogramRunner":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.free()


def run_randomized_arm_benchmark(
    runner: CudaHistogramRunner,
    chunk: np.ndarray,
    num_bins: int,
    warmup: int = 5,
    repeats: int = 20,
    order_seed: int = 0,
) -> Dict[int, Dict[str, Any]]:
    """Run all 3 arms in randomized order per repeat round and verify against np.bincount.

    Each arm runs ``warmup`` untimed iterations first, then in each of ``repeats``
    rounds, the 3 arms are executed in a seeded random permutation (1 timed run
    each) to eliminate thermal/order bias.
    """
    ref_hist = np.bincount(chunk.astype(np.int64, copy=False), minlength=num_bins).astype(np.uint32)
    h2d_ms = runner.upload_chunk(chunk)
    n = int(chunk.size)

    kernel_samples: Dict[int, List[float]] = {0: [], 1: [], 2: []}
    memset_samples: Dict[int, List[float]] = {0: [], 1: [], 2: []}
    correct_flags: Dict[int, bool] = {0: True, 1: True, 2: True}
    d2h_times: Dict[int, float] = {}

    for arm in (0, 1, 2):
        runner.run_arm(arm=arm, n=n, warmup=warmup, repeats=1)
        hist, d2h_ms = runner.download_hist()
        correct_flags[arm] = bool(np.array_equal(hist, ref_hist))
        d2h_times[arm] = d2h_ms

    rng = np.random.default_rng(order_seed)
    for _ in range(repeats):
        order = rng.permutation([0, 1, 2])
        for arm_np in order:
            arm = int(arm_np)
            k_arr, m_arr = runner.run_arm(arm=arm, n=n, warmup=0, repeats=1)
            kernel_samples[arm].append(float(k_arr[0]))
            memset_samples[arm].append(float(m_arr[0]))

    results: Dict[int, Dict[str, Any]] = {}
    for arm in (0, 1, 2):
        k_np = np.asarray(kernel_samples[arm], dtype=np.float64)
        m_np = np.asarray(memset_samples[arm], dtype=np.float64)
        e2e_np = h2d_ms + m_np + k_np + d2h_times[arm]
        q25, q75 = np.percentile(k_np, [25.0, 75.0])
        results[arm] = {
            "kernel_ms_samples": k_np,
            "kernel_ms_median": float(np.median(k_np)),
            "kernel_ms_iqr": float(q75 - q25),
            "e2e_ms_median": float(np.median(e2e_np)),
            "correct": correct_flags[arm],
        }
    return results


def build_raw_output_paths(
    workload: str,
    chunk_size: int,
    num_bins: int,
    seed: int,
    raw_dir: Path = RAW_RESULTS_DIR,
) -> Tuple[Path, Path]:
    """Return canonical ``(timings_csv_path, repeats_csv_path)`` for one run."""
    suffix = f"{workload}_{chunk_size}_{num_bins}_seed{seed}"
    return (
        Path(raw_dir) / f"gpu_timings_{suffix}.csv",
        Path(raw_dir) / f"gpu_repeats_{suffix}.csv",
    )


def validate_raw_timing_df(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate a raw GPU timing DataFrame against required schema and invariants."""
    errors: List[str] = []
    missing = [col for col in RAW_TIMING_COLUMNS if col not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")
        return False, errors

    if df.empty:
        errors.append("Timing CSV is empty (0 rows).")
        return False, errors

    nan_cols = [col for col in RAW_TIMING_COLUMNS if df[col].isna().any()]
    if nan_cols:
        errors.append(f"NaN values found in columns: {nan_cols}")

    bad_correct = df[~df["correct"].astype(bool)]
    if not bad_correct.empty:
        errors.append(
            f"Found {len(bad_correct)} rows with correct=False "
            f"(arms={sorted(bad_correct['arm'].unique().tolist())})."
        )

    if (df["kernel_ms_median"] < 0).any() or (df["e2e_ms_median"] < 0).any():
        errors.append("Negative latency values found.")

    return len(errors) == 0, errors


def validate_raw_repeat_df(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate a raw per-repeat GPU timing DataFrame."""
    errors: List[str] = []
    missing = [col for col in RAW_REPEAT_COLUMNS if col not in df.columns]
    if missing:
        errors.append(f"Missing required repeat columns: {missing}")
        return False, errors
    if df.empty:
        errors.append("Repeats CSV is empty (0 rows).")
        return False, errors
    nan_cols = [col for col in RAW_REPEAT_COLUMNS if df[col].isna().any()]
    if nan_cols:
        errors.append(f"NaN values found in repeat columns: {nan_cols}")
    if (df["kernel_ms"] < 0).any():
        errors.append("Negative kernel_ms found in repeats CSV.")
    return len(errors) == 0, errors


def is_combination_completed(
    workload: str,
    chunk_size: int,
    num_bins: int,
    seed: int,
    expected_chunks: int,
    expected_repeats: int,
    raw_dir: Path = RAW_RESULTS_DIR,
) -> bool:
    """Return True iff both timing & repeat CSVs exist, pass schema, and match row counts."""
    timings_path, repeats_path = build_raw_output_paths(
        workload=workload,
        chunk_size=chunk_size,
        num_bins=num_bins,
        seed=seed,
        raw_dir=raw_dir,
    )
    if not timings_path.exists() or not repeats_path.exists():
        return False
    try:
        t_df = pd.read_csv(timings_path)
        r_df = pd.read_csv(repeats_path)
    except Exception:
        return False

    ok_t, _ = validate_raw_timing_df(t_df)
    ok_r, _ = validate_raw_repeat_df(r_df)
    if not ok_t or not ok_r:
        return False

    expected_timing_rows = int(expected_chunks) * 3
    expected_repeat_rows = int(expected_chunks) * 3 * int(expected_repeats)
    return len(t_df) == expected_timing_rows and len(r_df) == expected_repeat_rows
