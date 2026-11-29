"""Build ``notebooks/colab_gpu_benchmark.ipynb`` deterministically using nbformat."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import nbformat as nbf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import NOTEBOOKS_DIR, ensure_project_directories


def build_colab_notebook(out_path: Path | None = None) -> Path:
    """Create ``notebooks/colab_gpu_benchmark.ipynb`` and return its path."""
    ensure_project_directories()
    target = out_path or (NOTEBOOKS_DIR / "colab_gpu_benchmark.ipynb")
    target.parent.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    cells: List[nbf.NotebookNode] = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# DriftAware GPU — Colab CUDA Benchmark Notebook

**Important:** This notebook runs ONLY on a real NVIDIA GPU with `nvcc`. It never simulates or fabricates timings.

## Exact Cell Execution Order & Estimated Runtime (T4 / L4 GPU)
1. **Cell 1 — GPU & NVCC Guard** (~5 s): Verifies `nvidia-smi` and `nvcc --version`. Stops immediately if missing.
2. **Cell 2 — Clone Repo & Install Deps** (~20 s): Set `REPO_URL` first, then clones repo and installs `requirements-colab.txt` (`numpy`, `pandas`).
3. **Cell 3 — Optional Google Drive Sync** (~10 s): Optional mount to back up incremental CSVs to Drive.
4. **Cell 4 — Compile CUDA Library & Smoke Test** (~20 s): Detects GPU compute capability (`-arch=sm_XX`), compiles `libdriftaware_hist.so`, and verifies exact `np.bincount` match across all 3 arms, both dtypes (`uint8`, `int32`), and both bin counts (`256`, `4096`).
5. **Cell 5 — Quick Verification Run** (~1–2 min): Runs 1 workload (`scheduled_dynamic`), `seed=1`, `chunk_size=2**18`, `10` chunks to verify CSV output and resume logic before the long run.
6. **Cell 6 — Main Benchmark Run (`num_bins=256`)** (~20–40 min): 5 workloads × 2 seeds (1=tuning, 2=test) × 3 chunk sizes (`2**18, 2**20, 2**22`) × 40 chunks × 20 randomized repeats. Writes CSVs incrementally per combination with automatic resume on disconnect.
7. **Cell 7 — Optional `num_bins=4096` Sweep** (disabled by default, ~15–25 min if enabled).
8. **Cell 8 — Colab Host Overhead Timing** (~15 s): Times `extract_subsample_features` + `DisjointLinUCB.select_arm/update` on the Colab CPU host.
9. **Cell 9 — Zip & Download Raw CSVs** (~10 s): Packages `experiments/results/raw/*.csv` for download.

### Timing & L2 Cache Policy
- `kernel_ms_median` / `kernel_ms_iqr`: kernel-only `cudaEvent` timing (**excludes** `cudaMemsetAsync`, H2D, and D2H).
- `e2e_ms_median`: `h2d_ms + memset_ms + kernel_ms + d2h_ms`.
- Repeated runs on a stationary device buffer may be L2-cache-warm on smaller chunks (e.g. `2**18` int32 = 1 MB); Cell 6 includes an explicit warm-vs-cold check."""
        )
    )

    # Cell 1: nvidia-smi and nvcc guard
    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 1: Verify NVIDIA GPU and nvcc (stop immediately if either is missing)
import shutil
import subprocess

if shutil.which("nvidia-smi") is None:
    raise RuntimeError("No NVIDIA GPU runtime detected (nvidia-smi missing). Switch Colab Runtime -> GPU.")
if shutil.which("nvcc") is None:
    raise RuntimeError("CUDA compiler nvcc not found on PATH. Cannot compile kernels.")

smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
if smi.returncode != 0:
    raise RuntimeError(f"nvidia-smi failed:\\n{smi.stderr}")
print(smi.stdout)

nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, check=False)
if nvcc.returncode != 0:
    raise RuntimeError(f"nvcc --version failed:\\n{nvcc.stderr}")
print(nvcc.stdout)"""
        )
    )

    # Cell 2: REPO_URL + git clone + pip install -r requirements-colab.txt
    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 2: Clone repository and install Colab-only dependencies (numpy, pandas)
import os
import subprocess
from pathlib import Path

REPO_URL = ""  # <-- REQUIRED: paste your GitHub repository URL before running
assert REPO_URL.strip() != "", "Set REPO_URL to your GitHub repository URL before running Cell 2."

REPO_DIR = Path("/content/DriftAware-GPU")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

os.chdir(REPO_DIR)
subprocess.run(["pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
print("Working directory:", Path.cwd())"""
        )
    )

    # Cell 3: Optional Google Drive mount
    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 3: Optional Google Drive backup directory for incremental CSVs
from pathlib import Path

ENABLE_DRIVE_SYNC = False
DRIVE_BACKUP_DIR = Path("/content/drive/MyDrive/DriftAware_GPU_raw")

if ENABLE_DRIVE_SYNC:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    print("Drive backup enabled:", DRIVE_BACKUP_DIR)
else:
    print("Drive backup disabled (CSVs still saved incrementally under experiments/results/raw/).")"""
        )
    )

    # Cell 4: Compile CUDA library & tiny smoke test across all arms, dtypes, bin counts
    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 4: Compile libdriftaware_hist.so with detected -arch and run smoke test
import numpy as np
from src.cuda_harness import (
    CudaHistogramRunner,
    compile_cuda_library,
    detect_gpu_environment,
    run_randomized_arm_benchmark,
)

gpu_env = detect_gpu_environment()
print(f"Detected GPU: {gpu_env.gpu_name} | CC={gpu_env.compute_cap} ({gpu_env.arch_flag}) | "
      f"Driver={gpu_env.driver} | CUDA={gpu_env.cuda_version} | SM_Clock={gpu_env.sm_clock_mhz}")

so_path = compile_cuda_library(arch_flag=gpu_env.arch_flag)
print("Compiled shared library:", so_path)

smoke_configs = [
    ("uint8", 256),
    ("int32", 256),
    ("int32", 4096),
]
rng = np.random.default_rng(12345)
for dtype_str, num_bins in smoke_configs:
    np_dtype = np.uint8 if dtype_str == "uint8" else np.int32
    chunk = rng.integers(0, num_bins, size=16384, dtype=np_dtype)
    with CudaHistogramRunner(so_path) as runner:
        runner.init(num_bins=num_bins, dtype=dtype_str, max_n=chunk.size, block_size=256, grid_size=64)
        res = run_randomized_arm_benchmark(runner, chunk, num_bins=num_bins, warmup=2, repeats=5, order_seed=0)
    for arm in (0, 1, 2):
        assert res[arm]["correct"] is True, f"Smoke test FAILED for dtype={dtype_str}, bins={num_bins}, arm={arm}"
    print(f"Smoke PASS: dtype={dtype_str:5s}, num_bins={num_bins:4d} -> "
          f"medians=[{res[0]['kernel_ms_median']:.4f}, {res[1]['kernel_ms_median']:.4f}, {res[2]['kernel_ms_median']:.4f}] ms, all correct=True")"""
        )
    )

    # Cell 5: Quick Verification Run (1 workload, 1 seed, 2**18, 10 chunks)
    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 5: Quick verification run (scheduled_dynamic, seed=1, n=2**18, 10 chunks)
import shutil
import time
import numpy as np
import pandas as pd
from src.config import RAW_RESULTS_DIR, ensure_project_directories
from src.cuda_harness import (
    CudaHistogramRunner,
    build_raw_output_paths,
    is_combination_completed,
    run_randomized_arm_benchmark,
    validate_raw_repeat_df,
    validate_raw_timing_df,
)
from src.data_generator import generate_chunks
from src.feature_extractor import extract_subsample_features

ensure_project_directories()


def run_benchmark_combination(
    workload: str,
    seed: int,
    chunk_size: int,
    num_chunks: int,
    num_bins: int = 256,
    dtype_str: str = "int32",
    warmup: int = 5,
    repeats: int = 20,
    block_size: int = 256,
    grid_size: int = 256,
    sample_size: int = 2**14,
    out_dir=RAW_RESULTS_DIR,
) -> tuple:
    timings_path, repeats_path = build_raw_output_paths(
        workload=workload, chunk_size=chunk_size, num_bins=num_bins, seed=seed, raw_dir=out_dir
    )
    if is_combination_completed(
        workload=workload,
        chunk_size=chunk_size,
        num_bins=num_bins,
        seed=seed,
        expected_chunks=num_chunks,
        expected_repeats=repeats,
        raw_dir=out_dir,
    ):
        print(f"[SKIP/RESUME] Already completed: {timings_path.name}")
        return timings_path, repeats_path

    timing_rows = []
    repeat_rows = []
    prev_probs = None

    with CudaHistogramRunner(so_path) as runner:
        runner.init(
            num_bins=num_bins,
            dtype=dtype_str,
            max_n=chunk_size,
            block_size=block_size,
            grid_size=grid_size,
        )
        for chunk_id, chunk in enumerate(
            generate_chunks(
                workload=workload,
                num_chunks=num_chunks,
                chunk_elements=chunk_size,
                num_bins=num_bins,
                seed=seed,
                dtype=dtype_str,
            )
        ):
            feat, prev_probs = extract_subsample_features(
                chunk=chunk,
                num_bins=num_bins,
                sample_size=sample_size,
                rng_or_seed=seed * 10000 + chunk_id,
                prev_probs=prev_probs,
            )
            arm_res = run_randomized_arm_benchmark(
                runner=runner,
                chunk=chunk,
                num_bins=num_bins,
                warmup=warmup,
                repeats=repeats,
                order_seed=seed * 10000 + chunk_id,
            )
            for arm in (0, 1, 2):
                r = arm_res[arm]
                if not r["correct"]:
                    raise RuntimeError(
                        f"Correctness mismatch! workload={workload}, seed={seed}, chunk={chunk_id}, arm={arm}"
                    )
                timing_rows.append(
                    {
                        "workload": workload,
                        "seed": seed,
                        "chunk_id": chunk_id,
                        "arm": arm,
                        "kernel_ms_median": r["kernel_ms_median"],
                        "kernel_ms_iqr": r["kernel_ms_iqr"],
                        "e2e_ms_median": r["e2e_ms_median"],
                        "correct": bool(r["correct"]),
                        "n_elements": chunk_size,
                        "num_bins": num_bins,
                        "dtype": dtype_str,
                        "gpu_name": gpu_env.gpu_name,
                        "driver": gpu_env.driver,
                        "cuda_version": gpu_env.cuda_version,
                        "block_size": block_size,
                        "grid_size": grid_size,
                        "repeats": repeats,
                        "collision_prob": feat["collision_prob"],
                        "norm_entropy": feat["normalized_entropy"],
                        "max_bin_share": feat["max_bin_share"],
                        "jsd_prev": feat["jsd_prev"],
                        "feat_extract_ms_colab": feat["extraction_time_ms"],
                    }
                )
                for rep_idx, val in enumerate(r["kernel_ms_samples"]):
                    repeat_rows.append(
                        {
                            "workload": workload,
                            "seed": seed,
                            "chunk_id": chunk_id,
                            "arm": arm,
                            "repeat_idx": rep_idx,
                            "kernel_ms": float(val),
                        }
                    )

    t_df = pd.DataFrame(timing_rows)
    r_df = pd.DataFrame(repeat_rows)
    ok_t, errs_t = validate_raw_timing_df(t_df)
    ok_r, errs_r = validate_raw_repeat_df(r_df)
    if not ok_t or not ok_r:
        raise RuntimeError(f"Validation failed: timing_errs={errs_t}, repeat_errs={errs_r}")

    t_df.to_csv(timings_path, index=False)
    r_df.to_csv(repeats_path, index=False)

    if "ENABLE_DRIVE_SYNC" in globals() and ENABLE_DRIVE_SYNC:
        shutil.copy2(timings_path, DRIVE_BACKUP_DIR / timings_path.name)
        shutil.copy2(repeats_path, DRIVE_BACKUP_DIR / repeats_path.name)

    return timings_path, repeats_path


quick_dir = RAW_RESULTS_DIR / "_quick_check"
quick_dir.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
qt, qr = run_benchmark_combination(
    workload="scheduled_dynamic",
    seed=1,
    chunk_size=2**18,
    num_chunks=10,
    num_bins=256,
    dtype_str="int32",
    warmup=3,
    repeats=10,
    out_dir=quick_dir,
)
print(f"Quick verification finished in {time.perf_counter() - t0:.2f}s -> {qt.name}")"""
        )
    )

    # Cell 6: Main Run (5 workloads x 2 seeds x 3 sizes x 40 chunks, num_bins=256) + L2 cache warm vs cold check
    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 6: Main benchmark run (num_bins=256, incremental CSVs + resume support)
from src.config import (
    EXPERIMENT_NUM_CHUNKS,
    EXPERIMENT_SCALING_SIZES,
    EXPERIMENT_SEED_TEST,
    EXPERIMENT_SEED_TUNING,
    EXPERIMENT_WORKLOADS,
)

MAIN_WORKLOADS = EXPERIMENT_WORKLOADS
MAIN_SEEDS = (EXPERIMENT_SEED_TUNING, EXPERIMENT_SEED_TEST)  # 1=tuning, 2=test
MAIN_SIZES = EXPERIMENT_SCALING_SIZES  # (2**18, 2**20, 2**22)

total_combos = len(MAIN_WORKLOADS) * len(MAIN_SEEDS) * len(MAIN_SIZES)
done_count = 0
for size in MAIN_SIZES:
    for seed in MAIN_SEEDS:
        for workload in MAIN_WORKLOADS:
            done_count += 1
            print(f"\\n[{done_count}/{total_combos}] Running {workload} | size={size} | bins=256 | seed={seed}")
            tp, rp = run_benchmark_combination(
                workload=workload,
                seed=seed,
                chunk_size=size,
                num_chunks=EXPERIMENT_NUM_CHUNKS,
                num_bins=256,
                dtype_str="int32",
                warmup=5,
                repeats=20,
                out_dir=RAW_RESULTS_DIR,
            )
            print(f"Saved: {tp.name}, {rp.name}")

# Explicit L2 cache warm vs rotating-chunk cold check (on 2**18 int32)
cold_chunks = list(
    generate_chunks("uniform", num_chunks=5, chunk_elements=2**18, num_bins=256, seed=99, dtype="int32")
)
with CudaHistogramRunner(so_path) as runner:
    runner.init(num_bins=256, dtype="int32", max_n=2**18, block_size=256, grid_size=256)
    warm_res = run_randomized_arm_benchmark(runner, cold_chunks[0], num_bins=256, warmup=5, repeats=10, order_seed=1)
    cold_times = {0: [], 1: [], 2: []}
    for c in cold_chunks:
        runner.upload_chunk(c)
        for arm in (0, 1, 2):
            k_arr, _ = runner.run_arm(arm=arm, n=2**18, warmup=0, repeats=1)
            cold_times[arm].append(float(k_arr[0]))
print("\\nL2 Cache Check (n=2**18 int32):")
for arm in (0, 1, 2):
    print(f"  Arm {arm}: warm_median={warm_res[arm]['kernel_ms_median']:.4f} ms | "
          f"cold_upload_median={np.median(cold_times[arm]):.4f} ms")"""
        )
    )

    # Cell 7: Optional 4096-bin sweep
    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 7 (OPTIONAL): Sweep num_bins=4096 (disabled by default; enable if GO/NO-GO proposes it)
RUN_4096_SWEEP = False

if RUN_4096_SWEEP:
    for seed in (1, 2):
        for workload in EXPERIMENT_WORKLOADS:
            tp, rp = run_benchmark_combination(
                workload=workload,
                seed=seed,
                chunk_size=2**20,
                num_chunks=EXPERIMENT_NUM_CHUNKS,
                num_bins=4096,
                dtype_str="int32",
                warmup=5,
                repeats=20,
                out_dir=RAW_RESULTS_DIR,
            )
            print(f"4096-bin saved: {tp.name}")
else:
    print("RUN_4096_SWEEP=False (skipped).")"""
        )
    )

    # Cell 8: Colab host controller overhead timing
    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 8: Measure LinUCB decision + subsample feature extraction overhead on Colab host
import time
import numpy as np
import pandas as pd
from src.config import RAW_RESULTS_DIR
from src.data_generator import generate_chunks
from src.drift_detector import JSDDriftDetector
from src.feature_extractor import extract_subsample_features
from src.linucb import DisjointLinUCB, RewardNormalizer

bandit = DisjointLinUCB(alpha=0.8, reg_lambda=1.0, standardize=True)
detector = JSDDriftDetector(threshold=0.097082)
reward_norm = RewardNormalizer(use_running_bounds=True)

rows = []
prev_probs = None
for chunk_id, chunk in enumerate(
    generate_chunks("scheduled_dynamic", num_chunks=40, chunk_elements=2**20, num_bins=256, seed=1, dtype="int32")
):
    feat, prev_probs = extract_subsample_features(chunk, num_bins=256, sample_size=2**14, rng_or_seed=chunk_id, prev_probs=prev_probs)
    t_sel0 = time.perf_counter()
    drift_flag = detector.update(feat["jsd_prev"])
    arm, info = bandit.select_arm(feat, drift_flag=drift_flag)
    sel_ms = (time.perf_counter() - t_sel0) * 1000.0

    t_upd0 = time.perf_counter()
    r = reward_norm.compute_reward(kernel_ms=1.0, decision_overhead_ms=feat["extraction_time_ms"] + sel_ms)
    bandit.update(arm, r)
    upd_ms = (time.perf_counter() - t_upd0) * 1000.0

    rows.append(
        {
            "chunk_id": chunk_id,
            "feat_extract_ms_colab": feat["extraction_time_ms"],
            "select_ms_colab": sel_ms,
            "update_ms_colab": upd_ms,
            "total_decision_ms_colab": feat["extraction_time_ms"] + sel_ms + upd_ms,
        }
    )

oh_df = pd.DataFrame(rows)
oh_path = RAW_RESULTS_DIR / "colab_host_overhead.csv"
oh_df.to_csv(oh_path, index=False)
print(f"Saved Colab host overhead CSV: {oh_path}")
print(oh_df.median(numeric_only=True))"""
        )
    )

    # Cell 9: Download zip
    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 9: Zip raw CSV results and download
import shutil
from pathlib import Path
from src.config import RAW_RESULTS_DIR

zip_base = Path("/content/driftaware_raw_results")
zip_path = shutil.make_archive(str(zip_base), "zip", root_dir=str(RAW_RESULTS_DIR))
print("Created archive:", zip_path)

try:
    from google.colab import files
    files.download(zip_path)
except ImportError:
    print("Not running in Google Colab UI; archive is at:", zip_path)"""
        )
    )

    nb["cells"] = cells
    with open(target, "w", encoding="utf-8") as fh:
        nbf.write(nb, fh)
    return target


if __name__ == "__main__":
    path = build_colab_notebook()
    print(f"Generated {path}")
