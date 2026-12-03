# DriftAware-GPU
Adaptive GPU Aggregation Framework using Runtime Feedback, LinUCB and Dynamic Data Skew Detection.

## 1. Research Problem
GPU parallel histogram/aggregation kernels face a fundamental trade-off under **dynamic data skew** and varying bin counts (`num_bins`):
- **Global Atomic (`global_atomic`)** suffers severe atomic contention under skewed distributions (e.g., Zipfian `s=1.5`) at low bin counts, but can outperform shared-memory privatization when `num_bins` is large (e.g., `12,288`) and collision probability is low.
- **Shared-Memory Privatized (`shared_histogram`)** reduces global atomic contention at `256` bins, but incurs shared-memory/sweep overhead at larger bin counts.
- **Block-Privatized (`privatized_histogram`)** provides strong contention resilience across moderate-to-high skew, with higher setup/reduction cost than `global_atomic` on uncontended large-bin workloads.

Because real-world streams shift between uniform, moderate skew, extreme skew, and rotating hot-bin phases, no single static kernel is optimal across all regimes.

## 2. Proposed Approach
DriftAware-GPU combines lightweight per-chunk feature extraction, drift detection, and contextual bandit selection:
1. **Per-Chunk Feature Extraction (`src/feature_extractor.py`)**: Extracts collision probability, normalized entropy, max bin share, Jensen-Shannon Divergence (`jsd_prev`), and `log2(num_bins)` (6D replay context `[1.0, collision_prob, norm_entropy, max_bin_share, jsd_prev, log2(num_bins)]`).
2. **JSD Drift Detection (`src/drift_detector.py`)**: Monitors consecutive-chunk distribution shifts via Jensen-Shannon Divergence against per-`num_bins` thresholds calibrated on `seed=1`.
3. **Contextual Bandit Controller (`src/linucb.py`, `src/adaptive_controller.py`)**: Uses `DisjointLinUCB` with running feature standardization, bounded online reward normalization, and drift-triggered adaptation hooks (exploration `alpha` boost and covariance decay `gamma` with cooldown) to select among the three CUDA strategies (`0: global_atomic`, `1: shared_histogram`, `2: privatized_histogram`) from observed runtime feedback.

## 3. Project Architecture & Directory Structure
```text
DriftAware-GPU/
├── app/
│   └── phase2_dashboard.py            # Streamlit visualization dashboard
├── datasets/                          # Phase 2 synthetic datasets + sample CSVs
├── experiments/
│   ├── check_go_nogo.py               # Stage E raw GPU CSV validation & GO/NO-GO gate
│   ├── run_replay.py                  # Stage F2 trace-driven replay (seed-1 tune, seed-2 eval)
│   ├── run_f3_ablation.py             # Stage F3 controlled ablation experiments (seed 2)
│   ├── run_f3_followup.py             # Stage F3 split hook ablations & paired CI comparisons
│   ├── plots/                         # Phase 2 synthetic & distribution plots
│   └── results/
│       ├── raw/                       # 121 tracked Colab Tesla T4 CSVs (timings, repeats, overhead)
│       ├── processed/                 # Validation CSVs & F2 replay outputs
│       ├── f3_ablation_seed2/         # F3 ablation CSVs, plots, and validation reports
│       └── f6_final/figures/          # F6 final publication-quality figures
├── notebooks/
│   ├── 02_data_analysis.ipynb         # Phase 2 data analysis notebook
│   └── colab_gpu_benchmark.ipynb      # Generated Google Colab Tesla T4 CUDA benchmark
├── src/
│   ├── cuda/                          # CUDA kernels (.cuh / .cu) for 3 histogram strategies
│   ├── adaptive_controller.py         # Replay evaluation, seed-1 tuning, rule-based & bandit policies
│   ├── build_colab_notebook.py        # Generator for notebooks/colab_gpu_benchmark.ipynb
│   ├── config.py                      # Central dataset & Stage B+ experiment configuration
│   ├── contention_estimator.py        # Contention metrics
│   ├── cpu_baseline.py                # CPU reference histogram
│   ├── cuda_harness.py                # CUDA execution/harness utilities
│   ├── data_generator.py              # Synthetic workload generator
│   ├── drift_detector.py              # JSD drift detector
│   ├── feature_extractor.py           # Chunk feature extraction
│   ├── linucb.py                      # DisjointLinUCB, RunningStandardizer, RewardNormalizer
│   ├── make_phase2_figures.py         # Matplotlib figure generator for Phase 2
│   ├── synthetic_bandit.py            # Synthetic bandit simulation
│   └── validate_data.py               # Dataset validation checks
├── tests/                             # 8 pytest test modules (72 tests)
├── requirements.txt                   # Local Python 3.10+ dependencies
└── requirements-colab.txt             # Minimal Google Colab dependencies
```

## 4. Software & Hardware Requirements
- **Local CPU Replay, Analysis & Tests:**
  - OS: Windows / Linux / macOS with **Python 3.10+** (verified on Windows with `.venv`).
  - Dependencies listed in `requirements.txt` (`numpy>=1.26`, `pandas>=2.0`, `matplotlib>=3.8`, `scipy>=1.11`, `pytest>=8.0`, `streamlit>=1.35`, `plotly>=5.20`, `jupyter>=1.0`, `ipykernel>=6.29`, `nbformat>=5.10`, `nbconvert>=7.16`, `tqdm>=4.66`).
- **Raw CUDA Kernel Benchmarking:**
  - Requires an **NVIDIA GPU** and **CUDA Toolkit (`nvcc`)** (raw timings in `experiments/results/raw/` were collected on a **Google Colab Tesla T4** GPU; `requirements-colab.txt` covers `numpy>=1.26` and `pandas>=2.0`).

## 5. Setup & Installation (Windows Virtual Environment)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(You can also invoke commands directly via `.\.venv\Scripts\python.exe` without activating the shell.)*

## 6. Running Unit Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v --tb=short
```
Expected result: `72 passed` across 8 test files in `tests/`.

## 7. Running Replay & Ablation Experiments
All replay and ablation experiments operate deterministically on the tracked Tesla T4 trace CSVs in `experiments/results/raw/`:

```powershell
# 1. Validate raw GPU CSVs and run Stage E GO/NO-GO gate
.\.venv\Scripts\python.exe experiments/check_go_nogo.py

# 2. Run Stage F2 trace-driven replay (tunes on seed=1, evaluates on seed=2)
.\.venv\Scripts\python.exe experiments/run_replay.py

# 3. Run Stage F3 controlled ablations on seed=2 (uses frozen seed-1 parameters)
.\.venv\Scripts\python.exe experiments/run_f3_ablation.py

# 4. Run Stage F3 follow-up (split hook ablations, frozen seed-1 LinUCB, paired CIs)
.\.venv\Scripts\python.exe experiments/run_f3_followup.py
```

## 8. Running the Colab GPU Benchmark
To regenerate the raw CUDA kernel benchmarks from scratch:
1. Open `notebooks/colab_gpu_benchmark.ipynb` in Google Colab with a GPU runtime (e.g., Tesla T4) and `nvcc` available.
2. Execute the notebook cells to compile `src/cuda/*.cu`, run the workload/bin/seed sweeps, and export `gpu_timings_*.csv`, `gpu_repeats_*.csv`, and `colab_host_overhead.csv` into `experiments/results/raw/`.
3. If `src/build_colab_notebook.py` is modified, regenerate the notebook with:
   ```powershell
   .\.venv\Scripts\python.exe src/build_colab_notebook.py
   ```

## 9. Locations of Data, Results, Reports & Figures
- **Raw GPU Benchmark CSVs (121 tracked files):** `experiments/results/raw/`
- **Processed Validation & F2 Replay CSVs/Logs:** `experiments/results/processed/`
- **F3 Ablation CSVs, Plots & Reports:** `experiments/results/f3_ablation_seed2/` (`F3_ABLATION_REPORT.md`, `F3_FOLLOWUP_REPORT.md`, `F3_FINAL_VALIDATION_REPORT.md`)
- **Validation, Reproducibility & Final Analysis Reports:**
  - `F4_CONTROLLER_VALIDATION_REPORT.md`
  - `F5_REPRODUCIBILITY_REPORT.md`
  - `F6_DATA_INVENTORY.md`
  - `F6_FINAL_ANALYSIS_REPORT.md`
- **Figures:** `experiments/plots/` (Phase 2), `experiments/results/f3_ablation_seed2/plots/` (F3), and `experiments/results/f6_final/figures/` (F6).

## 10. Current Limitations & Reproducibility Notes
- **Trace-driven replay:** F2/F3 evaluations replay measured Tesla T4 chunk timings (`kernel_only` and `end_to_end`) and model decision overhead via measured Colab host timings (`colab_host_overhead.csv`); physical kernel-switching overhead on live CUDA streams is not separately measured in replay.
- **Single test seed (`seed=2`):** F3's 30 runs vary `(replay_seed, tie_break_order)` over the same `seed=2` workload stream rather than 30 independent workload realizations.
- **Pooled `sample_once` order sensitivity:** Pooled `sample_once` results depend on workload ordering and state carryover across bin counts (`256` vs. `12,288`), as documented in `replay_sensitivity.csv` and `F3_FINAL_VALIDATION_REPORT.md`.
- **F4 test coverage caveat:** `tests/test_adaptive_controller.py` verifies `evaluate_policy_stream` counterfactual isolation on chunk `0` and prefix causal isolation via a manual `DisjointLinUCB` loop; end-to-end `evaluate_policy_stream` execution on a full future-corrupted stream is noted as a partial coverage gap in the F4 review.
- **Local Windows GPU/Notebook limitations:** Regenerating `experiments/results/raw/` requires an NVIDIA GPU + `nvcc` (not present in a CPU-only local setup), and `jupyter nbconvert` execution may be blocked by Windows Application Control (`WinError 4551`), in which case `src/make_phase2_figures.py` generates Phase 2 figures directly.
