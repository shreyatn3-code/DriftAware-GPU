# DriftAware GPU — Frontend UI Implementation Plan (Phase 0)

> **Scope & Preservation:** Phase 0 architecture and data audit for the standalone React research demonstration dashboard. All existing Python/CUDA research code, experiment scripts, raw Tesla T4 CSVs, processed F2/F3 results, and F1–F6 reports are treated as **strictly read-only**.

---

## 1. Verified Repository Inventory

| Directory / File | Contents Verified on Disk | Role in Frontend Plan |
|---|---|---|
| `src/` | 14 Python modules (`config.py`, `data_generator.py`, `validate_data.py`, `feature_extractor.py`, `drift_detector.py`, `contention_estimator.py`, `linucb.py`, `adaptive_controller.py`, `synthetic_bandit.py`, `cpu_baseline.py`, `cuda_harness.py`, `build_colab_notebook.py`, `make_phase2_figures.py`, `__init__.py`) | Reference logic for metric definitions, 6D context, and deterministic replay export |
| `src/cuda/` | 5 CUDA files (`common.cuh`, `global_atomic.cu`, `shared_histogram.cu`, `privatized_histogram.cu`, `histogram_api.cu`) | Kernel strategy metadata (`Arm 0`, `Arm 1`, `Arm 2`) |
| `experiments/` | `check_go_nogo.py`, `run_replay.py`, `run_f3_ablation.py`, `run_f3_followup.py`, `plots/` (5 Phase-2 PNGs) | Experiment definitions & methodology provenance |
| `experiments/results/raw/` | **121 tracked CSVs**: 60 `gpu_timings_*.csv`, 60 `gpu_repeats_*.csv`, `colab_host_overhead.csv` | Primary source of measured Tesla T4 GPU & Xeon host timings |
| `experiments/results/processed/` | `dataset_validation.csv`, `chunk_validation.csv`, `replay_seed1_tuning_params.csv`, `replay_main_results.csv`, `replay_ablations.csv`, `replay_sensitivity.csv`, `replay_first_run_log.txt` | F2 replay results, sensitivity, and frozen seed-1 parameters |
| `experiments/results/f3_ablation_seed2/` | `ablation_seed2.csv`, `ablation_summary.csv`, `ablation_hooks_split.csv`, `exploratory_frozen_seed1_linucb.csv`, `f3_ci_comparisons.csv`, `ablation_configuration.json`, `ablation_execution_log.txt`, `plots/` (3 PNGs), `F3_*.md` | F3 controlled ablation runs, 95% bootstrap CIs, paired CI findings |
| `experiments/results/f6_final/figures/` | 11 publication-quality 300 DPI PNGs (`01_*.png` .. `11_*.png`) | Reference visuals & validation benchmarks |
| `app/phase2_dashboard.py` | 220-line Streamlit + Plotly explorer (`generate_dataset`, `compute_chunk_metrics`, `compute_histogram`) | Inspiration for interactive chunk/histogram & JSD exploration |
| `datasets/` | 4 full Phase-2 CSVs (`uniform`, `moderate_skew`, `extreme_skew`, `dynamic_skew`, 100k rows each) + `datasets/sample/` (4 sample CSVs, 200 rows each) | Source for baseline vs. current histogram distributions |
| `notebooks/` | `02_data_analysis.ipynb`, `colab_gpu_benchmark.ipynb` (plus root `DriftAware_GPU_Experiments.ipynb`) | Benchmark provenance documentation |
| `tests/` | 8 pytest files (`72` passing tests) | Verification baseline |
| `README.md`, `requirements.txt` | Full research README + 12 Python dependencies (`numpy>=1.26`, `pandas>=2.0`, etc.) | Environment & setup documentation |

---

## 2. Existing Data Inventory & Schemas (0 Missing Values Across All CSVs)

### 2.1 Raw GPU & Host Measurements (`experiments/results/raw/`)
- **`gpu_timings_*.csv` (60 files, 7,200 rows, 0 nulls):**
  - *Columns:* `workload` (`str`), `seed` (`int64`), `chunk_id` (`int64`), `arm` (`int64`), `kernel_ms_median` (`float64`), `kernel_ms_iqr` (`float64`), `e2e_ms_median` (`float64`), `correct` (`bool`), `n_elements` (`int64`), `num_bins` (`int64`), `dtype` (`str`), `gpu_name` (`str`), `driver` (`str`), `cuda_version` (`float64`), `block_size` (`int64`), `grid_size` (`int64`), `repeats` (`int64`), `collision_prob` (`float64`), `norm_entropy` (`float64`), `max_bin_share` (`float64`), `jsd_prev` (`float64`), `feat_extract_ms_colab` (`float64`).
  - *Coverage:* Workloads `['uniform', 'moderate_skew', 'extreme_skew', 'scheduled_dynamic', 'rotating_dynamic']`; `seed` in `[1, 2]`; `arm` in `[0, 1, 2]`; `num_bins` in `[256, 4096, 8192, 12288]` at `n_elements = 1,048,576` (`2^20`), plus `256` bins at `2^18` and `2^22`; `chunk_id = 0..39`; `Tesla T4`, CUDA `13.0`, `100%` `correct == True`.
  - *Supports:* Per-chunk GPU metrics (`kernel_ms_median`, `kernel_ms_iqr`, `e2e_ms_median`, `collision_prob`, `norm_entropy`, `max_bin_share`, `jsd_prev`). Actual GPU hardware measurements.
- **`gpu_repeats_*.csv` (60 files, 144,000 rows, 0 nulls):**
  - *Columns:* `workload` (`str`), `seed` (`int64`), `chunk_id` (`int64`), `arm` (`int64`), `repeat_idx` (`int64`), `kernel_ms` (`float64`). (`20` repeats per chunk/arm). Actual GPU measurements.
- **`colab_host_overhead.csv` (1 file, 40 rows, 0 nulls):**
  - *Columns:* `chunk_id` (`int64`), `feat_extract_ms_colab` (`float64`), `select_ms_colab` (`float64`), `update_ms_colab` (`float64`), `total_decision_ms_colab` (`float64`).
  - *Medians excl. `chunk_id=0` warm-up:* `0.5136 ms` feature extract, `0.1759 ms` select, `0.0601 ms` update, `0.7488 ms` total. Actual Colab Xeon CPU measurements.

### 2.2 Processed Validation & F2 Replay (`experiments/results/processed/`)
- **`dataset_validation.csv` (4 rows, 0 nulls) & `chunk_validation.csv` (40 rows, 0 nulls):** Phase-2 dataset/chunk entropy, collision probability, max-bin share, and `jsd_prev` (`uniform`, `moderate_skew`, `extreme_skew`, `dynamic_skew`; `10` chunks each).
- **`replay_seed1_tuning_params.csv` (3 rows, 0 nulls):** Frozen `seed=1` thresholds (`jsd_threshold`, `jsd_thresholds_by_bins`, `rule_bins_cutoff`, `rule_coll_cutoff`, `linucb_alpha`, `alpha_boost_factor`, `alpha_boost_chunks`, `decay_gamma`, `decay_cooldown_chunks`, `sched_delays_by_construction`, `sched_false_positives`).
- **`replay_main_results.csv` (132 rows, 0 nulls):** Replay-derived controller aggregates across `settings` (`bins_256_at_2p20`, `bins_12288_at_2p20`, `pooled_all_bins_at_2p20`), `timing_mode` (`repeat_sampled`, `median_only`), `eval_scope` (`kernel_only`, `e2e_with_colab_cpu`), and `11` controllers, with `cum_time_ms_*`, `regret_vs_oracle_*`, `regret_vs_best_fixed_*`, `accuracy_pct_*` (95% bootstrap CIs).
- **`replay_ablations.csv` (36 rows, 0 nulls):** F2 preliminary ablation summary (same schema family).
- **`replay_sensitivity.csv` (42 rows, 0 nulls):** `sensitivity_pooled_ordering` (`pooled_reversed_bins`, `pooled_random_blocks_seed10/20/30`) & `sensitivity_per_workload_fresh_state` (`sample_once`, `rule_based`, `driftaware_full_curr`).

### 2.3 F3 Seed-2 Ablations (`experiments/results/f3_ablation_seed2/`)
- **`ablation_seed2.csv` (570 rows, 0 nulls):** Per-run replay records (`3` settings × `2` scopes × `95` runs).
- **`ablation_summary.csv` (24 rows, 0 nulls):** Aggregated means + 95% bootstrap CIs (`n_runs=30` shared `seed=2` runs for LinUCB variants; `n_runs=5` for `no_linucb`) + `strategy_switches_mean`, `drift_events_mean`.
- **`ablation_hooks_split.csv` (24 rows, 0 nulls):** Isolates `enable_alpha_boost` vs. `enable_decay` (`full_driftaware`, `no_alpha_boost`, `no_decay`, `no_hooks`).
- **`f3_ci_comparisons.csv` (36 rows, 0 nulls):** Marginal CI overlap flags (descriptive only; paired CIs documented in `F3_FINAL_VALIDATION_REPORT.md`).
- **`exploratory_frozen_seed1_linucb.csv` (6 rows, 0 nulls):** Post-hoc exploratory variant.

### 2.4 Phase-2 Raw Datasets (`datasets/`)
- `datasets/{pattern}/{pattern}.csv` (100,000 rows each) & `datasets/sample/{pattern}_sample.csv` (200 rows each): `chunk_id` (`int64`), `value` (`int64`).

---

## 3. Visualization Feasibility Matrix

Classification legend:
- **1 — Directly supported by existing measurements**
- **2 — Derivable from existing measurements or replay results**
- **3 — Requires a new experiment or profiler trace (e.g., Nsight)**
- **4 — Must be presented as an explicitly labelled conceptual illustration**

| Category | Visualization | Class | Exact Source / Justification |
|---|---|---:|---|
| **A. Workload Distributions** | Baseline vs. current chunk histograms (`uniform`, `moderate_skew`, `extreme_skew`, `dynamic_skew`) | **2** | Derivable by binning `datasets/{pattern}/{pattern}.csv` (`chunk_id`, `value`) via read-only export (or `datasets/sample/`). |
| | `scheduled_dynamic` & `rotating_dynamic` chunk feature trajectories | **1** | Directly in `raw/gpu_timings_*.csv` (`collision_prob`, `norm_entropy`, `max_bin_share`, `jsd_prev` across `chunk_id 0..39`). |
| **B. Drift Detection** | JSD score timeline (`jsd_prev`) & frozen seed-1 thresholds | **1** | Directly in `raw/gpu_timings_*.csv` (`jsd_prev`) + `replay_seed1_tuning_params.csv` (`jsd_thresholds_by_bins`). |
| | Detected drift events & `scheduled_dynamic` detection delay | **1 / 2** | Event counts in `ablation_summary.csv`; per-chunk flags derivable from `jsd_prev > threshold`; `sched_delays_by_construction = [0,0,0]` in `replay_seed1_tuning_params.csv` (note: delay `0` is by construction). |
| **C. Adaptive Controller** | Fixed-strategy & rule-based vs. LinUCB cumulative time & accuracy | **1** | Directly in `replay_main_results.csv` and `ablation_summary.csv`. |
| | Per-chunk LinUCB & rule-based arm-selection timeline | **2** | Not saved per-chunk in F2/F3 CSVs; deterministically reconstructible via `src/adaptive_controller.py` on `raw/gpu_timings_*.csv` + `replay_seed1_tuning_params.csv` (must be labeled as **Reconstructed Deterministic Replay**). |
| | Strategy switches & adaptation counts | **1** | Directly in `ablation_summary.csv` & `ablation_hooks_split.csv` (`strategy_switches_mean`). |
| **D. GPU Execution** | Per-chunk kernel & GPU E2E execution timeline across arms | **1** | Directly in `raw/gpu_timings_*.csv` (`kernel_ms_median`, `kernel_ms_iqr`, `e2e_ms_median`). |
| | CPU decision vs. GPU kernel execution breakdown | **1** | Directly in `raw/colab_host_overhead.csv` + `raw/gpu_timings_*.csv`. |
| | Multi-stream CUDA execution / Nsight timeline, SM occupancy, memory bandwidth, GPU utilization | **3 / 4** | **Not measured** in existing experiments. Must **never** be fabricated as profiler data; if shown for architecture explanation, present strictly as a **4 — Conceptual Architecture Diagram** with zero fabricated hardware metrics. |
| **E. Performance** | Kernel-only vs. end-to-end time, cumulative regret, controller overhead, bin-count crossover | **1** | Directly in `raw/gpu_timings_*.csv`, `colab_host_overhead.csv`, and `replay_main_results.csv`. |
| | Effective chunk throughput (M elements/s) | **2** | Derivable from `n_elements / (time_ms * 1e-3)` using `raw/gpu_timings_*.csv` (`n_elements = 2^18, 2^20, 2^22`). |
| **F. Research Analysis** | F3 ablations, hook splits, paired 95% bootstrap CIs, F2 order sensitivity, caveats | **1 / 2** | Directly in `ablation_summary.csv`, `ablation_hooks_split.csv`, `replay_sensitivity.csv`, and `F3_FINAL_VALIDATION_REPORT.md` (paired CIs). |

---

## 4. Recommended Frontend Architecture

The requested stack (**React + TypeScript + Vite + Tailwind CSS + Recharts + Lucide React + Framer Motion**) is well-suited for this repository:
- **Node.js `v24.15.0` and npm `11.12.1`** are already installed locally.
- **Adjustment for high-bin histograms:** Recharts renders SVG DOM nodes, which is ideal for `<= 256` bars/points (`256`-bin histograms, `40–200` chunk timelines, bar/scatter plots). For `4,096–12,288` bin distributions (if displayed), downsample into `64–128` visual buckets or render via a lightweight HTML5 `<canvas>` component so the browser stays 60 fps.
- **No backend framework needed:** Because all F1–F6 datasets are static, verified CSVs, a **read-only Python export script** converting CSVs into typed static JSON files under `frontend/src/data/` gives instant zero-latency loading, deterministic reproducibility, and easy static hosting. *(Optional future extension: a separate read-only FastAPI wrapper around `src/data_generator.py` only if live on-demand synthetic dataset generation like `app/phase2_dashboard.py` is later requested.)*

---

## 5. Proposed Directory Structure

```text
DriftAware-GPU/
├── ... (all existing research files untouched)
├── scripts/
│   └── export_frontend_data.py        # Read-only CSV/JSON -> frontend/src/data/ exporter
└── frontend/
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts
    ├── tailwind.config.js
    └── src/
        ├── main.tsx
        ├── App.tsx
        ├── types/                     # TypeScript interfaces for raw, replay, F3, sensitivity, trace data
        ├── data/                      # Generated read-only JSON bundles (manifest, timings, replay, f3, histograms, traces)
        ├── services/                  # Typed data loaders & client-side selectors/filters
        ├── hooks/                     # useExperimentFilter, useChartTheme, useReplaySlice
        ├── utils/                     # Formatting (ms, %, CI bounds), provenance badges, paired-CI helpers
        ├── layouts/                   # DashboardLayout (dark navy/charcoal shell, collapsible sidebar, top provenance bar)
        ├── components/                # MetricCard, ProvenanceBadge, FilterBar, CaveatBanner, DataTable
        ├── charts/                    # Recharts wrappers (TimeVsBins, RegretBarCI, JsdTimeline, ArmTimeline, CrossoverScatter, HistogramCompare)
        └── pages/                     # 8 route pages (Overview .. ResearchInsights)
```

---

## 6. Page-by-Page UI Specifications

| Page | Purpose | Data Required | Key Components & Charts | Filters / Interactions | Source Files |
|---|---|---|---|---|---|
| **1. Overview** | Executive summary of DriftAware-GPU, Tesla T4 hardware baseline, and headline findings | `ablation_configuration.json`, `replay_main_results.csv`, `ablation_summary.csv` | KPI `MetricCard`s (T4 GPU, 7,200 timing rows, 100% correctness, `rule_based` vs `driftaware_full` vs `best_fixed`), scope comparison chart (`kernel_only` vs `e2e_with_colab_cpu`), `CaveatBanner` | Setting (`256`, `12,288`, `pooled`), Scope (`kernel_only`, `e2e_with_colab_cpu`) | `src/config.py`, `F6_FINAL_ANALYSIS_REPORT.md` |
| **2. Workload Monitor** | Compare baseline vs. current histograms and skew metrics across workloads | `datasets/{pattern}/{pattern}.csv` (binned), `raw/gpu_timings_*.csv` | Side-by-side Baseline vs. Current Histogram (inspired by reference), Entropy/Collision/Max-Bin-Share timeline | Workload (`uniform`, `moderate_skew`, `extreme_skew`, `scheduled_dynamic`, `rotating_dynamic`), Chunk slider (`0..39`), Seed (`1`/`2`) | `app/phase2_dashboard.py`, `src/data_generator.py`, `src/validate_data.py` |
| **3. Drift Detection** | Visualize `jsd_prev` trajectories against seed-1 calibrated thresholds | `raw/gpu_timings_*.csv`, `replay_seed1_tuning_params.csv` | `JsdTimeline` with threshold dashed lines & phase boundary markers (`10, 20, 30`), Drift Event Table (`42` vs `168` events, `rotating_dynamic` over-triggering note) | `num_bins` (`256`, `4096`, `8192`, `12288`), Workload (`scheduled_dynamic`, `rotating_dynamic`), Seed | `src/drift_detector.py`, `src/feature_extractor.py` |
| **4. Adaptive Controller** | Inspect LinUCB, `rule_based`, `sample_once`, and strategy-selection timelines | `replay_main_results.csv`, reconstructed deterministic per-chunk trace (`median_only`) | `ArmTimeline` (Oracle vs. Rule-Based vs. DriftAware Full with explicit **Reconstructed Replay** badge), Strategy Switch & Accuracy cards | Setting, Timing mode, Controller selector | `src/linucb.py`, `src/adaptive_controller.py` |
| **5. GPU Execution** | Compare measured kernel vs. GPU E2E vs. Xeon CPU decision overhead | `raw/gpu_timings_*.csv`, `raw/gpu_repeats_*.csv`, `colab_host_overhead.csv` | Measured Per-Chunk Kernel Execution Timeline (`Arm 0/1/2` + IQR), CPU-vs-GPU Overhead Breakdown (`0.514 + 0.176 + 0.060 = 0.749 ms`), **Conceptual** Execution Pipeline Diagram (explicitly non-Nsight) | `num_bins`, `n_elements` (`2^18, 2^20, 2^22`), Workload | `src/cuda/*.cu`, `src/cuda_harness.py` |
| **6. Performance Lab** | Deep dive into throughput, regret, amortization (`N=5, 10`), and bin-count crossover | `raw/gpu_timings_*.csv`, `replay_main_results.csv` | `TimeVsBins` (log scale), `CrossoverScatter` (`Arm 1 - Arm 0` vs `collision_prob`), `RegretBarCI`, Derived Throughput (`M elem/s`) | Scope (`kernel_only`, `e2e_with_colab_cpu`), `num_bins`, Amortization (`N=1, 5, 10`) | `experiments/run_replay.py` |
| **7. Experiment Comparison** | F3 controlled ablations, hook-split analysis, and F2 workload-order sensitivity | `ablation_summary.csv`, `ablation_hooks_split.csv`, `replay_sensitivity.csv`, paired CIs from `F3_FINAL_VALIDATION_REPORT.md` | Ablation Bar Chart with 95% CIs, Paired Difference Table (30 shared `seed=2` runs), `OrderSensitivityChart` (`sample_once` `+0.60` to `+364.48 ms`) | Setting, Scope, Comparison mode (Ablation / Hook-Split / Ordering) | `experiments/run_f3_ablation.py`, `experiments/run_f3_followup.py` |
| **8. Research Insights** | Synthesize supported claims, negative E2E finding, threats to validity, and future work | `F4_CONTROLLER_VALIDATION_REPORT.md`, `F6_FINAL_ANALYSIS_REPORT.md`, `F6_FINAL_QUALITY_AUDIT.md` | Structured Claims Matrix (Supported vs. Requires Further Experiments), Limitations Checklist (Single T4, shared `seed=2`, F4 `PARTIAL` gap) | Filter by Claim Status / Validation Stage | `F3_FINAL_VALIDATION_REPORT.md`, `F6_FINAL_ANALYSIS_REPORT.md` |

---

## 7. Data Integration Strategy

1. Create a standalone, read-only exporter `scripts/export_frontend_data.py` that reads from `experiments/results/raw/`, `experiments/results/processed/`, `experiments/results/f3_ablation_seed2/`, and `datasets/` without writing back to any existing folder.
2. Output compact, schema-validated JSON bundles into `frontend/src/data/`:
   - `manifest.json` (generation timestamp, source file checksums/counts, hardware metadata)
   - `raw_timings_summary.json` (7,200 rows or pre-indexed by `(seed, n_elements, num_bins, workload)`)
   - `host_overhead.json` (40 rows from `colab_host_overhead.csv` + steady-state medians)
   - `replay_results.json` (`replay_main_results.csv`, `replay_sensitivity.csv`, `replay_seed1_tuning_params.csv`)
   - `f3_ablations.json` (`ablation_summary.csv`, `ablation_hooks_split.csv`, `exploratory_frozen_seed1_linucb.csv`, paired CI table)
   - `reconstructed_timelines.json` (deterministic `median_only` fresh-state per-chunk arm trace for `scheduled_dynamic` at `12,288` bins, explicitly tagged `provenance: "reconstructed_deterministic_replay"`)
   - `histograms_phase2.json` (binned 64-bin/256-bin distributions from `datasets/` for Baseline vs. Current comparison)
3. Every JSON record group includes a `provenance` tag (`measured_gpu`, `measured_cpu`, `replay_derived`, `reconstructed_replay`, `derived_metric`) rendered by `<ProvenanceBadge />`.

---

## 8. Dependency & Installation Recommendations

```powershell
# Inside DriftAware-GPU/frontend (Phase 1)
npm create vite@latest frontend -- --template react-ts
cd frontend
npm install recharts lucide-react framer-motion
npm install -D tailwindcss @tailwindcss/vite
```
- **Visual Design Tokens:** Dark charcoal/navy canvas (`#0B1120` / `#111827`), elevated card surfaces (`#1E293B` with `1px solid #334155`), primary blue/cyan accents (`#38BDF8`, `#3B82F6`), semantic status colors (`#10B981` emerald for `rule_based`/optimal, `#F59E0B` amber for warnings/drift, `#EF4444` red for regressions/high skew), `JetBrains Mono` / monospace for numeric metrics and CI bounds.

---

## 9. Implementation Phases & Milestones

- **Phase 1 — Data Exporter & Project Scaffold:** Implement `scripts/export_frontend_data.py`, verify JSON schemas against CSVs, scaffold `frontend/` with Vite + Tailwind + layout shell + `ProvenanceBadge`.
- **Phase 2 — Core Telemetry Pages (Overview, Workload Monitor, Drift Detection):** Build histogram comparison, JSD timeline with thresholds, and KPI cards.
- **Phase 3 — Controller & Execution Pages (Adaptive Controller, GPU Execution):** Build reconstructed arm timeline, raw kernel/E2E comparisons, CPU overhead breakdown, and conceptual pipeline diagram.
- **Phase 4 — Lab & Research Pages (Performance Lab, Experiment Comparison, Research Insights):** Build log-scale bin sweep, crossover scatter, F3 paired-CI ablation views, order sensitivity, and claims/limitations matrix.
- **Phase 5 — Polish & Verification:** Responsive layout audit, provenance label verification, `npm run build` check, and cross-check of all displayed numbers against F6 reports.

---

## 10. Risks, Limitations & Scientific-Integrity Safeguards

1. **No Fabricated Profiler Metrics:** The UI must **never** display invented SM occupancy, memory bandwidth (GB/s), warp stall reasons, GPU utilization %, or Nsight multi-stream kernel launch timelines.
2. **Mandatory Provenance Badges:** Every chart card displays its data class (`Measured Tesla T4`, `Measured Colab CPU`, `Replay-Derived`, `Reconstructed Replay`, or `Conceptual`).
3. **Kernel-Only vs. End-to-End Separation:** UI toggles must never mix `kernel_only` and `e2e_with_colab_cpu` values on the same axis without explicit grouping, and must highlight the negative E2E finding (`0.749 ms/chunk` host overhead > `0.019 ms/chunk` GPU gain).
4. **Statistical & Scope Caveats:** F3 charts must note `30 shared seed=2 runs (not 30 independent seeds)` and avoid treating overlapping marginal CIs as formal significance tests; `sample_once` pooled results must surface its `+0.60 ms` to `+364.48 ms` block-ordering sensitivity; `rule_based` superiority in `kernel_only` must be shown prominently.
5. **Read-Only Isolation:** `frontend/` and `scripts/export_frontend_data.py` must never write to `src/`, `experiments/results/raw/`, `experiments/results/processed/`, or `experiments/results/f3_ablation_seed2/`.
