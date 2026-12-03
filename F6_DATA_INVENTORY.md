# F6 — Data Inventory

> **Scope:** Exact schema, row counts, missing-value audit, and experiment settings across `experiments/results/raw/`, `experiments/results/processed/`, `experiments/results/f3_ablation_seed2/`, and existing reports/plots. Verified directly from disk; zero missing values (`NaN`/`null`) were found in any CSV.

---

## 1. Raw GPU Benchmark Data (`experiments/results/raw/`)

All **121 files** are tracked in git (`git ls-files experiments/results/raw` = `121`) and contain **0 missing values**.

| Group | File Count | Total Rows | Missing Values | Key Columns & Dtypes |
|---|---:|---:|---:|---|
| `gpu_timings_*.csv` | 60 | 7,200 | 0 | `workload` (`str`), `seed` (`int64`), `chunk_id` (`int64`), `arm` (`int64`), `kernel_ms_median` (`float64`), `kernel_ms_iqr` (`float64`), `e2e_ms_median` (`float64`), `correct` (`bool`), `n_elements` (`int64`), `num_bins` (`int64`), `dtype` (`str`), `gpu_name` (`str`), `driver` (`str`), `cuda_version` (`float64`), `block_size` (`int64`), `grid_size` (`int64`), `repeats` (`int64`), `collision_prob` (`float64`), `norm_entropy` (`float64`), `max_bin_share` (`float64`), `jsd_prev` (`float64`), `feat_extract_ms_colab` (`float64`) |
| `gpu_repeats_*.csv` | 60 | 144,000 | 0 | `workload` (`str`), `seed` (`int64`), `chunk_id` (`int64`), `arm` (`int64`), `repeat_idx` (`int64`), `kernel_ms` (`float64`) |
| `colab_host_overhead.csv` | 1 | 40 | 0 | `chunk_id` (`int64`), `feat_extract_ms_colab` (`float64`), `select_ms_colab` (`float64`), `update_ms_colab` (`float64`), `total_decision_ms_colab` (`float64`) |

**Verified Raw Experiment Settings (from `gpu_timings_*.csv`):**
- **Hardware / Driver:** `Tesla T4`, NVIDIA Driver `580.82.07`, CUDA `13.0`, `block_size = 256`, `dtype = int32`, `repeats = 20` per `(workload, seed, chunk_id, arm)`.
- **Seeds:** `[1, 2]` (`3,600` rows per seed; `100%` have `correct == True`).
- **Workloads (5):** `uniform`, `moderate_skew`, `extreme_skew`, `scheduled_dynamic`, `rotating_dynamic` (`40` chunks per workload, `chunk_id` `0..39`).
- **Arms (3):** `0` (`global_atomic`), `1` (`shared_histogram`), `2` (`privatized_histogram`).
- **Sizes & Bin Counts:**
  - `n_elements = 262,144` (`2^18`) at `num_bins = 256`
  - `n_elements = 1,048,576` (`2^20`) at `num_bins` in `{256, 4096, 8192, 12288}`
  - `n_elements = 4,194,304` (`2^22`) at `num_bins = 256`
- **Colab Host Overhead (`colab_host_overhead.csv`, 40 chunks):**
  - Chunk `0` is a cold-start outlier (`select_ms_colab = 4.1927 ms`, `total_decision_ms_colab = 4.9872 ms`).
  - Steady-state medians excluding `chunk_id == 0` (from `ablation_configuration.json`): `feat_extract_ms_colab = 0.5136 ms`, `select_ms_colab = 0.1759 ms`, `update_ms_colab = 0.0601 ms`, `total_decision_ms_colab = 0.7488 ms`.

---

## 2. Processed Results (`experiments/results/processed/`)

| File | Rows | Cols | Nulls | Description & Column Schema |
|---|---:|---:|---:|---|
| `dataset_validation.csv` | 4 | 10 | 0 | Phase 2 validation summary (`dataset` `str`, `n_rows` `int64`, `chunks` `int64`, `max_bin_share`, `top3_share`, `shannon_entropy`, `normalized_entropy`, `collision_prob`, `mean_consecutive_jsd`, `max_consecutive_jsd` `float64`) |
| `chunk_validation.csv` | 40 | 10 | 0 | Phase 2 per-chunk validation (`dataset` `str`, `chunk_id`, `n_rows`, `dominant_bin` `int64`, `max_bin_share`, `top3_share`, `shannon_entropy`, `normalized_entropy`, `collision_prob`, `jsd_prev` `float64`) |
| `replay_seed1_tuning_params.csv` | 3 | 17 | 0 | Frozen seed-1 hyperparameters (`setting`, `jsd_thresholds_by_bins`, `sched_delays_by_construction` `str`; `tuned_on_seed`, `evaluated_on_seed`, `sample_once_k`, `rule_bins_cutoff`, `rule_high_bins_low_coll_arm`, `rule_default_arm`, `alpha_boost_chunks`, `decay_cooldown_chunks`, `sched_false_positives` `int64`; `jsd_threshold`, `rule_coll_cutoff`, `linucb_alpha`, `alpha_boost_factor`, `decay_gamma` `float64`) |
| `replay_main_results.csv` | 132 | 22 | 0 | F2 main replay results across 3 settings, `overall`/`per_workload` splits, `median_only`/`repeat_sampled`, `kernel_only`/`e2e_with_colab_cpu` (`beats_best_fixed` `bool`; `n_runs`, `best_fixed_arm` `int64`; `cum_time_ms_*`, `regret_vs_oracle_*`, `regret_vs_best_fixed_*`, `accuracy_pct_*`, `oracle_total_ms`, `best_fixed_total_ms` `float64`) |
| `replay_ablations.csv` | 36 | 21 | 0 | F2 preliminary ablation summary (same numeric schema as `replay_main_results.csv` minus `beats_best_fixed`, with `ablation` `str`) |
| `replay_sensitivity.csv` | 42 | 9 | 0 | F2 workload-order & fresh-state sensitivity (`analysis`, `label`, `setting`, `workload`, `controller` `str`; `cum_time_ms_mean`, `regret_vs_best_fixed_ms_mean`, `best_fixed_total_ms`, `accuracy_pct_mean` `float64`) |
| `replay_first_run_log.txt` | — | — | — | Preserved stdout log from initial F2 replay run |

---

## 3. F3 Seed-2 Ablation Results (`experiments/results/f3_ablation_seed2/`)

| File | Rows | Cols | Nulls | Description & Column Schema |
|---|---:|---:|---:|---|
| `ablation_seed2.csv` | 570 | 16 | 0 | Per-run F3 results (`3` settings × `2` scopes × `[3×30 + 1×5 = 95]` runs = `570`; `seed`, `replay_seed`, `best_fixed_arm`, `strategy_switches`, `drift_events` `int64`; `all_histograms_correct` `bool`; `cum_time_ms`, `best_fixed_ms`, `regret_vs_best_fixed_ms`, `accuracy_pct`, `controller_overhead_ms` `float64`; `setting`, `eval_scope`, `variant`, `tie_break_order`, `sched_delay_by_construction` `str`) |
| `ablation_summary.csv` | 24 | 23 | 0 | Aggregated means & 95% percentile bootstrap CIs (`n_runs=30` for LinUCB variants, `n_runs=5` for `no_linucb`; adds `split`, `*_ci95_low`, `*_ci95_high`, `strategy_switches_mean`, `drift_events_mean` `float64`) |
| `ablation_hooks_split.csv` | 24 | 19 | 0 | Hook-split ablation isolating `enable_alpha_boost` (`bool`) vs `enable_decay` (`bool`) across `full_driftaware`, `no_alpha_boost`, `no_decay`, `no_hooks` |
| `exploratory_frozen_seed1_linucb.csv` | 6 | 18 | 0 | Post-hoc exploratory variant: LinUCB trained on seed 1 and frozen on seed 2 |
| `f3_ci_comparisons.csv` | 36 | 12 | 0 | Pairwise marginal 95% CI overlap indicators (`time_ci_overlap`, `acc_ci_overlap` `bool`) |
| `ablation_configuration.json` | — | — | — | Exact run config (`seed=2`, `tuned_on_seed=1`, `replay_seeds=[0..4]`, 6 `tie_break_orders`, overhead medians, `elapsed_sec=39.851`) |
| `ablation_execution_log.txt` | — | — | — | F3 execution log |

---

## 4. Existing Reports & Figures

- **Existing Reports:**
  - `experiments/results/f3_ablation_seed2/F3_ABLATION_REPORT.md`
  - `experiments/results/f3_ablation_seed2/F3_FOLLOWUP_REPORT.md`
  - `experiments/results/f3_ablation_seed2/F3_FINAL_VALIDATION_REPORT.md`
  - `F4_CONTROLLER_VALIDATION_REPORT.md`
  - `F5_REPRODUCIBILITY_REPORT.md`
- **Existing Figures:**
  - Phase 2 (`experiments/plots/`): `01_value_histograms_2x2.png`, `02_entropy_collision_comparison.png`, `03_dynamic_skew_heatmap.png`, `04_consecutive_chunk_jsd.png`, `05_synthetic_linucb_regret.png`
  - F3 (`experiments/results/f3_ablation_seed2/plots/`): `01_f3_cum_time_comparison.png`, `02_f3_regret_vs_best_fixed.png`, `03_f3_accuracy_and_switches.png`

---

## 5. Data Support for Requested F6 Figures (1–11)

| # | Requested Figure | Data Source | Supported? | Notes |
|---:|---|---|---:|---|
| 1 | Strategy execution time vs. number of bins | `raw/gpu_timings_*.csv` (`seed=2`, `n_elements=2^20`) | **Yes** | `num_bins` in `{256, 4096, 8192, 12288}` |
| 2 | Kernel-only performance comparison across strategies | `raw/gpu_timings_*.csv` (`seed=2`, `n_elements=2^20`) | **Yes** | Per-workload & per-bin `kernel_ms_median` |
| 3 | End-to-end performance comparison | `raw/gpu_timings_*.csv` + `processed/replay_main_results.csv` | **Yes** | Both raw GPU `e2e_ms_median` and controller `e2e_with_colab_cpu` |
| 4 | Cumulative execution time across controllers | `processed/replay_main_results.csv` | **Yes** | `repeat_sampled`, `kernel_only` & `e2e_with_colab_cpu` with 95% CIs |
| 5 | Per-chunk arm/strategy selection timeline with phase boundaries | Reconstructed deterministically via `src/adaptive_controller.py` on `raw/gpu_timings_*seed2*.csv` + `replay_seed1_tuning_params.csv` (no per-chunk trace CSV was saved by F2/F3) | **Yes (deterministic replay)** | Clearly labeled as a deterministic replay reconstruction (`median_only` / `kernel_medians`, fresh 40-chunk controller state, tie-break order `(0,1,2)`) on `seed=2` `scheduled_dynamic` at `12,288` bins with frozen `seed=1` parameters (not the carried-over state from chunks 120–159 of the 200-chunk stream) |
| 6 | Cumulative regret comparison | `processed/replay_main_results.csv` (`regret_vs_best_fixed_ms_mean` & `regret_vs_oracle_ms_mean`) | **Yes** | With 95% CIs |
| 7 | Drift score / JSD timeline with detection threshold | `raw/gpu_timings_*seed2*.csv` (`jsd_prev`) + `replay_seed1_tuning_params.csv` (`jsd_thresholds_by_bins`) | **Yes** | Actual per-chunk `jsd_prev` on `scheduled_dynamic` & `rotating_dynamic` |
| 8 | Controller decision & adaptation overhead breakdown | `raw/colab_host_overhead.csv` + `ablation_configuration.json` + `ablation_summary.csv` | **Yes** | `feat_extract`, `select`, `update` vs. GPU kernel margin |
| 9 | F3 ablation comparison with confidence intervals | `f3_ablation_seed2/ablation_summary.csv` + `ablation_hooks_split.csv` | **Yes** | With explicit note that CIs reflect 30 shared `seed=2` runs, not 30 independent seeds |
| 10 | Sensitivity to workload ordering | `processed/replay_sensitivity.csv` | **Yes** | `default`, `reversed`, `random_10/20/30` showing `sample_once` fragility |
| 11 | Strategy crossover analysis across bin counts | `raw/gpu_timings_*.csv` (`seed=2`, `n_elements=2^20`) | **Yes** | Shows Arm 1 -> Arm 0 crossover at `12,288` bins on `uniform` |
