# PHASE 7.1 — DriftAware-GPU vs. Rule-Based Controller Verification Audit

> **Audit Scope & Strict Preservation:** This is a **read-only audit** of existing code, experimental data, and reports in `DriftAware-GPU/`. Zero source files, historical F1–F6 CSVs, tuned parameters, or existing figures were modified, overwritten, or regenerated, and no new benchmarks were executed.

---

## 1. Executive Summary

Across all verifiable experimental data in `DriftAware-GPU`, **the full `DriftAware` controller (`6D DisjointLinUCB + JSD drift hooks`) does NOT outperform the `rule_based` selector (`num_bins` + `collision_prob` thresholds)**—instead, **`Rule-based wins` decisively** on kernel execution time, end-to-end (`e2e_with_host_cpu` / `e2e_with_colab_cpu`) execution time, derived throughput, cumulative regret, arm-selection accuracy, switching stability, and per-chunk CPU decision overhead:

- **Kernel-Only (`seed=2`, Tesla T4 trace replay, `N = 2^20`):**
  - `rule_based` beats `best_fixed` (`static_1`) at `12,288` bins (`34.1751 ms` vs `37.9093 ms`, **`-3.7342 ms` regret**, `97.9%` accuracy) and in pooled streams (`73.2944 ms` vs `76.9795 ms`, **`-3.6851 ms` regret**, `99.45%` accuracy), and ties `static_1` / `oracle_hindsight` (`8.8625 ms`, `100.0%` accuracy) at `256` bins.
  - `full_driftaware` (`driftaware_full_curr`) **fails to beat either `rule_based` or `static_1`** in every setting: `14.3662 ms` (`+5.5037 ms` vs `rule_based`, `69.47%` acc) at `256` bins, `41.0998 ms` (`+6.9247 ms` vs `rule_based`, `62.13%` acc) at `12,288` bins, and `86.2641 ms` (`+12.9697 ms` vs `rule_based`, `78.06%` acc) pooled. All paired 95% CIs exclude `0`.
- **End-to-End with Host CPU (`e2e_with_colab_cpu` and `e2e_with_host_cpu`):**
  - On baseline Colab CPU medians, `rule_based` outperforms `full_driftaware` by **`-52.6435 ms`** (`256` bins), **`-53.4010 ms`** (`12,288` bins), and **`-200.8777 ms`** (`pooled`), with `0/30` wins for `full_driftaware`.
  - Under Phase 6 optimizations (`phase6_replay_comparison.csv`), `opt_rule_fast` beats `opt_combined_exact` across every setting (`268.86 vs 308.64 ms` at `256` bins; `309.98 vs 450.83 ms` at `12,288` bins; `1137.68 vs 1481.31 ms` pooled) and also beats gated `opt_combined_gated_k4` at `12,288` bins (`309.98 vs 328.72 ms`) and pooled (`1137.68 vs 1155.83 ms`), while matching it within `0.95 ms` (`268.86 vs 267.91 ms`) at `256` bins with `100.0%` vs `75.2%` accuracy.
- **Independent Multi-Seed CPU Microbenchmarks (`seeds 2..6` × `5` workloads = `25` independent streams):**
  - Comparing full per-chunk decision paths, `baseline_rule_based` beats `baseline_driftaware` in **`25/25`** streams across `2^18` and all `2^20` bin sweeps (`24/25` at `2^22`), and `opt_rule_fast` beats `opt_combined_exact` in **`25/25`** streams across all 6 `(N, num_bins)` configurations (`1.870x–4.469x` faster).
  - The only case where a `DriftAware` variant runs faster on CPU alone is `opt_combined_gated` (`Decision Reuse k=4`, `78.95%` skip rate) vs un-gated `opt_rule_fast` (`0%` low-bins bypass due to `cutoff=256`) at `256–8,192` bins (`-0.2787 ms` at `N=2^20, B=256`), which **fails to translate into GPU/E2E superiority** because skipping re-evaluation inflates kernel regret by `+21.38 ms` (`256` bins) to `+39.05 ms` (`pooled` vs `opt_rule_fast`).
- **Shared End-to-End Bottleneck vs. `static_1`:** Despite `rule_based` winning head-to-head against `DriftAware`, **neither controller beats `static_1` end-to-end at `N = 2^20`**, because Python host feature extraction (`0.30–0.36 ms/chunk` even in `opt_rule_fast`) still exceeds the `~0.0188 ms/chunk` GPU kernel savings.

---

## 2. Data Inventory and Provenance

Every number in this audit belongs strictly to one of the four provenance categories below; incompatible hardware scopes are never pooled:

| Provenance Category | Dataset / Artifact | Hardware & Scope | Independent Units / Structure |
|---|---|---|---|
| **Measured GPU Kernel & GPU E2E** | [gpu_timings_*.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/raw), `gpu_repeats_*.csv` (`120` files, `7,200` timing rows, `144,000` repeats, `100%` `correct==True`) | Google Colab **Tesla T4** (Driver `580.82.07`, CUDA `13.0`, `block_size=256`, `int32`) | `2` independent seeds (`1` tune, `2` test) × `5` workloads × `40` chunks × `3` arms (`20` repeats/arm); `N ∈ {2^18, 2^20, 2^22}`, `bins ∈ {256, 4096, 8192, 12288}` |
| **Measured Colab Host CPU** | [colab_host_overhead.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/raw/colab_host_overhead.csv) (`40` chunks) & `feat_extract_ms_colab` in `gpu_timings_*.csv` | Google Colab Intel Xeon `2.00 GHz` CPU | Chunk `0` warm-up outlier (`4.9872 ms`) dropped; steady-state medians (`chunks 1..39` at `256` bins): `feat=0.5136 ms`, `select=0.1759 ms`, `update=0.0601 ms`, `total=0.7488 ms` (`gpu_timings` shows `feat_extract_ms_colab` scales from `0.599 ms` @ `256` bins to `1.441 ms` @ `12,288` bins) |
| **Measured Local CPU Microbenchmarks** | [cpu_microbenchmark_raw.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/phase6_optimized/cpu_microbenchmark_raw.csv), [cpu_microbenchmark_summary.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/phase6_optimized/cpu_microbenchmark_summary.csv), [cpu_microbenchmark_paired.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/phase6_optimized/cpu_microbenchmark_paired.csv) | Local Windows 11 Intel CPU (`Intel64 Family 6 Model 140 Stepping 1`), Python `3.14.4` ([phase6_run_metadata.json](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/phase6_optimized/phase6_run_metadata.json)) | **`25` genuinely independent streams** (`5` independent seeds `2..6` × `5` workloads) × `20` chunks (`chunk 0` excluded from steady-state means/medians) across `8` variants & `6` `(N, bins)` pairs |
| **Replay-Derived (F2, F3, Phase 6)** | [replay_main_results.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/processed/replay_main_results.csv), [replay_ablations.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/processed/replay_ablations.csv), [replay_sensitivity.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/processed/replay_sensitivity.csv), [ablation_seed2.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/f3_ablation_seed2/ablation_seed2.csv), [ablation_summary.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/f3_ablation_seed2/ablation_summary.csv), [phase6_replay_comparison.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/phase6_optimized/phase6_replay_comparison.csv) | Trace-driven simulation on **single test seed (`seed=2`)** (`N = 2^20`), excluding real CUDA switching penalties | F2/F3: `5` repeat-sampling seeds × `6` tie-break orders (`n=30` for LinUCB, `n=5` for deterministic `rule_based`) on the **same `seed=2` stream**. Phase 6 replay: `5` repeat-sampling seeds with `tie_break_order=(0,1,2)` (`n=5`); E2E splits provenance between `replay_derived_plus_colab_cpu` (`baseline_*`) and `replay_derived_plus_local_cpu` (`opt_*`) |
| **Reconstructed Timelines (F6 Fig. 5)** | Generated in memory from `seed=2` `scheduled_dynamic` @ `12,288` bins ([F6_DATA_INVENTORY.md](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/F6_DATA_INVENTORY.md), [F6_FINAL_ANALYSIS_REPORT.md](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/F6_FINAL_ANALYSIS_REPORT.md)) | Deterministic `median_only` replay with fresh 40-chunk state and `tie_break_order=(0,1,2)` | Diagnostic illustration only (not a saved runtime trace) |
| **Live Optimized CUDA E2E** | **Missing (`live_gpu_executed: false`)** | Not executed (`nvidia-smi` / `nvcc` unavailable locally) | Pending execution on Google Colab Tesla T4 |

### Implementation Comparison ([adaptive_controller.py](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/src/adaptive_controller.py), [overhead_aware_controller.py](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/src/overhead_aware_controller.py), [replay_seed1_tuning_params.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/processed/replay_seed1_tuning_params.csv))
- **`rule_based` / `opt_rule_fast`:** Deterministic 2-feature threshold tuned strictly on `seed=1`: selects `rule_high_bins_low_coll_arm` (`Arm 0` for `12288` & `pooled`, `Arm 1` for `256`) if `num_bins >= rule_bins_cutoff` and `collision_prob < rule_coll_cutoff` (`0.000830` at `12288`, `0.000173` pooled), else `rule_default_arm = 1`. Requires **only `collision_prob`**, zero JSD, zero `6×6` linear algebra, and zero bandit updates (`select = ~0.0004–0.0007 ms`).
- **`full_driftaware` / `opt_combined_exact` / `opt_combined_gated`:** Online 6D `DisjointLinUCB` (`[1, collision_prob, norm_entropy, max_bin_share, jsd_prev, log2(num_bins)]`, `alpha=0.5`, `reg_lambda=1.0`, `standardize=True`) + bounded log reward (`RewardNormalizer`) + JSD drift triggers (`alpha_boost_factor=1.5` for `5` chunks, `decay_gamma=0.5` or `0.7` with `15`-chunk cooldown). Note that `opt_rule_fast` and `opt_combined_gated` in Phase 6 microbenchmarks used `tuned_pooled.rule_bins_cutoff = 256` with strict `<` (`nb < 256`), so `bypass_rate_pct` stayed `0.0%` across all benchmarked settings.

---

## 3. Master Comparison Tables

### 3.1 Baseline Controllers: F2 / F3 Seed-2 Replay (`repeat_sampled`, `N = 2^20`, `Colab T4 + Colab Xeon CPU`)
*Source:* [replay_main_results.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/processed/replay_main_results.csv), [ablation_summary.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/f3_ablation_seed2/ablation_summary.csv). Throughput derived identically to [PerformanceLabPage.tsx](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/frontend/src/pages/PerformanceLabPage.tsx#L278) as $\text{Total Elements} / (\text{Cum. Time (ms)} \times 1000)$ (`209.7152 M` elements for `200`-chunk streams; `838.8608 M` elements for `800`-chunk pooled streams).

| Setting (`Chunks`) | Scope | Controller | `Cum. Time (ms)` [95% CI] | `Regret vs Best Fixed (ms)` | `Regret vs Oracle (ms)` | `Accuracy (%)` | Derived Throughput (`M elem/s`) | Mean Switches / Drifts | CPU Overhead (`ms`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bins_256` (`200`) | `kernel_only` | `static_1` (`best_fixed`) | `8.8625` `[8.835, 8.896]` | `0.0000` | `0.0000` | `100.00%` | `23,663.10` | `0.0` / `0` | `0.000` |
| `bins_256` (`200`) | `kernel_only` | **`rule_based`** (`n=5`) | **`8.8625`** `[8.835, 8.896]` | **`0.0000`** | **`0.0000`** | **`100.00%`** | **`23,663.10`** | **`0.0`** / `0` | `0.000` |
| `bins_256` (`200`) | `kernel_only` | `driftaware_full_curr` (`n=30`) | `14.3662` `[13.883, 14.940]` | `+5.5037` | `+5.5037` | `69.47%` | `14,597.82` | `27.5` / `42.0` | `0.000` |
| `bins_256` (`200`) | `kernel_only` | `driftaware_no_hook_curr` (`n=30`) | `14.5452` `[13.983, 15.237]` | `+5.6826` | `+5.6826` | `65.12%` | `14,418.20` | `24.4` / `0.0` | `0.000` |
| `bins_256` (`200`) | `kernel_only` | `driftaware_amort_N10` (`n=30`) | `36.2793` `[32.427, 40.156]` | `+27.4168` | `+27.4168` | `44.00%` | `5,780.57` | — | `0.000` |
| `bins_256` (`200`) | `e2e_colab` | `static_1` (`best_fixed`) | `208.5595` `[208.532, 208.593]` | `0.0000` | `+0.0603` | `100.00%` | `1,005.54` | `0.0` / `0` | `0.000` |
| `bins_256` (`200`) | `e2e_colab` | **`rule_based`** (`n=5`) | `311.2865` `[311.259, 311.320]` | `+102.7270` | `+102.7873` | **`100.00%`** | `673.70` | **`0.0`** / `0` | `102.727` |
| `bins_256` (`200`) | `e2e_colab` | `driftaware_full_curr` (`n=30`) | `363.9300` `[363.366, 364.524]` | `+155.3705` | `+155.4307` | `54.33%` | `576.25` | `28.3` / `42.0` | `149.763` |
| `bins_12288` (`200`) | `kernel_only` | `static_1` (`best_fixed`) | `37.9093` `[37.755, 38.049]` | `0.0000` | `+3.7590` | `72.90%` | `5,532.02` | `0.0` / `0` | `0.000` |
| `bins_12288` (`200`) | `kernel_only` | **`rule_based`** (`n=5`) | **`34.1751`** `[34.016, 34.337]` | **`-3.7342`** | **`+0.0248`** | **`97.90%`** | **`6,136.48`** | **`3.0`** / `0` | `0.000` |
| `bins_12288` (`200`) | `kernel_only` | `driftaware_full_curr` (`n=30`) | `41.0998` `[40.879, 41.334]` | `+3.1904` | `+6.9494` | `62.13%` | `5,102.59` | `54.3` / `42.0` | `0.000` |
| `bins_12288` (`200`) | `kernel_only` | `driftaware_full_lagged` (`n=30`) | `40.9271` `[40.549, 41.257]` | `+3.0178` | `+6.7767` | `69.53%` | `5,124.12` | — | `0.000` |
| `bins_12288` (`200`) | `kernel_only` | `driftaware_no_hook_curr` (`n=30`) | `43.1645` `[42.785, 43.537]` | `+5.2551` | `+9.0141` | `59.02%` | `4,858.52` | `31.4` / `0.0` | `0.000` |
| `bins_12288` (`200`) | `e2e_colab` | `static_1` (`best_fixed`) | `241.3643` `[241.210, 241.504]` | `0.0000` | `+3.7203` | `72.90%` | `868.87` | `0.0` / `0` | `0.000` |
| `bins_12288` (`200`) | `e2e_colab` | **`rule_based`** (`n=5`) | `340.5287` `[340.370, 340.691]` | `+99.1644` | `+102.8846` | **`97.90%`** | `615.85` | **`3.0`** / `0` | `102.727` |
| `bins_12288` (`200`) | `e2e_colab` | `driftaware_full_curr` (`n=30`) | `393.9297` `[393.688, 394.176]` | `+152.5654` | `+156.2857` | `61.87%` | `532.37` | `45.7` / `42.0` | `149.763` |
| `bins_12288` (`200`) | `e2e_colab` | `driftaware_amort_N10` (`n=30`) | `263.8843` `[262.459, 265.437]` | `+22.5200` | `+26.2403` | `45.57%` | `794.72` | — | — |
| `pooled` (`800`) | `kernel_only` | `static_1` (`best_fixed`) | `76.9795` `[76.866, 77.095]` | `0.0000` | `+3.6943` | `93.20%` | `10,897.20` | `0.0` / `0` | `0.000` |
| `pooled` (`800`) | `kernel_only` | **`rule_based`** (`n=5`) | **`73.2944`** `[73.186, 73.403]` | **`-3.6851`** | **`+0.0092`** | **`99.45%`** | **`11,445.09`** | **`4.0`** / `0` | `0.000` |
| `pooled` (`800`) | `kernel_only` | `driftaware_full_curr` (`n=30`) | `86.2641` `[85.784, 86.809]` | `+9.2846` | `+12.9789` | `78.06%` | `9,724.33` | `201.5` / `168.0` | `0.000` |
| `pooled` (`800`) | `kernel_only` | `driftaware_no_hook_curr` (`n=30`) | `85.5879` `[83.353, 87.967]` | `+8.6085` | `+12.3027` | `72.16%` | `9,801.16` | `64.1` / `0.0` | `0.000` |
| `pooled` (`800`) | `e2e_colab` | `static_1` (`best_fixed`) | `883.4553` `[883.342, 883.571]` | `0.0000` | `+3.7694` | `93.20%` | `949.52` | `0.0` / `0` | `0.000` |
| `pooled` (`800`) | `e2e_colab` | **`rule_based`** (`n=5`) | `1,290.8498` `[1290.741, 1290.958]` | `+407.3945` | `+411.1639` | **`99.45%`** | `649.85` | **`4.0`** / `0` | `410.908` |
| `pooled` (`800`) | `e2e_colab` | `driftaware_full_curr` (`n=30`) | `1,491.7275` `[1490.723, 1492.785]` | `+608.2722` | `+612.0416` | `66.30%` | `562.34` | `231.6` / `168.0` | `599.052` |

*(Note: `median_only` mode yields the exact same pattern: e.g., at `12,288` bins `kernel_only`, `rule_based = 33.9150 ms` (`-3.6347 ms` regret, `100.0%` acc) vs `driftaware_full_curr = 40.6240 ms` (`+3.0743 ms`, `62.58%` acc); best F3 hook-split DriftAware variant `no_alpha_boost` still stays at `40.6129 ms` (`+2.7035 ms`, `68.87%` acc).)*

### 3.2 Phase 6 Optimized Controllers (`phase6_replay_comparison.csv`, `n=5` seeds, `tie_break_order=(0,1,2)`)
*Important provenance distinction:* In E2E rows, `baseline_*` charges historical `colab_cpu` (`0.5136 / 0.7488 ms` flat from `256` bins), whereas `opt_*` charges local Windows CPU medians measured per bin count (`feat_extract_ms_median` rises with `num_bins`).

| Setting | Scope (`Provenance`) | Controller | `Cum. Time (ms)` [95% CI] | `Regret vs Best Fixed (ms)` | `Accuracy (%)` | Throughput (`M elem/s`) | `Skips` / `Switches` |
|---|---|---|---:|---:|---:|---:|---:|
| `bins_256` | `kernel_only` (`T4 replay`) | **`opt_rule_fast`** (`= baseline_rule_based`) | **`8.8625`** `[8.835, 8.896]` | **`0.0000`** | **`100.00%`** | **`23,663.10`** | `0.0` / `0.0` |
| `bins_256` | `kernel_only` (`T4 replay`) | `opt_combined_exact` (`= baseline_driftaware_full`) | `15.9094` `[14.219, 17.897]` | `+7.0469` | `64.10%` | `13,181.83` | `0.0` / `26.0` |
| `bins_256` | `kernel_only` (`T4 replay`) | `opt_combined_gated_k4` | `30.2394` `[26.486, 34.067]` | `+21.3768` | `75.20%` | `6,935.17` | `119.0` / `12.8` |
| `bins_256` | `e2e` (`T4 + local_cpu`) | `opt_rule_fast` | `268.8595` `[268.832, 268.893]` | `+60.3000` | **`100.00%`** | `780.02` | `0.0` / `0.0` |
| `bins_256` | `e2e` (`T4 + local_cpu`) | `opt_combined_exact` | `308.6363` `[306.731, 310.554]` | `+100.0767` | `52.60%` | `679.49` | `0.0` / `26.8` |
| `bins_256` | `e2e` (`T4 + local_cpu`) | `opt_combined_gated_k4` | **`267.9070`** `[264.120, 271.801]` | `+59.3475` | `75.20%` | `782.79` | `119.0` / `12.8` |
| `bins_12288` | `kernel_only` (`T4 replay`) | **`opt_rule_fast`** (`= baseline_rule_based`) | **`34.1751`** `[34.016, 34.337]` | **`-3.7342`** | **`97.90%`** | **`6,136.48`** | `0.0` / `3.0` |
| `bins_12288` | `kernel_only` (`T4 replay`) | `opt_combined_exact` (`= baseline_driftaware_full`) | `41.1561` `[40.210, 41.763]` | `+3.2468` | `58.60%` | `5,095.60` | `0.0` / `57.4` |
| `bins_12288` | `kernel_only` (`T4 replay`) | `opt_combined_gated_k4` | `42.0007` `[40.373, 43.629]` | `+4.0914` | `60.00%` | `4,993.13` | `119.0` / `22.0` |
| `bins_12288` | `e2e` (`T4 + local_cpu`) | **`opt_rule_fast`** | **`309.9817`** `[309.823, 310.144]` | `+68.6174` | **`97.90%`** | **`676.54`** | `0.0` / `3.0` |
| `bins_12288` | `e2e` (`T4 + local_cpu`) | `opt_combined_exact` | `450.8346` `[449.750, 452.167]` | `+209.4703` | `50.10%` | `465.17` | `0.0` / `47.4` |
| `bins_12288` | `e2e` (`T4 + local_cpu`) | `opt_combined_gated_k4` | `328.7161` `[327.253, 330.183]` | `+87.3518` | `58.10%` | `637.98` | `119.0` / `17.8` |
| `pooled` | `kernel_only` (`T4 replay`) | **`opt_rule_fast`** (`= baseline_rule_based`) | **`73.2944`** `[73.186, 73.403]` | **`-3.6851`** | **`99.45%`** | **`11,445.09`** | `0.0` / `4.0` |
| `pooled` | `kernel_only` (`T4 replay`) | `opt_combined_exact` (`= baseline_driftaware_full`) | `88.0607` `[86.717, 89.524]` | `+11.0812` | `76.50%` | `9,525.94` | `0.0` / `201.4` |
| `pooled` | `kernel_only` (`T4 replay`) | `opt_combined_gated_k4` | `112.3475` `[107.950, 116.697]` | `+35.3680` | `75.50%` | `7,466.66` | `479.0` / `83.6` |
| `pooled` | `e2e` (`T4 + local_cpu`) | **`opt_rule_fast`** | **`1,137.6818`** `[1137.573, 1137.790]` | `+254.2265` | **`99.45%`** | **`737.34`** | `0.0` / `4.0` |
| `pooled` | `e2e` (`T4 + local_cpu`) | `opt_combined_exact` | `1,481.3075` `[1479.443, 1483.176]` | `+597.8521` | `52.05%` | `566.30` | `0.0` / `392.2` |
| `pooled` | `e2e` (`T4 + local_cpu`) | `opt_combined_gated_k4` | `1,155.8283` `[1151.668, 1159.673]` | `+272.3730` | `70.23%` | `725.77` | `479.0` / `102.4` |

*(Code note from [run_phase6_benchmarks.py](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/run_phase6_benchmarks.py#L523-L536): `opt_combined_exact` replay adds `feat_extract_ms_median + select_ms_median + update_ms_median` without adding `jsd_ms_median`, making `opt_combined_exact` slightly optimistic vs live CPU `jsd_ms`, yet it still loses to `opt_rule_fast` by `+140.85 ms` at `12,288` bins and `+343.63 ms` pooled!)*

### 3.3 Host CPU Controller Overhead Breakdown (`cpu_microbenchmark_summary.csv`, `n = 25` independent streams)

| `(N, num_bins)` | Variant | `feat (ms)` med | `jsd (ms)` med | `select+ctx+upd (ms)` med | `Total med (ms)` | `Total mean (ms)` [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| `2^18, 256` | `baseline_driftaware` | `0.4430` | `0.1253` | `0.1443` | `0.7109` | `0.8692` `[0.8017, 0.9465]` |
| `2^18, 256` | `baseline_rule_based` | `0.3924` | `0.0` | `0.0005` | `0.3929` | `0.4936` `[0.4522, 0.5434]` |
| `2^18, 256` | `opt_combined_exact` | `0.3682` | `0.0848` | `0.0790` | `0.5431` | `0.7218` `[0.6440, 0.8239]` |
| `2^18, 256` | `opt_combined_gated` | `0.0` | `0.0` | `0.0003` | `0.0003` | `0.1341` `[0.1202, 0.1481]` |
| `2^18, 256` | `opt_rule_fast` | `0.2690` | `0.0` | `0.0006` | `0.2696` | `0.3379` `[0.3000, 0.3736]` |
| `2^20, 256` | `baseline_driftaware` | `0.4625` | `0.1173` | `0.1365` | `0.7366` | `1.0356` `[0.8139, 1.4064]` |
| `2^20, 256` | `baseline_rule_based` | `0.3899` | `0.0` | `0.0004` | `0.3902` | `0.5163` `[0.4524, 0.6031]` |
| `2^20, 256` | `opt_combined_exact` | `0.3889` | `0.0826` | `0.0765` | `0.5578` | `0.7947` `[0.6426, 1.0667]` |
| `2^20, 256` | `opt_combined_gated` | `0.0` | `0.0` | `0.0003` | `0.0003` | `0.1278` `[0.1164, 0.1417]` |
| `2^20, 256` | `opt_rule_fast` | `0.3008` | `0.0` | `0.0007` | `0.3014` | `0.4064` `[0.3354, 0.5242]` |
| `2^20, 12288` | `baseline_driftaware` | `1.0684` | `1.0422` | `0.1707` | `2.3483` | `2.9271` `[2.3882, 3.4942]` |
| `2^20, 12288` | `baseline_rule_based` | `1.0396` | `0.0` | `0.0006` | `1.0403` | `1.3376` `[1.0966, 1.6157]` |
| `2^20, 12288` | `opt_combined_exact` | `0.9522` | `0.8385` | `0.0913` | `1.9229` | `2.2947` `[1.8964, 2.7031]` |
| `2^20, 12288` | `opt_combined_gated` | `0.0` | `0.0` | `0.0004` | `0.0004` | `0.6384` `[0.4003, 1.0304]` |
| `2^20, 12288` | `opt_rule_fast` | `0.3602` | `0.0` | `0.0007` | **`0.3608`** | **`0.5210`** `[0.4295, 0.6290]` |
| `2^22, 256` | `baseline_driftaware` | `0.5462` | `0.1340` | `0.1517` | `0.8470` | `1.0244` `[0.8639, 1.2865]` |
| `2^22, 256` | `baseline_rule_based` | `0.4114` | `0.0` | `0.0004` | `0.4118` | `0.6452` `[0.4757, 0.9445]` |
| `2^22, 256` | `opt_combined_exact` | `0.4075` | `0.0791` | `0.0745` | `0.5701` | `0.7587` `[0.6417, 0.9495]` |
| `2^22, 256` | `opt_combined_gated` | `0.0` | `0.0` | `0.0003` | `0.0003` | `0.1370` `[0.1215, 0.1574]` |
| `2^22, 256` | `opt_rule_fast` | `0.3245` | `0.0` | `0.0007` | `0.3252` | `0.4153` `[0.3562, 0.5116]` |

---

## 4. Workload-Wise, Bin-Wise, and Ordering-Sensitivity Results

### 4.1 Raw Tesla T4 GPU Landscape (`seed=2`, `N = 2^20`) & Per-Workload Fresh-State Replay (`replay_sensitivity.csv`)
From the `7,200` raw `gpu_timings_*.csv` rows (`seed=1` and `seed=2` show the identical crossover pattern):
- **`256`, `4,096`, and `8,192` bins (`seed=2`, `N = 2^20`):** `Arm 1` (`shared_histogram`) is the fastest GPU kernel on **100% of all 5 workloads** (`0.0000 ms` margin over `static_1`).
- **`12,288` bins (`seed=2`, `N = 2^20`):** `Arm 0` (`global_atomic`) beats `Arm 1` **only on low-collision `uniform`** (`0.1197 ms` vs `0.1923 ms`, saving `0.0726 ms/chunk` = `~3.73 ms` across 40 `uniform` chunks + 10 uniform chunks in `scheduled_dynamic`), while `Arm 1` wins on `moderate_skew` (`0.1921 vs 0.3613 ms`), `extreme_skew` (`0.1796 vs 0.8570 ms`), `rotating_dynamic` (`0.1855 vs 0.6113 ms`), and skewed phases of `scheduled_dynamic` (`0.1892 vs 0.4253 ms`).

On fresh-state 40-chunk `seed=2` `kernel_only` per-workload replay ([replay_sensitivity.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/processed/replay_sensitivity.csv)), **`rule_based` beats `driftaware_full_curr` on all 10 `(bin × workload)` pairs (10/10)**:

| Setting (`40` chunks) | Workload | `best_fixed` (`ms`) | `rule_based` Time (`ms`) / Regret / Acc | `driftaware_full_curr` Time (`ms`) / Regret / Acc | Winner (`Margin`) |
|---|---|---:|---:|---:|---|
| `bins_256_at_2p20` | `uniform` | `1.4301` | **`1.4301`** (`0.0000`, `100.0%`) | `4.1583` (`+2.7282`, `50.50%`) | **`rule_based`** (`-2.7282 ms`) |
| `bins_256_at_2p20` | `moderate_skew` | `1.4320` | **`1.4320`** (`0.0000`, `99.5%`) | `3.5052` (`+2.0731`, `60.75%`) | **`rule_based`** (`-2.0731 ms`) |
| `bins_256_at_2p20` | `extreme_skew` | `2.4619` | **`2.4619`** (`0.0000`, `98.5%`) | `4.9493` (`+2.4874`, `45.83%`) | **`rule_based`** (`-2.4874 ms`) |
| `bins_256_at_2p20` | `scheduled_dynamic` | `1.7637` | **`1.7637`** (`0.0000`, `99.0%`) | `4.5203` (`+2.7566`, `59.58%`) | **`rule_based`** (`-2.7566 ms`) |
| `bins_256_at_2p20` | `rotating_dynamic` | `1.8189` | **`1.8189`** (`0.0000`, `100.0%`) | `4.4223` (`+2.6034`, `56.67%`) | **`rule_based`** (`-2.6034 ms`) |
| `bins_12288_at_2p20` | `uniform` | `4.8076` | **`4.8076`** (`0.0000`, `100.0%`) | `5.4300` (`+0.6224`, `80.42%`) | **`rule_based`** (`-0.6224 ms`) |
| `bins_12288_at_2p20` | `moderate_skew` | `7.7714` | **`7.7714`** (`0.0000`, `94.0%`) | `8.4636` (`+0.6922`, `44.58%`) | **`rule_based`** (`-0.6922 ms`) |
| `bins_12288_at_2p20` | `extreme_skew` | `7.2773` | **`7.2773`** (`0.0000`, `99.0%`) | `9.6894` (`+2.4121`, `48.00%`) | **`rule_based`** (`-2.4121 ms`) |
| `bins_12288_at_2p20` | `scheduled_dynamic` | `7.6703` | **`7.1075`** (**`-0.5628`**, `95.5%`) | `8.7386` (`+1.0683`, `54.42%`) | **`rule_based`** (`-1.6311 ms`) |
| `bins_12288_at_2p20` | `rotating_dynamic` | `7.5302` | **`7.5302`** (`0.0000`, `100.0%`) | `9.7152` (`+2.1850`, `49.50%`) | **`rule_based`** (`-2.1850 ms`) |

### 4.2 Pooled Block-Ordering Sensitivity (`replay_sensitivity.csv`, `800` chunks, `kernel_only`, `seed=2`)
- **`pooled_reversed_bins`:** `rule_based = 73.2808 ms` (`-3.7342 ms` regret, `99.4%` acc) vs `driftaware_full_curr = 88.8503 ms` (`+11.8353 ms`, `76.16%` acc). (`sample_once` collapses to `441.244 ms` / `+364.23 ms` regret.)
- **`pooled_random_blocks_seed10 / 20 / 30`:** `rule_based` achieves `-3.7130`, `-3.4420`, and `-3.4048 ms` regret (`99.18%–99.60%` acc), whereas `driftaware_full_curr` remains at `+13.9712`, `+11.1977`, and `+10.8337 ms` regret (`70.86%–75.53%` acc).

### 4.3 Multi-Seed CPU Overhead by Bin Count, Chunk Size, and Workload (`cpu_microbenchmark_raw.csv`, `n = 5` seeds each)
At `N = 2^20`, per-chunk CPU means (`ms`) across the 5 workloads (`n=5` independent seeds `2..6` per cell):

| Bins | Workload | `baseline_driftaware` | `baseline_rule_based` | `opt_combined_exact` | `opt_combined_gated` (`k=4`) | `opt_rule_fast` |
|---:|---|---:|---:|---:|---:|---:|
| `256` | `uniform` | `1.7633` | `0.6541` | `1.3013` | `0.1599` | `0.6504` |
| `256` | `moderate_skew` | `1.0436` | `0.5066` | `0.7394` | `0.1440` | `0.3363` |
| `256` | `extreme_skew` | `0.8020` | `0.4870` | `0.6553` | `0.1160` | `0.3745` |
| `256` | `scheduled_dynamic` | `0.7957` | `0.4543` | `0.6712` | `0.1106` | `0.3202` |
| `256` | `rotating_dynamic` | `0.7733` | `0.4796` | `0.6063` | `0.1083` | `0.3508` |
| `12288` | `uniform` | `2.6340` | `1.1854` | `2.2083` | `0.4733` | `0.4128` |
| `12288` | `moderate_skew` | `2.4819` | `1.1702` | `2.0053` | `0.4261` | `0.4370` |
| `12288` | `extreme_skew` | `1.3505` | `0.6164` | `0.9440` | `0.1795` | `0.3133` |
| `12288` | `scheduled_dynamic` | `2.6774` | `1.2655` | `2.2909` | `0.4986` | `0.4375` |
| `12288` | `rotating_dynamic` | `5.4918` | `2.4504` | `4.0251` | `1.6146` | `1.0046` |

**Why `rotating_dynamic` spikes `DriftAware`:** At `12,288` bins under continuous Zipfian rotation (`stride = 25`), consecutive histograms have high nonzero union cardinality (`O(B)` support), raising JSD + sparse feature time (`5.49 ms` baseline, `4.03 ms` `opt_combined_exact`) and firing JSD on nearly every chunk (`168` drift events across `800` pooled chunks, generating **`201.5–231.6` switches** vs **`4.0`** for `rule_based`).

---

## 5. Statistical Evidence (Paired Differences & 95% Bootstrap CIs)

### 5.1 Unit-of-Independence Distinction (Critical Methodological Safeguard)
1. **F3 Seed-2 Replay ([ablation_seed2.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/f3_ablation_seed2/ablation_seed2.csv)):** The `30` runs per LinUCB variant (`5` repeat-sampling RNG seeds `0..4` × `6` tie-break permutations) all evaluate on the **same single `seed=2` workload stream**. They measure Monte-Carlo repeat sampling and tie-break variance on `seed=2`, **NOT** 30 independent workload seeds. Because `no_linucb` (`rule_based`) has `n=5` repeat-sampling seeds (independent of tie-break), we report paired differences (`full_driftaware - no_linucb`) **both** across the `n=30` shared `replay_seed`-matched observations (each deterministic `rule_based` replay-seed run paired with its 6 tie-break partners, matching [F5_REPRODUCIBILITY_REPORT.md](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/F5_REPRODUCIBILITY_REPORT.md)) **and** across the `n=5` replay-seed cluster means (averaging tie-break permutations per `replay_seed`).
2. **Phase 6 CPU Microbenchmarks ([cpu_microbenchmark_raw.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/phase6_optimized/cpu_microbenchmark_raw.csv)):** The `25` `(workload, seed)` streams (`seeds 2, 3, 4, 5, 6` × `5` workloads) **are genuinely independent paired random stream realizations** (`steady` chunks `1..19` averaged per stream, paired cleanly by `(n_elements, num_bins, workload, seed)`).

### 5.2 Paired F3 Replay Differences: `full_driftaware - rule_based` (`seed=2`)
Computed via `bootstrap_mean_ci` (`1000` resamples, percentile `95%` CI) directly on `ablation_seed2.csv`:

| Setting | Eval Scope | `n=30` Paired Time Diff (`ms`) [95% CI] | `n=5` Seed-Cluster Time Diff (`ms`) [95% CI] | `n=30` Acc Diff (`%`) [95% CI] | `DriftAware` Wins |
|---|---|---:|---:|---:|---:|
| `bins_256_at_2p20` | `kernel_only` | **`+5.5037`** `[+5.0196, +6.0796]` | **`+5.5037`** `[+4.9033, +6.1035]` | **`-30.53%`** `[-41.50, -21.10]` | `0 / 30` |
| `bins_256_at_2p20` | `e2e_with_colab_cpu` | **`+52.6435`** `[+52.0783, +53.2407]` | **`+52.6435`** `[+52.2254, +53.0465]` | **`-45.67%`** `[-59.25, -32.35]` | `0 / 30` |
| `bins_12288_at_2p20` | `kernel_only` | **`+6.9247`** `[+6.7199, +7.1547]` | **`+6.9247`** `[+6.6991, +7.1540]` | **`-35.77%`** `[-39.30, -32.50]` | `0 / 30` |
| `bins_12288_at_2p20` | `e2e_with_colab_cpu` | **`+53.4010`** `[+53.1369, +53.6621]` | **`+53.4010`** `[+53.1375, +53.6099]` | **`-36.03%`** `[-41.40, -31.23]` | `0 / 30` |
| `pooled_all_bins_at_2p20` | `kernel_only` | **`+12.9697`** `[+12.4881, +13.5079]` | **`+12.9697`** `[+12.6690, +13.3283]` | **`-21.39%`** `[-24.09, -18.93]` | `0 / 30` |
| `pooled_all_bins_at_2p20` | `e2e_with_colab_cpu` | **`+200.8777`** `[+199.8739, +201.9299]` | **`+200.8777`** `[+199.8824, +201.8603]` | **`-33.15%`** `[-39.27, -27.45]` | `0 / 30` |

Every paired 95% CI excludes `0` in favor of `rule_based` (`0/30` wins for `full_driftaware`).

### 5.3 Paired CPU Overhead Differences Across `n = 25` Independent `(workload, seed)` Streams
Computed via `bootstrap_mean_ci` directly on `cpu_microbenchmark_raw.csv` (`chunk_id != 0`):

| Comparison (`A - B`) | `(N, num_bins)` | Mean Diff (`ms`) [95% CI] | Mean Ratio `A/B` [95% CI] | `A` Faster Streams |
|---|---|---:|---:|---:|
| `baseline_driftaware - baseline_rule_based` | `(2^18, 256)` | `+0.3756` `[+0.3147, +0.4396]` | `1.824x` `[1.654, 1.998]` | `0 / 25` |
| `baseline_driftaware - baseline_rule_based` | `(2^20, 256)` | `+0.5193` `[+0.3364, +0.8253]` | `1.909x` `[1.714, 2.130]` | `0 / 25` |
| `baseline_driftaware - baseline_rule_based` | `(2^20, 4096)` | `+0.6546` `[+0.5974, +0.7040]` | `2.036x` `[1.938, 2.121]` | `0 / 25` |
| `baseline_driftaware - baseline_rule_based` | `(2^20, 8192)` | `+0.9786` `[+0.8233, +1.1350]` | `2.191x` `[2.033, 2.356]` | `0 / 25` |
| `baseline_driftaware - baseline_rule_based` | `(2^20, 12288)` | `+1.5895` `[+1.2553, +1.9656]` | `2.220x` `[2.081, 2.358]` | `0 / 25` |
| `baseline_driftaware - baseline_rule_based` | `(2^22, 256)` | `+0.3792` `[+0.2715, +0.4718]` | `1.819x` `[1.643, 2.008]` | `1 / 25` |
| `opt_combined_exact - opt_rule_fast` | `(2^18, 256)` | `+0.3839` `[+0.3212, +0.4646]` | `2.176x` `[1.993, 2.379]` | `0 / 25` |
| `opt_combined_exact - opt_rule_fast` | `(2^20, 256)` | `+0.3883` `[+0.2837, +0.5620]` | `1.952x` `[1.793, 2.116]` | `0 / 25` |
| `opt_combined_exact - opt_rule_fast` | `(2^20, 4096)` | `+0.6518` `[+0.5960, +0.7119]` | `2.895x` `[2.687, 3.132]` | `0 / 25` |
| `opt_combined_exact - opt_rule_fast` | `(2^20, 8192)` | `+1.0702` `[+0.8914, +1.2387]` | `3.905x` `[3.390, 4.413]` | `0 / 25` |
| `opt_combined_exact - opt_rule_fast` | `(2^20, 12288)` | `+1.7737` `[+1.4521, +2.1016]` | `4.469x` `[4.048, 4.833]` | `0 / 25` |
| `opt_combined_exact - opt_rule_fast` | `(2^22, 256)` | `+0.3434` `[+0.2670, +0.4459]` | `1.870x` `[1.712, 2.049]` | `0 / 25` |
| `opt_combined_gated - opt_rule_fast` | `(2^20, 256)` | `-0.2787` `[-0.3870, -0.2140]` | `0.349x` `[0.313, 0.384]` | `25 / 25` *(CPU only)* |
| `opt_combined_gated - opt_rule_fast` | `(2^20, 8192)` | `-0.0785` `[-0.1261, -0.0316]` | `0.824x` `[0.713, 0.940]` | `17 / 25` *(CPU only)* |
| `opt_combined_gated - opt_rule_fast` | `(2^20, 12288)` | `+0.1174` `[-0.0924, +0.4644]` | `1.098x` `[0.844, 1.485]` | `14 / 25` *(CI incl. 0)* |
| `opt_combined_exact - baseline_rule_based` | `(2^20, 12288)` | `+0.9572` `[+0.7630, +1.1759]` | `1.728x` `[1.635, 1.811]` | `0 / 25` |
| `opt_rule_fast - baseline_rule_based` | `(2^20, 12288)` | `-0.8166` `[-1.0021, -0.6569]` | `0.403x` `[0.373, 0.439]` | `25 / 25` |

---

## 6. Limitations and Missing Experiments

1. **No Live Optimized CUDA E2E Run Yet:** [phase6_run_metadata.json](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/phase6_optimized/phase6_run_metadata.json) confirms `live_gpu_executed: false` locally. True wall-clock Colab T4 execution (`--live-gpu`) comparing `static_1`, `opt_rule_fast`, `opt_combined_exact`, and `opt_combined_gated` with real strategy-switching penalties is missing.
2. **Single Held-Out Workload Seed (`seed=2`) and Single GPU (`Tesla T4`):** All GPU kernel/E2E comparisons rely on `seed=2` only (`seed=1` used for tuning).
3. **Missing Large-Chunk High-Bin Sweep (`N >= 2^22` at `12,288` bins):** Raw GPU CSVs only collected `num_bins = 256` at `N = 2^18` and `2^22`; therefore no experimental evidence exists yet for whether `DriftAware` or `rule_based` can beat `static_1` end-to-end when `N = 2^22` and `num_bins = 12,288`.
4. **Trace-Replay Overhead Accounting Biases:**
   - Baseline F2/F3 `e2e_with_colab_cpu` charges flat `256`-bin `colab_host_overhead.csv` (`0.5136 / 0.7488 ms`) even at `12,288` bins, **undercharging** unoptimized `DriftAware` (`gpu_timings` measured `1.4409 ms` for feature extraction alone at `12,288` bins, and local CPU measured `2.3483 ms`).
   - Phase 6 `phase6_replay_comparison.csv` mixes `replay_derived_plus_colab_cpu` (`baseline_*`) with `replay_derived_plus_local_cpu` (`opt_*`), uses only `tie_break_order=(0,1,2)`, and omits `jsd_ms_median` in `opt_combined_exact` replay E2E charging.
5. **Unintended `0%` Low-Bin Bypass in Phase 6 Microbenchmarks:** Because `run_phase6_benchmarks.py` passed `tuned_pooled.rule_bins_cutoff = 256` with strict `<` (`nb < 256`), neither `opt_rule_fast` nor `opt_combined_gated` triggered low-bin bypass (`bypass_rate_pct = 0.0%`).
6. **Problem Structure Bias:** In this benchmark suite, the true GPU kernel crossover boundary at `N = 2^20` is low-dimensional (`num_bins == 12,288` and `collision_prob` separating `uniform` from Zipfian skew), which inherently favors a direct 2D threshold rule over an online 6D contextual bandit starting from zero weights (`b_a = 0`).

---

## 7. Final Verdict

**Verdict: `Rule-based wins`**

On all currently available empirical evidence across F2, F3, F6, and Phase 6:
- **Head-to-head:** The `rule_based` (`no_linucb` / `opt_rule_fast`) controller decisively beats full `DriftAware` (`driftaware_full_curr` / `opt_combined_exact`) and `opt_combined_gated_k4` in `kernel_only` execution time, `e2e_with_host_cpu` execution time (with the lone `0.95 ms` tie vs `opt_combined_gated_k4` at `256` bins coming at `+21.38 ms` kernel regret and `-24.8%` accuracy), derived throughput, cumulative regret, arm accuracy, switching stability, and paired CPU overhead.
- **Against `best_fixed` (`static_1`):** `rule_based` beats `static_1` in `kernel_only` (`12,288` bins and `pooled`), whereas `DriftAware` loses to `static_1` in both `kernel_only` and `e2e`. However, **neither controller yet beats `static_1` end-to-end at `N = 2^20`** due to host Python feature extraction overhead.

---

## 8. Exact Files Inspected & Repository Preservation Confirmation

### Inspected Files
- Reports & Audits: `PHASE6_OPTIMIZATION_IMPLEMENTATION_REPORT.md`, `PHASE5_PERFORMANCE_BOTTLENECK_AUDIT.md`, `F6_DATA_INVENTORY.md`, `F6_FINAL_ANALYSIS_REPORT.md`, `F5_REPRODUCIBILITY_REPORT.md`, `F4_CONTROLLER_VALIDATION_REPORT.md`, `experiments/results/f3_ablation_seed2/F3_FINAL_VALIDATION_REPORT.md`, `experiments/results/f3_ablation_seed2/F3_ABLATION_REPORT.md`, `experiments/results/f3_ablation_seed2/F3_FOLLOWUP_REPORT.md`
- Phase 6 Outputs (`experiments/results/phase6_optimized/`): `phase6_replay_comparison.csv`, `cpu_microbenchmark_summary.csv`, `cpu_microbenchmark_paired.csv`, `cpu_microbenchmark_raw.csv`, `numerical_error_audit.csv`, `phase6_run_metadata.json`
- F2 / F3 / Raw CSVs & Configs: `experiments/results/processed/replay_main_results.csv`, `experiments/results/processed/replay_ablations.csv`, `experiments/results/processed/replay_seed1_tuning_params.csv`, `experiments/results/processed/replay_sensitivity.csv`, `experiments/results/f3_ablation_seed2/ablation_summary.csv`, `experiments/results/f3_ablation_seed2/ablation_seed2.csv`, `experiments/results/f3_ablation_seed2/ablation_hooks_split.csv`, `experiments/results/f3_ablation_seed2/f3_ci_comparisons.csv`, `experiments/results/f3_ablation_seed2/ablation_configuration.json`, `experiments/results/raw/colab_host_overhead.csv`, `experiments/results/raw/gpu_timings_*.csv` (`60` files)
- Source Code & Experiment Scripts: `src/config.py`, `src/feature_extractor.py`, `src/drift_detector.py`, `src/linucb.py`, `src/adaptive_controller.py`, `src/overhead_aware_controller.py`, `experiments/run_replay.py`, `experiments/run_f3_ablation.py`, `experiments/run_phase6_benchmarks.py`, `frontend/src/charts/ThroughputBarChart.tsx`, `frontend/src/pages/PerformanceLabPage.tsx`

### Preservation Confirmation
Confirmed via `git -C DriftAware-GPU status --short` immediately after creating `PHASE7_1_DRIFT_VS_RULE_AUDIT.md`: zero existing source files, raw/processed CSVs, F1–F6 reports, notebooks, frontend files, or figures were modified, regenerated, or deleted.
