# PHASE 7.2 — Root Cause Analysis of DriftAware-GPU Underperformance

> **Audit Scope & Strict Preservation:** Read-only scientific root-cause investigation of `DriftAware-GPU/`. Zero source files, CUDA kernels, historical F1–F6 CSVs, tuned parameters, figures, or notebooks were modified or regenerated, and no new benchmarks were run. Reconstructed per-chunk diagnostics are explicitly distinguished from measured GPU/CPU and saved F2/F3/Phase 6 replay outputs.

---

## 1. Executive Summary & Final Verdict

**Final Verdict: `A combination of these factors`** — specifically, DriftAware-GPU's underperformance stems from three interacting root causes across different evaluation scopes:

1. **Why `DriftAware` loses to `rule_based` in `kernel_only` (`+5.50` to `+12.97 ms` regret; `62.1%–78.1%` vs. `97.9%–100.0%` accuracy):**
   - **Algorithmic decision quality (`DisjointLinUCB`):** Starting from an uninformative prior (`b_a = 0`, `A_a = I`), shifting global `RunningStandardizer` statistics across concatenated workloads, non-linear decision boundary approximation across `[256..12,288]` bins, and `RewardNormalizer` signal compression under E2E overhead (`3.55×` drop in Arm 1–Arm 2 reward separation at `256` bins) cause systematic over-selection of **Arm 2 (`privatized_histogram`: `27.0%–42.3%` at `256` bins; `24.7%` at `12,288` bins)** and costly mis-pulls of **Arm 0 (`global_atomic`)** on skewed/low-bin chunks.
   - **Excessive performance-irrelevant drift detection & switching (`JSDDriftDetector` + `alpha_boost`):** Label-sensitive JSD triggers **`168` drift events** across `800` `seed=2` chunks, of which **`156` (`92.9%`) occur on `rotating_dynamic`** where GPU contention is constant and **`oracle_arm = 1` on `40/40` chunks**. Across all `800` chunks, only **1 within-workload drift event (`0.60%`)** coincides with an actual change in the optimal GPU kernel. Coupled with `alpha_boost_factor = 1.5`, these detections cause **`201.5–231.6` switches** (`pooled`), with `~50/50` improved vs. worsened switches (`27.9` improved vs. `27.7` worsened in `rotating_dynamic`).
2. **Why *both* `DriftAware` and `rule_based` lose to `static_1` in End-to-End (`e2e_with_colab_cpu` / `e2e_with_host_cpu`) at `N = 2^20`:**
   - **Host-side computational overhead:** At `N = 2^20`, the maximum kernel-only opportunity over `static_1` is **`3.759 ms` over `200` chunks (`0.0188 ms/chunk` average)** at `12,288` bins (`0.000 ms` at `256–8,192` bins). Unoptimized Python host logic consumes `0.7488 ms/chunk` (`colab_host_overhead.csv` @ `256` bins) and `feat_extract` alone reaches `1.4409 ms/chunk` @ `12,288` bins (`gpu_timings`), while even Phase 6's `opt_rule_fast` spends `0.3014–0.3608 ms/chunk` locally (`~19×` larger than the GPU kernel margin).

---

## 2. Evidence Inventory & Provenance Separation

| Classification | Data / Source Inspected | Scope & Caveats |
|---|---|---|
| **Measured GPU** | `experiments/results/raw/gpu_timings_*.csv` (`60` files, `7,200` rows, `100%` `correct==True`), `gpu_repeats_*.csv` (`144,000` repeats) | Tesla T4 (Colab), `seed=1` (tune) & `seed=2` (test), `warmup=5` + `repeats=20`; excludes live consecutive-chunk CUDA switching costs |
| **Measured CPU (Colab & Local)** | [colab_host_overhead.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/raw/colab_host_overhead.csv) (`chunks 1..39`, `256` bins) + `feat_extract_ms_colab` in `gpu_timings_*`; Phase 6 [cpu_microbenchmark_summary.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/phase6_optimized/cpu_microbenchmark_summary.csv) & [cpu_microbenchmark_raw.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/phase6_optimized/cpu_microbenchmark_raw.csv) (`25` independent `seed × workload` streams) | Colab Xeon CPU vs. local Windows Intel CPU separated; `live_gpu_executed: false` in [phase6_run_metadata.json](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/phase6_optimized/phase6_run_metadata.json) |
| **Replay-Derived (Saved F2/F3/Phase 6 CSVs)** | [replay_main_results.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/processed/replay_main_results.csv), [replay_sensitivity.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/processed/replay_sensitivity.csv), [ablation_seed2.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/f3_ablation_seed2/ablation_seed2.csv), [ablation_hooks_split.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/f3_ablation_seed2/ablation_hooks_split.csv), [exploratory_frozen_seed1_linucb.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/f3_ablation_seed2/exploratory_frozen_seed1_linucb.csv), [phase6_replay_comparison.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/phase6_optimized/phase6_replay_comparison.csv) | Evaluated on single held-out stream `seed=2`; `n=30` (`5` replay seeds × `6` tie-breaks) reflects replay/tie-break variance on `seed=2`; excludes real GPU switch cost |
| **Reconstructed (Read-Only Replay Diagnostics)** | Per-chunk arm confusion matrices, transition/stationary error rates, switch-outcome tallies (`improved` vs. `worsened`), and [reconstructed_timelines.json](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/frontend/src/data/reconstructed_timelines.json) | Deterministic reconstruction executing existing `DisjointLinUCB` + `evaluate_policy_stream` logic in memory on `seed=2` raw CSVs (zero files written) |
| **Conceptual** | Improvement proposals in §9 and unmeasured GPU kernel switching / CUDA telemetry benefits | Hypotheses requiring Phase 8+ implementation & Colab validation |

---

## 3. Workload-Wise Diagnosis (Reconstructed `30`-Run Seed-2 Stream Aggregates)

Running the exact F2/F3 30-run protocol (`5` replay seeds × `6` tie-break orders) on `seed=2` (`N = 2^20`) reveals distinct failure modes across the 5 workloads:

| Setting (`Scope`) | Workload | `DriftAware` Acc (`Rule-Based` Acc) | `DriftAware` Kernel (`ms`) vs `Rule-Based` (`ms`) | `DriftAware` Switches (In Boost) | Transition Err (`trans`) vs Stationary Err (`stat`) | Primary Failure Mechanism |
|---|---|---:|---:|---:|---:|---|
| `bins_256` (`kernel`) | `uniform` | `50.5%` (`100.0%`) | `4.158` vs `1.430` | `11.3` (`0.0`) | `67.8%` / `48.0%` | **Cold-start exploration & `Arm 0` penalty (`0.61–0.73 ms/pull`)** |
| `bins_256` (`kernel`) | `moderate_skew` | `62.3%` (`100.0%`) | `2.442` vs `1.407` | `3.7` (`0.0`) | `73.3%` / `34.8%` | **`RunningStandardizer` variance shift** as skew enters (`t=40..42` `73.3%` err) |
| `bins_256` (`kernel`) | `extreme_skew` | `66.2%` (`100.0%`) | `3.031` vs `2.453` | `3.4` (`0.0`) | `56.7%` / `32.0%` | High `collision_prob` shifts z-scores; lingering `Arm 2` pulls |
| `bins_256` (`kernel`) | `scheduled_dynamic` | `76.8%` (`100.0%`) | `2.849` vs `1.746` | `6.2` (`4.0`) | `31.1%` / `16.8%` | `alpha_boost` triggers `4.0` unnecessary switches at `[10, 20, 30]` (`28.2%` boost err) |
| `bins_256` (`kernel`) | `rotating_dynamic` | `91.6%` (`100.0%`) | `1.886` vs `1.827` | `2.8` (`2.8`) | `24.4%` / `7.1%` | `39/40` JSD triggers keep `effective_alpha = 0.75`; mild `Arm 2` exploration |
| `bins_12288` (`kernel`) | `uniform` | `80.4%` (`100.0%`) | `5.430` vs `4.808` | `8.7` (`0.0`) | `62.2%` / `16.1%` | Cold-start exploration on `Arm 1`/`Arm 2` (`0.192/0.206 ms` vs `0.120 ms`) |
| `bins_12288` (`kernel`) | `moderate_skew` | `51.2%` (`93.0%`) | `8.737` vs `7.729` | `10.3` (`0.0`) | `64.4%` / `47.6%` | Residual `Arm 0` (`0.361 ms`) / `Arm 2` (`0.206 ms`) preference after `uniform` block |
| `bins_12288` (`kernel`) | `extreme_skew` | `85.7%` (`100.0%`) | `7.408` vs `7.236` | `5.9` (`0.0`) | `45.6%` / `11.8%` | Block-entry adaptation lag (`Arm 2` vs `Arm 1`: `0.207` vs `0.180 ms`) |
| `bins_12288` (`kernel`) | `scheduled_dynamic` | **`36.1%`** (`97.5%`) | `10.846` vs `6.893` | `4.6` (`3.2`) | **`70.4%`** / **`58.6%`** | **Catastrophic post-drift boost error (`86.4%`)**: `decay + alpha_boost` resets at `[10, 20, 30]` erase `Arm 1` / mis-pick `Arm 0` (`0.425–0.857 ms`) |
| `bins_12288` (`kernel`) | `rotating_dynamic` | `57.3%` (`99.0%`) | `8.679` vs `7.509` | **`24.9`** (`24.8`) | `65.6%` / `40.8%` | **Severe ping-ponging**: `39/40` JSD drifts lock `boost` permanently (`12.8` imp vs `12.1` wors) |
| `pooled` (`kernel`) | `rotating_dynamic` | `80.0%` (`100.0%`) | `17.273` vs `15.290` | **`55.6`** (`54.5`) | `31.1%` / `19.1%` | Across 4 bin blocks, `156` JSD drifts cause `55.6` switches (`27.9` imp vs `27.7` wors) |

---

## 4. Controller Decision-Quality Analysis

### 4.1 Reconstructed Confusion Matrices (`full_driftaware` vs. True Oracle Arm)
Each matrix totals all `30` runs (`6,000` chunk decisions for `256` / `12,288` bins; `24,000` for `pooled`):

- **`bins_256_at_2p20` (`kernel_only`, Oracle is `Arm 1` 100% of the time):**
  - Chosen arms: **`Arm 0 = 215 (3.6%)`**, **`Arm 1 = 4,168 (69.5%)`**, **`Arm 2 = 1,617 (27.0%)`**.
  - *Cost asymmetry:* Because `Arm 0` takes `~0.742 ms/chunk` vs. `Arm 1`'s `~0.044 ms/chunk` (`~16.8×` slower), pulling `Arm 0` just `7.2` times per 200-chunk run accounts for **`~5.0 ms` (~90%) of the entire `+5.504 ms` regret**! Meanwhile, `rule_based` chooses `Arm 1` **`6,000 / 6,000` (`100%`)**.
- **`bins_256_at_2p20` (`e2e_with_colab_cpu`, Oracle is still `Arm 1` 100%):**
  - Chosen arms: `Arm 0 = 201 (3.4%)`, `Arm 1 = 3,260 (54.3%)`, **`Arm 2 = 2,539 (42.3%)`**.
  - **`RewardNormalizer` E2E Compression Proof (`src/linucb.py:182–183`):** Because `RewardNormalizer` computes $u = -\ln(\text{kernel\_ms} + \text{cpu\_ms})$, adding constant `0.7488 ms` CPU overhead at `256` bins (`k_0=0.7059`, `k_1=0.0392`, `k_2=0.0574 ms`) compresses the normalized reward difference between `Arm 1` and `Arm 2` from **`0.1319`** (`kernel_only`: `1.0000 vs 0.8681`) down to **`0.0372`** (`e2e`: `1.0000 vs 0.9628`) — a **`3.55×` SNR collapse**. Consequently, LinUCB's UCB bonus keeps selecting `Arm 2` `42.3%` of the time.
- **`bins_12288_at_2p20` (`kernel_only`, Oracle distribution: `Arm 0 = 1,500`, `Arm 1 = 4,374`, `Arm 2 = 126`):**
  - Confusion matrix (`rows = oracle [0, 1, 2]`, `cols = chosen [0, 1, 2]`):
    - `Oracle 0 (1,500)`: `[1,235, 156, 109]` (`82.3%` recall; `17.7%` slow `Arm 1/2` picks)
    - `Oracle 1 (4,374)`: **`[598, 2,449, 1,327]`** (`56.0%` recall; **`13.7%` costly `Arm 0` errors** & **`30.3%` `Arm 2` over-selection**)
    - `Oracle 2 (126)`: `[26, 56, 44]`
  - Overall chosen distribution: `Arm 0 = 1,859 (31.0%)`, `Arm 1 = 2,661 (44.4%)`, **`Arm 2 = 1,480 (24.7%)`** (vs. Oracle `Arm 2 = 2.1%`).
- **`pooled_all_bins_at_2p20` (`kernel_only` -> `e2e_with_colab_cpu`):**
  - `Arm 2` pulls rise from `4,270 / 24,000` (`17.8%`) in `kernel_only` to **`7,382 / 24,000` (`30.8%`)** in `e2e_with_colab_cpu` due to the same `RewardNormalizer` additive-offset compression across `{256, 4096, 8192}` bins, cutting overall accuracy from `78.1%` to `66.3%`.

### 4.2 Structural Causes Inside `DisjointLinUCB`
1. **Cold-Start Exploration Cost in Short Streams:** Starting from $b_a = 0, A_a = I$, `DisjointLinUCB` has no initial safety prior against `Arm 0` at low bin counts (`err_trans = 67.8%` at `256`-bin `uniform`). Even exploratory offline pretraining ([exploratory_frozen_seed1_linucb.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/f3_ablation_seed2/exploratory_frozen_seed1_linucb.csv)) fails at `12,288` bins (`49.97%` acc, `66.938 ms`) and `pooled` (`16.52%` acc, `204.303 ms`) because `seed=1` weights decayed into `rotating_dynamic` at the end of tuning.
2. **Non-Stationary Feature Coordinates (`RunningStandardizer` Drift):** Every cross-workload jump alters `RunningStandardizer.mean` and `.std()` in [src/linucb.py](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/src/linucb.py#L65-L116). Because old observations stored in $A_a, b_a$ were standardized under *earlier* running moments (`chunks 0..39` had tiny `collision_prob` variance), subsequent z-scores sit in a shifted coordinate system, creating linear parameter conflict (`err_stat = 48.0%` on `256`-bin `uniform` even with `0` drift events).
3. **Linear Boundary Mismatch:** The true optimal boundary in this benchmark is piecewise-multiplicative/threshold-based (`num_bins == 12,288 AND collision_prob < 0.00083`), which a disjoint linear model in z-scored 6D coordinates cannot cleanly separate without interaction terms (`log2(num_bins) * collision_prob`), especially alongside noisy `jsd_prev` in feature slot 4.

---

## 5. Drift Detection Analysis (`seed=2`, `N = 2^20`, Raw CSVs)

Inspecting all `20` `(num_bins × workload)` blocks (`40` chunks each = `800` chunks) in `experiments/results/raw/gpu_timings_*seed2*.csv` against the seed-1 calibrated JSD thresholds (`0.0989`, `0.2299`, `0.3411`, `0.4230`):

| Bin Count (`Threshold`) | Stationary Workloads (`uniform`, `moderate`, `extreme`) Drifts | `scheduled_dynamic` Drifts vs. Oracle Changes | `rotating_dynamic` Drifts (`jsd_med`) vs. Oracle Changes | Total Drifts / Strategy-Relevant Oracle Changes |
|---|---:|---:|---:|---:|
| `256` (`0.0989`) | `0 / 120` | `3 / 40` vs. **`0`** (`Arm 1` 40/40) | **`39 / 40`** (`0.6103`) vs. **`0`** (`Arm 1` 40/40) | `42` / **`0`** |
| `4,096` (`0.2299`) | `0 / 120` | `3 / 40` vs. **`0`** (`Arm 1` 40/40) | **`39 / 40`** (`0.6039`) vs. **`0`** (`Arm 1` 40/40) | `42` / **`0`** |
| `8,192` (`0.3411`) | `0 / 120` | `3 / 40` vs. **`0`** (`Arm 1` 40/40) | **`39 / 40`** (`0.6129`) vs. **`0`** (`Arm 1` 40/40) | `42` / **`0`** |
| `12,288` (`0.4230`) | `0 / 120` | `3 / 40` vs. **`1`** (chunk `10` only) | **`39 / 40`** (`0.6194`) vs. **`0`** (`Arm 1` 40/40) | `42` / **`1`** |
| **Total (`800` chunks)** | **`0 / 480`** | **`12 / 160` vs. `1`** | **`156 / 160` vs. `0`** | **`168` / `1` (`0.60%`)** |

**Key Diagnostic Insights:**
1. **Detection Delay:** On `scheduled_dynamic` boundaries (`chunks 10, 20, 30`), consecutive-chunk `jsd_prev` fires with `0`-chunk delay **by construction** (`[0, 0, 0]` in `replay_seed1_tuning_params.csv`, `0` triggers on stationary chunks `1..9, 11..19, 21..29, 31..39`).
2. **True Distribution Shifts That Are GPU-Performance-Irrelevant:** We do **not** mislabel `rotating_dynamic` triggers as false positives of *statistical* distribution drift—the hot bin genuinely moves by `stride = 25` every chunk, yielding `jsd_prev ≈ 0.60–0.62`. However, CUDA atomic/shared-memory contention depends on the **sorted frequency / collision profile** (`collision_prob`, `max_bin_share`), which is **invariant to bin permutation**. Therefore:
   - `156 / 168` (`92.9%`) of JSD events occur on `rotating_dynamic` where `Arm 1` remains optimal on `160/160` chunks.
   - `11` more JSD events occur on `scheduled_dynamic` where no optimal-arm transition occurs (`256/4096/8192` bins, plus `chunks 20, 30` @ `12,288` bins between `moderate_skew` and `extreme_skew`).
   - Only **1 of 168** (`0.60%`) within-workload triggers corresponds to a real change in best GPU strategy!
3. **`scheduled_dynamic` (`12,288` bins) Self-Sabotage:** At chunk `10` (`uniform -> moderate_skew`), `Arm 0 -> Arm 1` *is* needed, yet JSD also fires at chunks `20` and `30` (both `Arm 1`), triggering `decay + alpha_boost` (`86.4%` error during boost windows in `scheduled_dynamic`), dragging `DriftAware` accuracy to **`36.1%`** vs. `rule_based`'s **`97.5%`**.

---

## 6. Strategy Switching Analysis

| Setting (`Scope`) | Variant | Mean Switches (`[min, max]`) | `rotating_dynamic` Switches (In Boost) | Switch Outcome Quality (`Improved` vs `Worsened` wrt Current Chunk Kernel) |
|---|---|---:|---:|---|
| `bins_256` (`kernel`) | `rule_based` | **`0.0`** `[0, 0]` | `0.0` | Optimal (`Arm 1` locked) |
| `bins_256` (`kernel`) | `full_driftaware` | `27.5` `[15, 68]` | `2.8` (`2.8`) | `14.0` improved vs `13.4` worsened (`~51% / 49%` churn) |
| `bins_12288` (`kernel`) | `rule_based` | **`3.0`** `[3, 3]` | `0.0` | Exact transitions at `uniform <-> skewed` boundaries only |
| `bins_12288` (`kernel`) | `full_driftaware` | `54.3` `[40, 66]` | **`24.9`** (`24.8`) | `29.5` improved vs `24.8` worsened (rotating: `12.8` vs `12.1` oscillation) |
| `pooled` (`kernel`) | `rule_based` | **`4.0`** `[4, 4]` | `0.0` | Exact transitions at `12,288` crossover boundaries only |
| `pooled` (`kernel`) | `full_driftaware` | `201.5` `[153, 271]` | **`55.6`** (`54.5`) | `104.0` improved vs `97.5` worsened (`201.5` vs `64.1` switches when JSD disabled) |
| `pooled` (`e2e_colab`) | `full_driftaware` | `231.6` `[130, 322]` | **`72.1`** (`70.9`) | `119.4` improved vs `112.2` worsened (`~51.6% / 48.4%` pure ping-ponging) |

**Switching Conclusions:**
- **Boost-induced churning:** In `rotating_dynamic`, **98%–100%** of switches occur inside `_boost_remaining > 0` windows, and roughly **half of all switches worsen kernel execution time** (`~50/50` improved vs. worsened), adding exploration regret without converging.
- **Unmeasured Live Switching Cost:** All replay figures above assume **`0.0 ms`** CUDA kernel-switching penalty (`adaptive_controller.py:5–7`). In live CUDA deployment, `201.5–231.6` strategy switches (vs. `3–4` for `rule_based`) could incur additional unmeasured instruction-cache coldness and kernel-dispatch stalls. *(Note: `da_init` pre-allocates `d_hist` and `d_partials` upfront in [histogram_api.cu](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/src/cuda/histogram_api.cu#L115-L128), so `cudaMalloc` switching overhead is zero.)*

---

## 7. Host CPU Overhead vs. GPU Margin Decomposition

### 7.1 Component Cost Breakdown (`N = 2^20`, steady-state medians excluding chunk `0`)

| Source / Hardware | Variant | `feat_extract (ms)` | `jsd (ms)` | `ctx+select (ms)` | `update (ms)` | `Total CPU (ms)` | `GPU Kernel Margin vs static_1 (ms/chunk)` | Ratio (`CPU / Margin`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Colab Xeon (`colab_host_overhead`, `256` bins) | `baseline_driftaware` | `0.5136` (`68.6%`) | *(in `sel`)* | `0.1759` (`23.5%`) | `0.0601` (`8.0%`) | `0.7488` | `0.0000` (`bins=256`) | $\infty$ |
| Colab Xeon (`gpu_timings`, `12,288` bins) | `feat_extract` alone | `1.4409` | — | — | — | `> 1.44` | `0.0188` (`12,288` avg) | `> 76×` |
| Local Intel CPU (`Phase 6`, `12,288` bins) | `baseline_driftaware` | `1.0684` (`45.5%`) | `1.0422` (`44.4%`) | `0.1190` (`5.1%`) | `0.0517` (`2.2%`) | `2.3483` | `0.0188` | `124.9×` |
| Local Intel CPU (`Phase 6`, `12,288` bins) | `opt_combined_exact` | `0.9522` (`49.5%`) | `0.8385` (`43.6%`) | `0.0369` (`1.9%`) | `0.0544` (`2.8%`) | `1.9229` | `0.0188` | `102.3×` |
| Local Intel CPU (`Phase 6`, `12,288` bins) | `opt_combined_gated` | `0.0` (med) | `0.0` (med) | `0.0004` (med) | `0.0` (med) | `0.6384` (mean) | `0.0188` | `34.0×` |
| Local Intel CPU (`Phase 6`, `12,288` bins) | `opt_rule_fast` | `0.3602` (`99.8%`) | `0.0` | `0.0007` (`0.2%`) | `0.0` | `0.3608` | `0.0188` | **`19.2×`** |

### 7.2 Algorithmic Contribution Summary (F3 Ablations + Phase 6)
- **Runtime Feature Extraction:** Essential *only* for `collision_prob` (`rule_based`). Computing entropy, variance, and dense JSD accounts for **`93.1%`** of `opt_combined_exact`'s CPU time at `12,288` bins (`1.7907` of `1.9229 ms`) without improving kernel accuracy over `collision_prob` alone.
- **LinUCB Contextual Selection (`no_jsd` vs `no_linucb`):** Net negative (`-5.50 to -12.97 ms` kernel regret; `-52.64 to -200.88 ms` E2E). Even Phase 6's `2.65×–3.22×` LinUCB matrix speedup (`select: 0.1154 -> 0.0358 ms`) saves `< 0.08 ms/chunk` and does not alter decisions.
- **JSD Drift Detection + Alpha Boost + Posterior Decay ([ablation_hooks_split.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/f3_ablation_seed2/ablation_hooks_split.csv)):**
  - `decay_gamma` helps online LinUCB recover at `12,288` bins (`no_alpha_boost`: `40.613 ms`, `68.87%` acc vs `no_hooks`: `43.164 ms`, `59.02%` acc).
  - `alpha_boost` **degrades performance**: disabling boost improves `12,288` bins (`41.100 -> 40.613 ms`, `62.13% -> 68.87%`, `54.3 -> 35.3` switches; paired 95% CI `[+0.243, +0.712]`) and `pooled` (`86.264 -> 84.220 ms`, `201.5 -> 168.1` switches).
- **Rule-Based Selection (`no_linucb` / `opt_rule_fast`):** Only component achieving positive value over `static_1` in `kernel_only` (`-3.734 ms` at `12,288` bins, `97.9%` acc; `-3.685 ms` pooled, `99.45%` acc).

---

## 8. Root Causes Ranked by Evidence Strength

1. **Host Python/NumPy Feature Extraction Overhead Exceeds Available Per-Chunk GPU Margin by `19×–125×` at `N = 2^20`** *(Strongest — Measured CPU + Measured T4 GPU + Replay)*: Even `opt_rule_fast` (`0.3608 ms/chunk`) exceeds the `0.0188 ms/chunk` kernel opportunity (`static_1 - oracle`), making end-to-end speedup over `static_1` physically impossible in Python on `N = 2^20`.
2. **2D Separable Problem Structure Favors Threshold Rules Over Cold-Start Online Linear Bandits** *(Strong — F2/F3 Paired Replay + Reconstructed Confusion Matrices)*: With `Arm 1` winning 100% at `256–8,192` bins and a single `collision_prob` cutoff separating `Arm 0` vs `Arm 1` at `12,288` bins, online `DisjointLinUCB` pays unavoidable cold-start exploration (`Arm 0 = 0.74 ms/pull` at `256` bins, `24.7%–27.0%` `Arm 2` over-selection).
3. **Label-Sensitive JSD Triggers Performance-Irrelevant Drifts & `alpha_boost` Churn** *(Strong — Raw `seed=2` JSD Analysis + F3 Hook-Split Ablations)*: `167 / 168` (`99.4%`) within-workload JSD triggers occur without an oracle GPU-arm change (`156` on `rotating_dynamic`), locking `alpha_boost` ON and causing `~50/50` ping-ponging (`201.5–231.6` switches).
4. **Reward Compression Under E2E Cost-Aware Normalization (`RewardNormalizer`)** *(Strong — Exact Mathematical Audit + Reconstructed Confusion Jump)*: Adding `0.7488 ms` constant CPU cost inside `-ln(kernel_ms + cpu_ms)` shrinks Arm 1 vs Arm 2 reward contrast `3.55×` (`0.1319 -> 0.0372`), increasing `Arm 2` errors from `27.0%` to `42.3%` at `256` bins.
5. **Non-Stationary `RunningStandardizer` Shifts & Uncalibrated `bypass_cutoff = 256`** *(Moderate-Strong — Code Audit + Phase 6 Microbenchmarks)*: Global Welford updates invalidate earlier standardized contexts across concatenated workloads; meanwhile `rule_bins_cutoff = 256` prevented Phase 6 `low_bins_bypass` from firing (`0.0%` bypass).

---

## 9. Proposed Improvements Ranked by Expected Research Value

*(Conceptual design proposals — **NOT** implemented here.)*

| Rank | Improvement | 1. Identified Problem | 2. Proposed Solution | 3. Expected Benefit | 4. Potential Trade-Offs | 5. Experimental Validation |
|---:|---|---|---|---|---|---|
| **1** | **Reduced On-Device / C++ Telemetry (`collision_prob` Strided Sketch)** | Host Python+NumPy subsampling (`0.30–1.44 ms`) is `16×–77×` slower than GPU kernel savings (`0.0188 ms`) | Compute a lightweight CUDA warp-level strided `2^14` collision/entropy sketch on `d_input` already resident on GPU after `da_upload_chunk` (or C/SIMD `bincount` on host) | Drops telemetry from `0.36–1.44 ms` to `~0.01–0.03 ms` range (hypothesis), enabling true E2E speedup on `N >= 2^20`–`2^22` | Adds scalar D2H readback sync (`4–16 B`); deterministic stride risks aliasing periodic keys without random offset | Live Colab T4 E2E time (`--live-gpu`) vs `static_1` across `seeds 2..6`, `N ∈ {2^20, 2^22}`, `{256..12288}` bins |
| **2** | **Hybrid Rule-Based + Contextual-Bandit Control (Regime Bypass + Warm-Start Prior)** | `DisjointLinUCB` loses `5.5–13.0 ms` exploring `Arm 0/2` in single-winner low-bin regimes and from cold-start (`b=0`) | Gate bandit activation on `num_bins >= calibrated_cutoff` (`Arm 1` bypass below cutoff with `<=` or `4096`), and warm-start or constrain LinUCB via `seed=1` priors / safe fallback to `rule_based` | Eliminates `~100%` of low-bin errors (`256–8,192` bins) and avoids catastrophic cold-start `Arm 0` pulls (`-5 ms` saving at `256` bins) | Relies on `seed=1` bin crossover holding on new GPUs unless re-probed periodically | Compare hybrid vs `opt_rule_fast`, `static_1`, and `opt_exact` on held-out `seeds 2..6` and newer GPU architectures |
| **3** | **Contention-Metric Drift Gating (Permutation-Invariant) Instead of Label JSD** | Bin-label JSD fires `156` times on `rotating_dynamic` (`0` oracle changes) and misses invariance of GPU contention | Trigger drift only on **permutation-invariant contention shifts** (`|Δcollision_prob|`, `|Δeffective_active_bins|`, `|Δentropy|` or sorted-histogram JSD) | Eliminates `99%` of unnecessary triggers on `rotating_dynamic` while keeping `0`-chunk response on abrupt `scheduled_dynamic` skew changes | Could miss a shift if two regimes happen to share identical collision statistics yet differ in memory coalescing | Ablate sorted/collision drift vs label JSD on `rotating_dynamic`, `scheduled_dynamic`, and adversarial equal-entropy workloads |
| **4** | **Remove E2E Additive CPU Offset Inside `RewardNormalizer` & Fix Coordinate Scaling** | Adding `0.7488 ms` inside `-ln(...)` compresses Arm 1–Arm 2 reward contrast `3.55×`, inflating `Arm 2` picks to `42.3%` | Compute bandit reward from **relative kernel latency** (or net latency savings `-(kernel_ms + delta_switch_ms)` with calibrated reference bounds) and lock/bound context scaler from `seed=1` | Restores clean separation between `Arm 1` and `Arm 2` and keeps context coordinates stationary across workloads | Kernel-only reward ignores per-arm dispatch/CPU differences if arms had unequal host launch costs | Replay + live E2E accuracy and regret vs `RewardNormalizer(e2e)` on `bins_256` and `pooled` |
| **5** | **Replace Fixed `alpha_boost` Churn with Confidence-Gated Exploration (`decay` + Hysteresis)** | Fixed `alpha_boost_chunks=5` degrades `12,288` bins (`41.10 -> 40.61 ms` without boost) and switches `~50/50` | Disable blind `alpha_boost` (keep `decay_gamma` with cooldown), require switch margin > `estimated_switch_cost + hysteresis`, and gate exploration via posterior variance threshold | Removes post-drift oscillation (`-0.49 ms` kernel gain proven in F3) and prevents premature switches | Higher hysteresis can delay recovery by 1–2 chunks on subtle crossovers | Sweeps over hysteresis/decay on `seeds 2..6` measuring `switches`, `accuracy`, and live E2E |
| **6** | **More Informative Non-Linear / Interaction Context Features** | Linear `DisjointLinUCB` cannot represent `num_bins × collision_prob` crossover cleanly | Include `collision_prob * log2(num_bins)`, `effective_active_bins / num_bins` (`src/contention_estimator.py`), and `num_bins * collision_prob` contention ratio (`E[block_collisions]`) | Allows Ridge/LinUCB regression to fit the exact physics of shared-memory vs global-atomic crossover without `rule_based` hardcoding | Extra feature dimension slightly scales `d×d` covariance (`d=7` or `8`, tiny vs feature extract) | Compare 6D linear vs 7D/8D physics-informed context on multi-GPU/multi-workload kernel selection |
| **7** | **Drift-Triggered Decision Gating (Reconsider Only on Contention Shift or Bounded Cap)** | Blind `k=4` reuse (`opt_combined_gated_k4`) skips `119` checks but adds `+21.38 ms` kernel regret at `256` bins | Trigger full bandit/rule re-evaluation only when cheap contention probe shifts or after a higher cap in verified-stable stationary runs (coupled with low-bin bypass) | Cuts amortized decision frequency without losing `scheduled_dynamic` transition tracking | Still adds probe cost (`~0.30 ms` in Python) unless telemetry moves to CUDA/C++ | Pareto sweep of `interval` × `coll_jump_thresh` on live GPU & CPU-costed replay |
| **8** | **Adaptive / Confidence-Thresholded `update()` Frequency** | Updating `A_a, b_a` every chunk when uncertainty is tiny (`update = 0.05–0.06 ms`) adds steady overhead | Skip `bandit.update()` when `max_bonus < epsilon` in stationary regimes unless `drift_flag=True` | Saves `~0.04–0.06 ms/chunk` in stationary windows (`~3%–8%` of CPU cost) | **Low standalone leverage** (Phase 5 Audit Rank 6); unsafe if uncertainty threshold freezes `RewardNormalizer`/`Standardizer` too early | Ablate `max_uncertainty_for_skip` vs unconditional updates on `scheduled_dynamic` |

---

## 10. Experimental Plan for the Next Phase (Phase 8)

To conclusively test whether an improved DriftAware controller can outperform both `rule_based` and `static_1` **end-to-end**:
1. **Run Baseline Phase 6 Live GPU Validation First (No Code Changes Yet):** Execute `python experiments/run_phase6_benchmarks.py --live-gpu` on Google Colab Tesla T4 to establish true same-machine wall-clock E2E timings and live CUDA switching penalties (`static_1` vs `opt_rule_fast` vs `opt_combined_exact`).
2. **Collect Missing `N = 2^22 × 12,288` Raw GPU Data & Multi-Seed Streams (`seeds 2..6`):** Benchmark all 5 workloads + shuffled block streams across `N ∈ {2^20, 2^22}` and `bins ∈ {256, 4096, 8192, 12288}` on Colab T4 (plus a second GPU architecture such as L4/A100 if available, where shared-memory crossover boundaries differ from T4).
3. **Implement Top-Ranked Improvements (`1–4`) Behind Separate Experimental Flags:** Add GPU-side/C++ strided `collision_prob` sketch (`< 0.03 ms`), permutation-invariant contention drift detector, hybrid bin-bypass + physics-informed `6D/7D` features, and fixed reward/scaler handling.
4. **Statistical & Measurement Hygiene:**
   - Tune all cutoffs/thresholds strictly on **`seed=1`**.
   - Evaluate live cold consecutive-chunk E2E streams (no untimed per-chunk `warmup=5` masking switches) across **`n >= 5` independent seeds (`2..6`)** per workload (`25` independent stream observations, NOT repeat-sampling clones of one seed).
   - Report paired mean differences, `95%` paired bootstrap CIs, win counts out of `25` streams, true end-to-end throughput (`M elem/s`), strategy switches, and `100%` histogram correctness vs `np.bincount`.

---

## 11. Exact Files Inspected & Preservation Confirmation

### Inspected Files
- **Reports:** `PHASE6_OPTIMIZATION_IMPLEMENTATION_REPORT.md`, `PHASE5_PERFORMANCE_BOTTLENECK_AUDIT.md`, `F6_DATA_INVENTORY.md`, `F6_FINAL_ANALYSIS_REPORT.md`, `F5_REPRODUCIBILITY_REPORT.md`, `F4_CONTROLLER_VALIDATION_REPORT.md`, `experiments/results/f3_ablation_seed2/F3_FINAL_VALIDATION_REPORT.md`, `experiments/results/f3_ablation_seed2/F3_ABLATION_REPORT.md`, `experiments/results/f3_ablation_seed2/F3_FOLLOWUP_REPORT.md`
- **Source Code (Python & CUDA):** `src/config.py`, `src/feature_extractor.py`, `src/drift_detector.py`, `src/linucb.py`, `src/adaptive_controller.py`, `src/overhead_aware_controller.py`, `src/cuda/histogram_api.cu`, `src/cuda/global_atomic.cu`, `src/cuda/shared_histogram.cu`, `src/cuda/privatized_histogram.cu`
- **Experiment Scripts & Frontend Metadata:** `experiments/run_replay.py`, `experiments/run_f3_ablation.py`, `experiments/run_phase6_benchmarks.py`, `frontend/src/data/reconstructed_timelines.json`, `frontend/src/charts/ThroughputBarChart.tsx`, `frontend/src/pages/PerformanceLabPage.tsx`
- **Experimental CSVs & Metadata:** `experiments/results/raw/colab_host_overhead.csv`, `60` `experiments/results/raw/gpu_timings_*.csv` files (plus repeat-sampled lookups from `gpu_repeats_*.csv`), `experiments/results/processed/replay_main_results.csv`, `replay_ablations.csv`, `replay_seed1_tuning_params.csv`, `replay_sensitivity.csv`, `experiments/results/f3_ablation_seed2/ablation_seed2.csv`, `ablation_summary.csv`, `ablation_hooks_split.csv`, `exploratory_frozen_seed1_linucb.csv`, `f3_ci_comparisons.csv`, `ablation_configuration.json`, `experiments/results/phase6_optimized/phase6_replay_comparison.csv`, `cpu_microbenchmark_summary.csv`, `cpu_microbenchmark_paired.csv`, `cpu_microbenchmark_raw.csv`, `numerical_error_audit.csv`, `phase6_run_metadata.json`

### Preservation Confirmation
Confirmed via `git -C DriftAware-GPU status --short` immediately after writing `PHASE7_2_ROOT_CAUSE_ANALYSIS.md`: zero existing source files, CUDA files, raw/processed CSVs, F1–F6 reports, notebooks, frontend assets, or figures were modified, overwritten, or deleted.
