# F2 / F3 Final Statistical & Reproducibility Audit Report

> **Audit Scope:** Read-only statistical and reproducibility audit of the completed F2 and F3 (seed-2) experiments. No source code, controller implementations, tuned parameters, raw CSVs, or existing F2/F3 result files were modified or overwritten.

---

## 1. F2 Sensitivity Findings (`experiments/results/processed/replay_sensitivity.csv`)

### Stream Construction & Controller-State Carry-Over
In `src/adaptive_controller.py`:
- `build_chunk_records` concatenates `(num_bins, workload)` blocks in order into a single stream.
- `evaluate_policy_stream` carries controller state (`DisjointLinUCB.A`, `b`, `RunningStandardizer`, `RewardNormalizer`, and `sample_once`'s frozen arm) across workload boundaries.
- `sample_once` (`k = 3`) explores **once** at chunks `0, 1, 2` of the concatenated stream and freezes for the entire remainder.

### Sensitivity to Ordering & Fresh State (Seed 2, `kernel_only`, `repeat_sampled`)
1. **`sample_once` is highly sensitive to block ordering:**
   - Default pooled order (`256` bins first): `sample_once` sees `uniform` at `256` bins, freezes on **Arm 1**, and achieves `77.575 ms` (`+0.596 ms` regret vs `best_fixed`).
   - Reversed pooled order (`12288` bins first) and `random_blocks_seed30` (where a `12288`-bin `uniform` block lands first): `sample_once` freezes on **Arm 0**, degrading to **`441.244 ms` (`+364.23 ms` regret)** and **`441.539 ms` (`+364.48 ms` regret)**.
   - `random_blocks_seed10` and `seed20` (non-`12288`-uniform first): `77.705 ms` and `78.188 ms`.
2. **`rule_based` and `driftaware_full_curr` are ordering-robust in pooled replay:**
   - `rule_based`: `-3.40 ms` to `-3.73 ms` regret (`99.2%–99.6%` accuracy) across all 4 sensitivity orderings.
   - `driftaware_full_curr`: `87.89 ms` to `91.01 ms` (`+10.83 ms` to `+13.97 ms` regret, `70.9%–76.2%` accuracy).
3. **Per-workload fresh controller state (`bins_256_at_2p20`, `bins_12288_at_2p20`):**
   - At `12288` bins, on `scheduled_dynamic` (the only single workload with an internal Arm 0 ↔ Arm 1 crossover), fresh-state `sample_once` incurs `+9.699 ms` regret (`19.0%` acc), `rule_based` achieves **`-0.563 ms` (`95.5%` acc)**, and `driftaware_full_curr` incurs `+1.068 ms` (`54.4%` acc).
   - **Headline evidence rule:** Because `sample_once`'s low pooled regret (`+0.596 ms`) is an artifact of `256` bins appearing first, **pooled `sample_once` results MUST NOT be used as headline evidence** without citing the ordering sensitivity (`+0.60 ms` to `+364.48 ms`).

---

## 2. Confidence Interval Methodology Audit

Inspected `src/adaptive_controller.py` (`bootstrap_mean_ci`), `experiments/run_f3_ablation.py`, and `experiments/run_f3_followup.py`:
- **Construction method:** Percentile bootstrap (`n_boot = 1000`, `seed = 0`, `ci = 0.95`, quantiles `0.025` and `0.975`) over the `n_runs` summary values.
- **Sample count:** `n_runs = 30` for LinUCB variants (`5` replay seeds `0..4` × `6` tie-break permutations of `(0, 1, 2)`), and `n_runs = 5` for `no_linucb` (`rule_based`, deterministic policy over `5` repeat-sampling seeds).
- **Unit of independence (important caveat):** The 30 runs are **NOT** 30 independent workload seeds — all 30 runs evaluate on the **same single test workload stream (`seed = 2`)**. The 30 samples reflect variance from repeat-sampling RNG (`5` seeds) and tie-break ordering (`6` permutations) on `seed = 2`.
- **CI overlap vs formal testing:** Marginal CI overlap in `f3_ci_comparisons.csv` is descriptive only and is **not** a formal hypothesis test.

---

## 3. Paired Difference Results (30 Shared `(replay_seed, tie_break_order)` Runs, Seed 2)

Because all variants share the exact same `(replay_seed, tie_break_order)` keys on `seed = 2`, paired differences `A - B` were computed directly across the 30 shared runs (using `ablation_seed2.csv` + read-only calls to `_run_linucb_variant_on_records`):

| Setting | Scope | Comparison (`A - B`) | Mean Diff (ms) | 95% Paired Bootstrap CI | Excludes 0? |
|---|---|---|---:|---:|:---:|
| `bins_256_at_2p20` | `kernel_only` | `full - no_alpha_boost` | -0.1913 | `[-0.3595, -0.0481]` | True |
| `bins_256_at_2p20` | `kernel_only` | `full - no_decay` | -0.0224 | `[-0.0635, +0.0166]` | False |
| `bins_256_at_2p20` | `kernel_only` | `full - no_hooks` | -0.1790 | `[-0.3203, -0.0551]` | True |
| `bins_256_at_2p20` | `kernel_only` | `rule_based - full` | -5.5037 | `[-6.0796, -5.0196]` | True |
| `bins_256_at_2p20` | `e2e_with_colab_cpu` | `full - no_alpha_boost` | -0.0392 | `[-0.1399, +0.0453]` | False |
| `bins_256_at_2p20` | `e2e_with_colab_cpu` | `full - no_decay` | -0.0188 | `[-0.0528, +0.0176]` | False |
| `bins_256_at_2p20` | `e2e_with_colab_cpu` | `full - no_hooks` | -0.0693 | `[-0.1786, +0.0205]` | False |
| `bins_256_at_2p20` | `e2e_with_colab_cpu` | `rule_based - full` | -52.6435 | `[-53.2407, -52.0783]` | True |
| `bins_12288_at_2p20` | `kernel_only` | `full - no_alpha_boost` | +0.4869 | `[+0.2426, +0.7115]` | True |
| `bins_12288_at_2p20` | `kernel_only` | `full - no_decay` | -1.7437 | `[-2.0630, -1.3535]` | True |
| `bins_12288_at_2p20` | `kernel_only` | `full - no_hooks` | -2.0647 | `[-2.3841, -1.7315]` | True |
| `bins_12288_at_2p20` | `kernel_only` | `rule_based - full` | -6.9247 | `[-7.1547, -6.7199]` | True |
| `bins_12288_at_2p20` | `e2e_with_colab_cpu` | `full - no_alpha_boost` | +0.2041 | `[-0.1422, +0.5024]` | False |
| `bins_12288_at_2p20` | `e2e_with_colab_cpu` | `full - no_decay` | -1.9751 | `[-2.4882, -1.4925]` | True |
| `bins_12288_at_2p20` | `e2e_with_colab_cpu` | `full - no_hooks` | -2.1177 | `[-2.4864, -1.7712]` | True |
| `bins_12288_at_2p20` | `e2e_with_colab_cpu` | `rule_based - full` | -53.4010 | `[-53.6621, -53.1369]` | True |
| `pooled_all_bins_at_2p20` | `kernel_only` | `full - no_alpha_boost` | +2.0442 | `[+1.1993, +2.7977]` | True |
| `pooled_all_bins_at_2p20` | `kernel_only` | `full - no_decay` | +1.6591 | `[+0.0384, +2.8567]` | True |
| `pooled_all_bins_at_2p20` | `kernel_only` | `full - no_hooks` | +0.6762 | `[-1.3852, +2.6225]` | False |
| `pooled_all_bins_at_2p20` | `kernel_only` | `rule_based - full` | -12.9697 | `[-13.5079, -12.4881]` | True |
| `pooled_all_bins_at_2p20` | `e2e_with_colab_cpu` | `full - no_alpha_boost` | -1.1322 | `[-2.4517, +0.1323]` | False |
| `pooled_all_bins_at_2p20` | `e2e_with_colab_cpu` | `full - no_decay` | -0.3778 | `[-1.8047, +0.8793]` | False |
| `pooled_all_bins_at_2p20` | `e2e_with_colab_cpu` | `full - no_hooks` | -1.4417 | `[-3.2564, +0.3773]` | False |
| `pooled_all_bins_at_2p20` | `e2e_with_colab_cpu` | `rule_based - full` | -200.8777 | `[-201.9299, -199.8739]` | True |

*Note:* `rule_based` has 5 replay seeds and does not depend on `tie_break_order`, so each `rule_based` seed value was paired against the 6 tie-break runs sharing the same `replay_seed`.

---

## 4. Reproducibility & Preservation Verification

- **Seed-1 tuned parameters (`replay_seed1_tuning_params.csv`):** Unchanged.
- **F2 outputs (`replay_main_results.csv`, `replay_first_run_log.txt`, `replay_sensitivity.csv`):** Unchanged.
- **F3 outputs (`ablation_seed2.csv`, `ablation_summary.csv`, `ablation_configuration.json`, `ablation_execution_log.txt`, `F3_ABLATION_REPORT.md`, `plots/*.png`):** Unchanged.
- **F3 follow-up outputs (`ablation_hooks_split.csv`, `exploratory_frozen_seed1_linucb.csv`, `f3_ci_comparisons.csv`, `F3_FOLLOWUP_REPORT.md`):** Present and readable.
- **Git status (`git status --short`):** Nothing staged or committed; only `M src/linucb.py` (from Step F2 `expected_dim=6` support) plus untracked F2/F3 scripts and result files.

---

## 5. Paper-Ready vs. Exploratory Results

| Category | Results | Suitability |
|---|---|---|
| **Paper-ready (primary)** | Setting (a) `256` bins & Setting (b) `12288` bins (`kernel_only` & `e2e_with_colab_cpu`), per-workload `scheduled_dynamic` crossover at `12288` bins, paired hook-split ablations at `12288` bins (`decay` helps, `alpha_boost` adds slight churn), and the honest negative end-to-end finding (`0.749 ms/chunk` Xeon CPU overhead > `0.019 ms/chunk` GPU gain) | Suitable as primary paper evidence |
| **Paper-ready (with caveat)** | Pooled setting (c) for `rule_based` & `driftaware_full_curr` | Suitable **only** with block-ordering sensitivity disclosed; **do not** cite default pooled `sample_once` (`+0.596 ms`) without its `+364.48 ms` reversed/shuffled failure |
| **Exploratory only** | `exploratory_frozen_seed1_linucb.csv` (defined post-hoc) and `no_runtime_feedback` (collapses to `tie_break_order[0]`) | Keep clearly labeled as exploratory / diagnostic only |
