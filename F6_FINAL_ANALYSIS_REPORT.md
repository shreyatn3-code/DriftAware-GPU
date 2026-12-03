# F6 — Final Data Analysis Report

> **Scope & Statistical Integrity:** This report synthesizes the measured Tesla T4 GPU benchmarks, Google Colab CPU overhead measurements, F2 trace-driven replay (`seed=1` tuning, `seed=2` evaluation), and F3 controlled ablations (`seed=2`). All figures are saved at 300 DPI in `experiments/results/f6_final/figures/`. No historical CSVs or tuned parameters were altered.

---

## 1. Experimental Dataset Description

The raw benchmark suite (`experiments/results/raw/`, 121 tracked CSV files, `0` missing values) evaluates five synthetic `int32` chunked workloads (`40` chunks per workload, `chunk_id = 0..39`) across two independent random seeds (`seed=1` for tuning/calibration, `seed=2` for held-out evaluation):
- **`uniform`**: Uniformly distributed bin indices (low collision probability).
- **`moderate_skew`**: Zipfian skew (`s = 0.8`).
- **`extreme_skew`**: Heavy Zipfian skew (`s = 1.5`).
- **`scheduled_dynamic`**: Four 10-chunk phases (`uniform` → `moderate_skew` → `extreme_skew` → `moderate_skew`) with abrupt regime transitions at chunks `10, 20, 30`.
- **`rotating_dynamic`**: Zipfian (`s = 1.2`) whose hot bin shifts continuously across chunks (`stride = 25`).

At the primary chunk size (`n_elements = 2^20 = 1,048,576`), four bin counts are evaluated (`num_bins` in `{256, 4096, 8192, 12288}`), plus scaling sweeps at `num_bins = 256` (`2^18` and `2^22` elements). Each `(workload, seed, chunk_id, arm)` configuration has `20` kernel repeats (`144,000` repeat rows total), and `100%` of the `7,200` timing rows pass correctness verification (`correct == True`).

In F2/F3 replay (`src/adaptive_controller.py`), three evaluation settings are constructed on `seed=2` at `N = 2^20`:
1. **`bins_256_at_2p20`** (200 chunks): Concatenated 5 workloads at `256` bins.
2. **`bins_12288_at_2p20`** (200 chunks): Concatenated 5 workloads at `12,288` bins.
3. **`pooled_all_bins_at_2p20`** (800 chunks): Concatenated 5 workloads across `{256, 4096, 8192, 12288}` bins.

---

## 2. Hardware and Software Setup

- **GPU Benchmark Hardware:** NVIDIA **Tesla T4** (Google Colab), Driver `580.82.07`, CUDA `13.0`, `block_size = 256`.
- **Three CUDA Strategies (`src/cuda/`):**
  - `Arm 0` (`global_atomic`): Direct global-memory `atomicAdd`.
  - `Arm 1` (`shared_histogram`): Block-level shared-memory histogram + reduction.
  - `Arm 2` (`privatized_histogram`): Privatized histogram kernel.
- **Host CPU Overhead (`experiments/results/raw/colab_host_overhead.csv`):** Measured on Google Colab host CPU (Intel Xeon 2.00 GHz). Excluding `chunk_id = 0` warm-up outlier (`4.987 ms`), steady-state medians are:
  - Feature extraction (`2^14` subsample): **`0.5136 ms`**
  - `DisjointLinUCB.select_arm`: **`0.1759 ms`**
  - `DisjointLinUCB.update`: **`0.0601 ms`**
  - Total per-chunk decision overhead (`total_decision_ms_colab`): **`0.7488 ms`**
- **Local Replay & Validation Environment:** Python `3.10+` (`numpy`, `pandas`, `scipy`, `matplotlib`, `pytest`), `72` passing tests in `tests/`.

---

## 3. Main Performance Findings

1. **Bin-Count Scaling and Strategy Crossover (`01_strategy_time_vs_bins.png`, `02_kernel_only_strategy_comparison.png`, `11_strategy_crossover_analysis.png`):**
   - At `256`, `4,096`, and `8,192` bins (`N = 2^20`, `seed=2`), **`Arm 1` (`shared_histogram`) is the fastest kernel across all 5 workloads** (e.g., at `256` bins, mean chunk kernel time is `0.0442 ms` for Arm 1 vs. `0.0631 ms` for Arm 2 and `0.7416 ms` for Arm 0).
   - At **`12,288` bins**, a clear **strategy crossover** emerges:
     - On `uniform` (low collision), **`Arm 0` (`global_atomic`) wins** (`0.1197 ms` vs. `0.1923 ms` for Arm 1 and `0.2062 ms` for Arm 2).
     - On `moderate_skew` (`0.3613` vs. `0.1921 ms`), `extreme_skew` (`0.8570` vs. `0.1796 ms`), `rotating_dynamic` (`0.6113` vs. `0.1855 ms`), and the skewed phases of `scheduled_dynamic`, **`Arm 1` wins**.
     - Consequently, `best_fixed` (`static_1`) is suboptimal on `12,288`-bin `uniform` chunks, leaving **`~3.73 ms` (`0.0187 ms/chunk`)** of kernel-only headroom across the 200-chunk `bins_12288_at_2p20` stream (`oracle_hindsight` = `34.15 ms` vs. `static_1` = `37.91 ms`).

2. **Controller Performance (`04_controller_cumulative_time.png`, `06_cumulative_regret_comparison.png`, `replay_main_results.csv`):**
   - **`rule_based` (seed-1 thresholds on `num_bins` and `collision_prob`) is the strongest `kernel_only` controller in every setting:**
     - `bins_256_at_2p20`: **`8.863 ms`** (`0.000 ms` regret vs. `best_fixed`, `100.0%` accuracy).
     - `bins_12288_at_2p20`: **`34.175 ms`** (**`-3.734 ms` regret**, beating `best_fixed` `37.909 ms` at `97.90%` accuracy).
     - `pooled_all_bins_at_2p20`: **`73.294 ms`** (**`-3.685 ms` regret**, beating `best_fixed` `76.979 ms` at `99.45%` accuracy).
   - **`driftaware_full_curr` (online 6D `DisjointLinUCB` + JSD hooks) does NOT beat `best_fixed` or `rule_based`:**
     - `bins_256_at_2p20` (`kernel_only`): `14.366 ms` (`+5.504 ms` regret, `69.47%` accuracy).
     - `bins_12288_at_2p20` (`kernel_only`): `41.100 ms` (`+3.190 ms` regret, `62.13%` accuracy).
     - `pooled_all_bins_at_2p20` (`kernel_only`): `86.264 ms` (`+9.285 ms` regret, `78.06%` accuracy).

---

## 4. Kernel-Only vs. End-to-End Interpretation

*(See `03_end_to_end_performance_comparison.png` and `08_controller_overhead_breakdown.png`.)*

There is a sharp, essential distinction between **GPU kernel-only time** and **end-to-end time (`e2e_with_colab_cpu`)**:
- In raw GPU `e2e_ms_median` (which includes H2D/D2H transfers), per-chunk GPU execution at `N = 2^20` is `~1.04–1.75 ms`, and the kernel-only margin gained by switching between Arm 0 and Arm 1 on `12,288`-bin `uniform` chunks is only **`~0.073 ms/chunk`** (`0.0187 ms/chunk` averaged over 200 chunks).
- Meanwhile, running feature extraction (`0.514 ms/chunk`) and LinUCB (`0.236 ms/chunk`) on the **Colab host CPU** adds **`0.749 ms/chunk`** (`149.76 ms` over 200 chunks; `599.05 ms` over 800 chunks). Even `rule_based` incurs `0.514 ms/chunk` (`102.73 ms` over 200 chunks) for host-side feature extraction.
- **Honest negative end-to-end finding:** In `e2e_with_colab_cpu`, **every adaptive controller — including `rule_based` (`+99.16 ms` at 12,288 bins, `+407.39 ms` pooled) and `driftaware_full_curr` (`+152.57 ms` at 12,288 bins, `+608.27 ms` pooled) — is slower than `static_1` (`best_fixed`)**.
- Amortizing decisions (`N = 5` or `N = 10`) cuts CPU overhead by `5×–10×` (e.g., `driftaware_amort_N10` drops `12,288`-bin `e2e_with_colab_cpu` from `393.93 ms` to `263.88 ms`), but reduces accuracy (`45.57%`) and still remains `+22.52 ms` behind `static_1` (`241.36 ms`).

---

## 5. Strategy-Selection Behaviour

*(See `05_per_chunk_strategy_timeline.png` — deterministic replay reconstruction using `seed=2` `scheduled_dynamic` records at `12,288` bins, frozen `seed=1` tuning parameters, `kernel_medians` / `median_only` timing mode, a fresh 40-chunk controller state, and tie-break order `(0,1,2)`; not the carried-over state from chunks 120–159 of the 200-chunk stream.)*

On `scheduled_dynamic` at `12,288` bins (`seed=2`), the true optimal arm is `Arm 0` on chunks `0..9` (`uniform`) and `Arm 1` on chunks `10..39` (skewed phases):
- **`rule_based`** tracks the `collision_prob < 0.000830` boundary cleanly, switching at chunk `10` with near-oracle accuracy (`95.5%` on fresh-state `scheduled_dynamic`, `97.9%` overall at `12,288` bins).
- **`driftaware_full_curr`** starts from an uninformative prior (`A_a = I, b_a = 0`) on the fresh 40-chunk slice, explores suboptimal arms (`Arm 2` and `Arm 0`) early and after drift triggers, achieving `62.13%` accuracy overall across the 200-chunk `bins_12288_at_2p20` stream (`54.42%` on repeat-sampled fresh-state `scheduled_dynamic`).

---

## 6. Regret and Adaptation Analysis

*(See `06_cumulative_regret_comparison.png`.)*

- **`rule_based` achieves negative regret vs. `best_fixed`** in `kernel_only` at `12,288` bins (`-3.734 ms`) and `pooled` (`-3.685 ms`), matching `oracle_hindsight` within `0.025 ms` and `0.009 ms`, respectively.
- **Online `DisjointLinUCB` pays unavoidable exploration regret** in short streams (`200` chunks) where the true decision boundary is a simple 2D threshold (`num_bins` + `collision_prob`).
- **`driftaware_full_lagged` (`1`-chunk lag):** At `12,288` bins, `lagged` (`40.927 ms`, `69.25%` acc) performs comparably to `curr` (`41.100 ms`, `62.13%` acc) because `scheduled_dynamic` phases last 10 chunks and static workloads are stationary.

---

## 7. Drift-Detection Findings

*(See `07_jsd_drift_timeline.png`.)*

Actual per-chunk `jsd_prev` values from `raw/gpu_timings_*seed2*.csv` explain both the strengths and side-effects of JSD-triggered adaptation:
- **Abrupt regime shifts (`scheduled_dynamic`):** `jsd_prev` spikes sharply at phase boundaries (`chunks 10, 20, 30`), crossing the seed-1 thresholds (`0.0989` at `256` bins; `0.4230` at `12,288` bins) with `0`-chunk detection delay (by construction of consecutive-chunk JSD).
- **Continuous rotation (`rotating_dynamic`):** Because the Zipfian hot bin shifts every chunk (`stride = 25`), `jsd_prev` remains **above threshold on nearly every chunk**, firing `168` drift events in `pooled_all_bins_at_2p20` and causing `driftaware_full_curr` to accumulate **`201.5` strategy switches** (vs. `64.1` for `no_jsd`).

---

## 8. F3 Ablation Findings with Statistical Caveats

*(See `09_f3_ablation_with_ci.png`, `ablation_summary.csv`, `ablation_hooks_split.csv`, and `F3_FINAL_VALIDATION_REPORT.md`.)*

> **Statistical Caveat:** F3's `n_runs = 30` LinUCB runs (`5` replay seeds × `6` tie-break orders) all evaluate on the **same single `seed=2` test stream** — they are **not** 30 independent workload realizations. Marginal CI overlap is descriptive only; we therefore report **paired 95% bootstrap CIs** computed across the 30 shared `(replay_seed, tie_break_order)` keys.

Key findings (`kernel_only`):
1. **Removing JSD hooks (`no_jsd` / `no_hooks`) vs. `full_driftaware`:**
   - At **`12,288` bins**, `full_driftaware` (`41.100 ms`) outperforms `no_hooks` (`43.164 ms`): paired diff `full - no_hooks = -2.0647 ms` (`95% CI [-2.3841, -1.7315]`, excludes `0`).
   - Splitting the two hooks (`ablation_hooks_split.csv`) reveals **posterior decay (`decay_gamma`) drives this gain**: `no_alpha_boost` (decay only) reaches **`40.613 ms`** (`68.87%` acc), outperforming `full_driftaware` (`full - no_alpha_boost = +0.4869 ms`, `95% CI [+0.2426, +0.7115]`), whereas `no_decay` (boost only) degrades to `42.843 ms` (`full - no_decay = -1.7437 ms`, `95% CI [-2.0630, -1.3535]`).
   - At **`256` bins**, the difference is tiny (`full - no_hooks = -0.1790 ms`, `95% CI [-0.3203, -0.0551]`), and in **`pooled`**, `full - no_hooks = +0.6762 ms` (`95% CI [-1.3852, +2.6225]`, includes `0`) because `alpha_boost` churn on `rotating_dynamic` offsets the `12,288`-bin gain.
2. **Replacing LinUCB with `rule_based` (`no_linucb`):** Beats `full_driftaware` in every setting (`rule_based - full`: `-5.5037 ms` at `256` bins, `-6.9247 ms` at `12,288` bins, `-12.9697 ms` pooled; all paired 95% CIs exclude `0`).
3. **Removing runtime feedback (`no_runtime_feedback`):** Degrades to `33.33%` accuracy and `0` switches (`56.656 ms` at `256` bins, `58.141 ms` at `12,288` bins, `204.856 ms` pooled) because un-updated `DisjointLinUCB` has `theta_a = 0` and locks onto `tie_break_order[0]`.

---

## 9. F2 Workload-Order Sensitivity Findings

*(See `10_workload_order_sensitivity.png` and `replay_sensitivity.csv`.)*

- **`sample_once` (`k = 3`) is severely fragile to block ordering in pooled replay:**
  - In the default pooled order (`256` bins first), `sample_once` observes `uniform` at `256` bins, freezes on `Arm 1`, and gets `77.575 ms` (`+0.596 ms` regret).
  - When `12,288`-bin `uniform` appears first (`pooled_reversed_bins` or `pooled_random_blocks_seed30`), `sample_once` freezes on `Arm 0` and collapses to **`441.244 ms` (`+364.23 ms` regret)** and **`441.539 ms` (`+364.48 ms` regret)**.
  - Therefore, **default pooled `sample_once` (`+0.596 ms`) MUST NOT be cited as headline evidence** without disclosing its `+364.48 ms` ordering failure.
- **`rule_based` and `driftaware_full_curr` are ordering-robust:** `rule_based` stays between `-3.40 ms` and `-3.73 ms` regret (`99.2%–99.6%` acc), and `driftaware_full_curr` stays between `+10.83 ms` and `+13.97 ms` regret across all orderings.

---

## 10. Limitations and Threats to Validity

1. **Trace-driven replay:** Excludes real CUDA strategy-switching costs (workspace allocation, stream sync, instruction-cache coldness).
2. **Host-side CPU overhead dominates:** `0.749 ms/chunk` (`0.514 ms` feature extraction) on Colab Xeon CPU exceeds the `~0.019 ms/chunk` GPU kernel savings at `N = 2^20`.
3. **Single test seed (`seed=2`) and single GPU (`Tesla T4`):** All F3 CIs reflect repeat-sampling and tie-break variance on one `seed=2` stream, not multi-seed generalization or multi-GPU architectures.
4. **F4 test coverage caveat:** As noted in the F4 audit (`PARTIAL`), `test_no_future_chunk_leakage_current_and_lagged_modes` tests `evaluate_policy_stream` on a 5-chunk prefix and a manual `DisjointLinUCB` loop rather than calling `evaluate_policy_stream` directly on a full 10-chunk future-corrupted stream.
5. **Exploratory `frozen_seed1_linucb`:** Defined post-hoc; fails at `12,288` bins (`66.94 ms`) and `pooled` (`204.30 ms`) because frozen weights reflect only the final regime of `seed=1`.

---

## 11. Research Claims Supported by Evidence

- **Supported:** CUDA histogram strategy performance exhibits a genuine **bin-count and skew-dependent crossover** on Tesla T4 (`shared_histogram` dominates at `256–8,192` bins; `global_atomic` wins on low-collision `uniform` at `12,288` bins).
- **Supported:** A simple **two-threshold `rule_based` selector** (`num_bins` + `collision_prob`) beats `best_fixed` in `kernel_only` (`-3.734 ms` at `12,288` bins, `-3.685 ms` pooled) and outperforms online `DisjointLinUCB` on these streams.
- **Supported:** **Posterior decay (`decay_gamma`)** measurably improves `DisjointLinUCB` across `12,288`-bin regime transitions (`-1.744 ms` paired diff vs. `no_decay`), whereas unguarded `alpha_boost` causes excessive switching (`201.5` switches) under continuous rotation.
- **Supported:** Under **Colab-host CPU feature extraction (`0.514 ms/chunk`)**, no tested adaptive controller beats `best_fixed` **end-to-end** at `N = 2^20`.

---

## 12. Claims Requiring Further Experiments

- **End-to-end speedup via GPU-fused feature extraction:** Requires implementing and benchmarking GPU-side/fused collision/JSD estimation on live CUDA streams (not yet implemented).
- **Generalization across multiple independent workload seeds and GPU architectures:** Requires running `seed >= 3` and benchmarking on newer GPUs (e.g., Ampere/Hopper).
- **Benefit of contextual bandits over static rules in high-dimensional or non-stationary cost landscapes:** Requires workloads where the optimal strategy boundary cannot be captured by a 2D (`num_bins`, `collision_prob`) threshold.
