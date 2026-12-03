# Phase 5 — Deep Performance Bottleneck Audit & Optimization Design

> **Audit Scope & Strict Preservation:** This document is a **read-only architectural and performance bottleneck audit** of the DriftAware GPU controller and execution pipeline. No Python source modules, CUDA kernels, raw CSVs, F1–F6 reports, notebooks, frontend code, or git state were modified, executed for new GPU benchmarks, or staged.

---

## 1. Executive Summary

Independent verification of `experiments/results/raw/colab_host_overhead.csv`, `experiments/results/raw/gpu_timings_*.csv`, `experiments/results/processed/replay_main_results.csv`, and the Python/CUDA source code confirms why adaptive control currently loses end-to-end despite beating fixed baselines in `kernel_only` execution:

1. **Verified Baseline Overhead vs. Kernel Margin (`N = 2^20`, `12,288` bins):**
   - In `colab_host_overhead.csv` (steady-state medians excluding `chunk_id == 0` warm-up outlier `4.9872 ms`), host decision overhead totals **`0.7488 ms/chunk`** (`0.5136 ms` feature extraction + `0.1759 ms` selection + `0.0601 ms` update).
   - Meanwhile, across the 200-chunk `bins_12288_at_2p20` stream (`repeat_sampled`, `kernel_only`), `oracle_hindsight` (`34.150 ms`) improves over `best_fixed` (`static_1`: `37.909 ms`) by **`3.759 ms` total (`0.0188 ms/chunk` average)**, and `rule_based` (`34.175 ms`) improves by **`3.734 ms` (`0.0187 ms/chunk` average)** — driven by the `50` low-collision uniform chunks where Arm 0 beats Arm 1 by `~0.067–0.076 ms/chunk`.
   - Consequently, **`0.7488 ms/chunk` CPU overhead exceeds the average kernel saving by ~40×**.

2. **Two Critical Hidden Findings Uncovered by Source Audit:**
   - **Finding A — Feature extraction scales strongly with `num_bins`, reaching `1.441 ms` at `12,288` bins:** Although `colab_host_overhead.csv` recorded `0.5136 ms` at **`num_bins = 256`** (`context_dim = 5`, no hooks), actual `feat_extract_ms_colab` logged in `gpu_timings_*_seed2.csv` (`N = 2^20`) increases `2.4×` with bin count: `0.5990 ms` (`256` bins), `0.8808 ms` (`4,096` bins), `1.2478 ms` (`8,192` bins), and **`1.4409 ms` (`12,288` bins)**. Downstream histogram entropy, variance, and JSD passes in `src/validate_data.py` run in $O(\text{num\_bins})$ with ~15+ temporary array allocations and three `np.log2` passes per chunk.
   - **Finding B — Sub-`0.018 ms` Mathematical Break-Even Wall at `N = 2^20`:** Even a `10×` speedup of the Python controller (`0.749 ms -> 0.075 ms/chunk`) would still accumulate `15.0 ms` of overhead over 200 chunks, erasing the `3.759 ms` kernel gain. True end-to-end superiority at `N = 2^20` requires **either** `< ~0.018 ms/chunk` amortized controller cost (e.g., skipping telemetry on `num_bins < cutoff` or via fast C/CUDA-side statistics + conditional gating) **or** GPU-resident subsampled feature checks overlapped/tested at larger chunk sizes (`N >= 2^22`) where kernel time savings scale with `N` while subsample feature cost remains $O(1)$ in `N`.

---

## 2. Current Architecture and Execution Flow

Three distinct execution paths exist in the repository:

1. **Colab GPU Data Collection Path (`src/build_colab_notebook.py` -> `src/cuda_harness.py` -> `src/cuda/histogram_api.cu`):**
   - For each chunk (`40` chunks/workload), Python calls `extract_subsample_features(chunk, num_bins, sample_size=2**14, ...)` on CPU.
   - Python calls `CudaHistogramRunner.upload_chunk(chunk)` (`cudaMemcpy` H2D), `run_randomized_arm_benchmark` (`warmup=5`, `repeats=20` across Arms 0, 1, 2 via `da_run_arm`), and `download_hist()` (`cudaMemcpy` D2H) with `np.bincount` equality verification.

2. **Colab CPU Host Overhead Measurement Path (`colab_gpu_benchmark.ipynb` Cell 8 -> `experiments/results/raw/colab_host_overhead.csv`):**
   - Instantiates `DisjointLinUCB(alpha=0.8, reg_lambda=1.0, standardize=True)` (default `context_dim=5`, `enable_alpha_boost=False`, `enable_decay=False`), `JSDDriftDetector(threshold=0.097082)`, `RewardNormalizer(use_running_bounds=True)`.
   - Loops 40 chunks of `scheduled_dynamic` at `num_bins=256`, `N=2^20` (`seed=1`):
     1. Calls `extract_subsample_features` -> records `feat_extract_ms_colab`.
     2. Times `detector.update(...)` + `bandit.select_arm(feat, drift_flag=drift_flag)` -> records `select_ms_colab`.
     3. Times `reward_norm.compute_reward(...)` + `bandit.update(arm, r)` -> records `update_ms_colab`.

3. **Offline Trace-Driven Replay Engine (`experiments/run_replay.py` -> `src/adaptive_controller.py` -> `evaluate_policy_stream`):**
   - Consumes pre-measured `kernel_medians`, `e2e_medians`, `repeat_lookup`, and context features from `gpu_timings_*.csv` and `gpu_repeats_*.csv`.
   - For `policy="rule_based"`, evaluates `nb >= rule_bins_cutoff and collision_prob < rule_coll_cutoff` and charges flat `overhead_dict["feat_extract_ms_colab"]` (`0.5136 ms`) when `charge_overhead=True`.
   - For `policy.startswith("driftaware")`, builds 6D context vector `build_replay_context_6d(feat_src)`, computes `drift_flag = jsd_val > thresh`, calls `bandit.select_arm`, observes `k_arms[arm]`, computes bounded log reward `reward_norm.compute_reward`, calls `bandit.update(arm, reward, context=build_replay_context_6d(feat_src))`, and charges flat `overhead_dict["total_decision_ms_colab"]` (`0.7488 ms`) on `is_decision_step`.

---

## 3. Exact Source Files and Function Names Inspected

| File | Exact Functions / Classes Inspected | Role in Execution Pipeline |
|---|---|---|
| `src/feature_extractor.py` | `_resolve_rng`, `extract_chunk_features`, `extract_subsample_features`, `ChunkFeatureExtractor` (`observe`, `extract`, `get_lagged_context`) | Subsampling (`2^14`), feature dict construction, wall-clock `extraction_time_ms` |
| `src/validate_data.py` | `compute_histogram`, `compute_probabilities`, `max_bin_share`, `shannon_entropy`, `normalized_entropy`, `collision_probability`, `_kl_divergence_base2`, `jensen_shannon_divergence` | `np.bincount`, normalization, entropy, collision, and base-2 JSD math |
| `src/contention_estimator.py` | `estimate_contention_from_probs` | Statistical atomic-contention proxy (`collision_prob`, `contention_score`, `effective_active_bins`) |
| `src/drift_detector.py` | `DriftResult`, `JSDDriftDetector` (`__init__`, `reset`, `update`), `calibrate_jsd_threshold` | Consecutive `jsd_prev` & sliding-window `jsd_ref` drift triggers |
| `src/linucb.py` | `build_raw_context`, `RunningStandardizer` (`std`, `transform`, `update`), `RewardNormalizer` (`compute_reward`), `SelectionInfo`, `DisjointLinUCB` (`_prepare_context`, `select_arm`, `update`, `apply_decay`) | 5D/6D context construction, Welford z-scoring, ridge regression UCB, drift hooks, bandit update |
| `src/adaptive_controller.py` | `load_colab_host_overhead`, `build_replay_context_6d`, `evaluate_policy_stream`, `fit_rule_based_on_seed1`, `tune_on_seed1` | Trace-driven replay, controller comparison, and seed-1 parameter fitting |
| `src/cuda_harness.py` | `CudaHistogramRunner` (`init`, `upload_chunk`, `run_arm`, `download_hist`, `free`), `run_randomized_arm_benchmark` | Python `ctypes` wrapper around `libdriftaware_hist.so` |
| `src/cuda/histogram_api.cu` | `da_init`, `da_upload_chunk`, `dispatch_arm`, `da_run_arm`, `da_download_hist`, `da_free` | CUDA buffer lifecycle, `cudaMemcpy`, `cudaMemsetAsync`, kernel dispatch, `cudaEvent` timing |
| `src/cuda/global_atomic.cu` | `global_atomic_kernel`, `launch_global_atomic_int32` | Arm 0 global-memory `atomicAdd` |
| `src/cuda/shared_histogram.cu` | `shared_histogram_kernel`, `check_shmem_limit`, `launch_shared_histogram_int32` | Arm 1 shared-memory accumulation + global merge |
| `src/cuda/privatized_histogram.cu` | `privatized_partial_kernel`, `reduce_partials_kernel`, `launch_privatized_histogram_int32` | Arm 2 per-block `d_partials` + reduction kernel |
| `src/build_colab_notebook.py` & `notebooks/colab_gpu_benchmark.ipynb` | Cell 4, Cell 5 (`run_benchmark_combination`), Cell 6 (L2 check), Cell 8 (host overhead) | Benchmark & host timing harness executed on Colab |
| `experiments/run_replay.py`, `experiments/run_f3_ablation.py`, `experiments/check_go_nogo.py` | `run_all_replay_experiments`, `run_ablation_variant`, `analyze_go_nogo` | Replay evaluation, ablations, and raw data gate |

---

## 4. Existing Overhead Measurements and Their Provenance

All figures below are separated strictly by measurement provenance and never combined across incompatible scopes:

### A. Measured Colab Intel Xeon CPU Timings (`experiments/results/raw/colab_host_overhead.csv`)
Measured on Google Colab Intel Xeon (2.00 GHz), `scheduled_dynamic`, `N = 2^20`, **`num_bins = 256`**, `sample_size = 2^14`, `40` chunks:
- **Warm-up Outlier (`chunk_id == 0`):** `feat_extract_ms_colab = 0.7353 ms`, `select_ms_colab = 4.1927 ms`, `update_ms_colab = 0.0592 ms`, `total_decision_ms_colab = 4.9872 ms` (first LAPACK `np.linalg.solve` / cache warm-up dominates `select_ms_colab`).
- **Steady-State Medians (`chunk_id == 1..39`, 39 rows):**
  - `feat_extract_ms_colab`: **`0.5136 ms`**
  - `select_ms_colab`: **`0.1759 ms`**
  - `update_ms_colab`: **`0.0601 ms`**
  - `total_decision_ms_colab`: **`0.7488 ms`** (mean `0.8190 ms`, IQR `[0.7059, 0.8202] ms`, min `0.6613 ms`, max `1.5151 ms`).

### B. Measured Colab CPU Feature Extraction Scaling (`experiments/results/raw/gpu_timings_*.csv`, `seed=2`, `N=2^20`, `arm=0`)
- `256` bins: median **`0.5990 ms`** (mean `0.6643 ms`)
- `4,096` bins: median **`0.8808 ms`** (mean `0.9392 ms`)
- `8,192` bins: median **`1.2478 ms`** (mean `1.2635 ms`)
- `12,288` bins: median **`1.4409 ms`** (mean `1.4626 ms`)

> **Provenance Caveat on Replay Costing (`replay_main_results.csv`):** `adaptive_controller.load_colab_host_overhead()` uses `colab_host_overhead.csv` (`256` bins) across **all** settings (`0.5136 ms` for `rule_based` and `0.7488 ms` for `driftaware`), which **underestimates** the true `12,288`-bin Python CPU feature-extraction overhead (`1.441 ms` measured in `gpu_timings_*.csv`). Additionally, Cell 8 in `colab_gpu_benchmark.ipynb` configured `DisjointLinUCB` with default `context_dim=5` and both drift hooks disabled, and line 429 passed `feat["jsd_prev"]` rather than a probability vector into `JSDDriftDetector.update`.

### C. Measured Tesla T4 GPU Timings (`experiments/results/raw/gpu_timings_*.csv`, `seed=2`, `N=2^20`)
- `256` bins median `kernel_ms`: Arm 0 = `0.7059 ms`, Arm 1 = `0.0392 ms`, Arm 2 = `0.0574 ms` (`e2e_ms`: `1.6971 / 1.0163 / 1.0322 ms`).
- `4,096` bins median `kernel_ms`: Arm 0 = `0.4282 ms`, Arm 1 = `0.0520 ms`, Arm 2 = `0.0721 ms` (`e2e_ms`: `1.4724 / 1.0355 / 1.0575 ms`).
- `8,192` bins median `kernel_ms`: Arm 0 = `0.3864 ms`, Arm 1 = `0.0964 ms`, Arm 2 = `0.1327 ms` (`e2e_ms`: `1.4275 / 1.0939 / 1.1304 ms`).
- `12,288` bins median `kernel_ms`: Arm 0 = `0.3623 ms`, Arm 1 = `0.1865 ms`, Arm 2 = `0.2063 ms` (`e2e_ms`: `1.4242 / 1.1866 / 1.2004 ms`).
- **PCIe H2D + Memset + D2H share (`e2e_ms - kernel_ms`):** `~0.98–1.06 ms/chunk` at `N = 2^20`.

### D. Replay-Derived Kernel Margins (`experiments/results/processed/replay_main_results.csv`)
- `bins_256_at_2p20` (`kernel_only`): `best_fixed` (`static_1`) = `8.8625 ms`, `oracle_hindsight` = `8.8625 ms` (**`0.000 ms` headroom**).
- `bins_12288_at_2p20` (`kernel_only`): `static_1` = `37.9093 ms`, `oracle` = `34.1504 ms` (**`3.7590 ms` headroom = `0.0188 ms/chunk`**), `rule_based` = `34.1751 ms` (**`-3.7342 ms` regret**), `driftaware_full_curr` = `41.0998 ms` (`+3.1904 ms` regret).
- `bins_12288_at_2p20` (`e2e_with_colab_cpu`): `static_1` = `241.3643 ms`, `oracle` = `237.7617 ms` (**`3.6026 ms` headroom = `0.0180 ms/chunk`**), `rule_based` = `340.5287 ms` (`+99.164 ms`), `driftaware_full_curr` = `393.9297 ms` (`+152.565 ms`).

### E. Local Windows Diagnostic Profiling (Relative Internal Hotspots Only — Not Colab Hardware Data)
Measured locally in memory during this audit (`N = 2^20`, `chunk_id = 1..39` medians) solely to identify which sub-operations inside Python cause the latency growth:
- At `num_bins = 256`: `feat_extract` = `0.6216 ms` (`sample+index` `0.2519 ms`, `bincount` `0.0862 ms`, `probs` `0.0091 ms`, `ent+coll+var+jsd` `0.1038 ms`); `JSDDriftDetector.update(p, is_probs=True)` = `0.2230 ms`; `select_arm` = `0.1380 ms`; `update` = `0.0598 ms`.
- At `num_bins = 12,288`: `feat_extract` = `1.2412 ms` (`sample+index` `0.1088 ms`, `bincount` `0.0724 ms`, `probs` `0.0344 ms`, **`ent+coll+var+jsd` = `1.0554 ms` (85% of extraction!)**); `JSDDriftDetector.update(p, is_probs=True)` = **`1.3055 ms`**; `select_arm` = `0.1091 ms`; `update` = `0.0426 ms`.
- For comparison, running only `np.bincount(sub, minlength=12288)` + `np.dot(h, h)` on a contiguous/strided slice took **`0.0654–0.1338 ms`** locally in Python.

### F. Currently Unmeasured Timings
- Consecutive-chunk CUDA strategy-switching latency in live deployment (e.g., cold instruction cache across Arm `0 <-> 1` transitions without the 5-repeat untimed `warmup`).
- Live deployed end-to-end stream latency running an integrated controller + CUDA kernel loop on `N = 2^20, 2^22` at `12,288` bins.
- GPU-side feature extraction kernel runtime (not implemented yet).
- Fine-grained hardware telemetry (SM occupancy, atomic stall cycles, memory bandwidth via Nsight).

---

## 5. Component-by-Component Bottleneck Analysis

### A. Feature Extraction (`src/feature_extractor.py`, `src/validate_data.py`, `src/contention_estimator.py`)
1. **Dead & redundant feature computations:** `extract_chunk_features` always computes `freq_variance = float(np.var(probs))` (`two-pass float64 array allocation`), even though neither `build_raw_context` (5D/6D LinUCB) nor `rule_based` uses `freq_variance`. Worse, `rule_based` uses **only `collision_prob`** (`num_bins` is already known), yet pays full entropy, variance, and JSD cost.
2. **$O(\text{num\_bins})$ bloat in `jensen_shannon_divergence` (`src/validate_data.py:96–121`):**
   - Re-normalizes `p_arr / p_sum` and `q_arr / q_sum` every call even when inputs from `compute_probabilities` already sum to `1.0`.
   - Allocates `m = 0.5 * (p_norm + q_norm)`, then inside `_kl_divergence_base2` allocates boolean masks `(p > 0) & (m > 0)`, fancy-indexed array slices `p[mask]` and `m[mask]`, `p[mask] / m[mask]`, `np.log2(...)`, and elementwise multiplication **twice** (~15 intermediate `12,288`-float64 arrays + 2 full boolean scans + 2 transcendental `log2` passes).
3. **$O(\text{num\_bins})$ bloat in `shannon_entropy` / `normalized_entropy` / `collision_probability`:**
   - `shannon_entropy` allocates `p > 0.0`, copies `nonzero = p[p > 0.0]`, runs a third `np.log2`, and `normalized_entropy` re-evaluates `np.log2(float(num_bins))` on every chunk.
   - `max_bin_share` and `collision_probability` operate on newly allocated `float64` `probs` rather than computing exact integer `hist.max()` and `np.dot(hist, hist)` (only scalar division by `N` and `N^2` needed!).
4. **Subsampling & validation overhead (`extract_subsample_features` + `compute_histogram`):**
   - `_resolve_rng` creates a fresh `np.random.default_rng(...)` PCG64 object per chunk, generates `2^14 = 16,384` `int64` random integers, and fancy-indexes `arr[indices]` (`16,384`-element copy).
   - `compute_histogram` converts `values` to `int64`, performs two full reduction passes (`arr.min()`, `arr.max()`), calls `np.bincount(arr, minlength=num_bins)`, and casts `.astype(np.int64)`.

### B. Drift Detection (`src/drift_detector.py`)
1. **Risk of double histogramming:** If `JSDDriftDetector.update(chunk, is_probs=False)` is called alongside `ChunkFeatureExtractor` (rather than passing `probs, is_probs=True`), `extract_subsample_features` runs **twice** per chunk.
2. **Sliding-window array allocation (`lines 179–180`):** Even with `is_probs=True`, `JSDDriftDetector.update` calls `np.mean(np.stack(list(self._ref_window), axis=0), axis=0)` every chunk (allocating a `(5, num_bins)` matrix at `12,288` bins = `492 KB`), then runs `jensen_shannon_divergence` **twice** (`jsd_prev` and `jsd_ref`), making `JSDDriftDetector.update` alone take **`~1.31 ms` locally at `12,288` bins** (exceeding `1.24 ms` feature extraction!). Note that `adaptive_controller.py` avoids `JSDDriftDetector.update` completely and checks `jsd_prev > threshold`, yet `colab_host_overhead.csv` did include a `detector.update` call inside `select_ms_colab`.

### C. Strategy Selection (`src/linucb.py`, `src/adaptive_controller.py`)
1. **Six `6×6` `np.linalg.solve` calls per chunk (`lines 403–410`):** Inside `for arm in range(3):`, `DisjointLinUCB.select_arm` calls `np.linalg.solve(A_a, b_a)` and `np.linalg.solve(A_a, x_t)` separately (factorizing the same `6×6` matrix twice per arm = 6 LAPACK dispatches/chunk). In Python/NumPy, each `np.linalg.solve` call carries ~15–25 µs of Python/C-API wrapper and validation overhead, dominating the ~216 FLOPs of `6×6` arithmetic.
2. **Repeated standardizer `std()` computation (`lines 88–94`):** `RunningStandardizer.transform` calls `self.std()` on every step, allocating `var`, `sqrt`, `where` arrays even though `mean` and `std` are constant until `update()`.
3. **Per-step object/array churn:** `build_raw_context` performs string dictionary lookups and allocates a new `float64` array; `select_arm` calls `x_t.copy()` for `SelectionInfo(..., standardized_x=x_t.copy())` and instantiates a `@dataclass` + `tuple(scores)`.

### D. Controller Updates (`src/linucb.py`, `src/adaptive_controller.py`)
1. **Redundant context rebuild & re-standardization:** In `adaptive_controller.py:402`, `bandit.update(arm, reward, context=build_replay_context_6d(feat_src))` constructs a fresh 6D array and passes it to `update`, which calls `_prepare_context` again even though `select_arm` already stored `self._pending_raw_x` and `self._pending_x` specifically for reuse (`lines 447–448`).
2. **Dense `outer` + symmetrization allocations (`lines 452–453`):** `np.outer(x_t, x_t)` allocates a `(6,6)` array and `0.5 * (A + A.T)` allocates two more `(6,6)` arrays even though $A_a + x_t x_t^T$ preserves symmetry.

### E. Runtime Execution (`src/cuda_harness.py`, `src/cuda/histogram_api.cu`, `src/cuda/*.cu`)
1. **Host-to-Device transfer dominates GPU E2E (`~0.98–1.06 ms` out of `~1.02–1.70 ms`):** Copying `4 MB` (`2^20 × 4B`) over PCIe (`da_upload_chunk`) dwarfs kernel runtime (`0.04–0.71 ms`). Computing subsample features on CPU forces Python to inspect the chunk **before** or **redundantly alongside** GPU execution instead of inspecting a `2^14` slice on-device once uploaded.
2. **Repeated `ctypes` buffer setup & synchronous CUDA event stalls:** Every `CudaHistogramRunner` call allocates `ctypes.create_string_buffer(512)` and `ctypes.c_double` / NumPy return arrays (`kernel_arr.astype(np.float64)`), while `da_upload_chunk`, `da_run_arm`, and `da_download_hist` invoke blocking `cudaEventSynchronize` (appropriate for isolated repeat benchmarking, expensive if used naively per chunk in a live stream).
3. **Zero `cudaMalloc` switching penalty inside `histogram_api.cu`, but unmeasured I-cache cost:** `da_init` pre-allocates both `d_hist` and `d_partials` (`256 × 12,288 × 4B = 12 MB`), so switching arms has no memory allocation overhead, though Arm 2 launches two sequential kernels (`privatized_partial_kernel` + `reduce_partials_kernel`) and Arm 1 uses dynamic shared memory (`49,152 B` at `12,288` bins — exact Tesla T4 per-block limit is `48 KB = 49,152 B` for static/default shared memory without `cudaFuncAttributeMaxDynamicSharedMemorySize` opt-in, which makes `12,288 × 4B = 49,152 B` sit right on the boundary!).

---

## 6. Optimization Opportunities Ranked by Expected Impact

Ordered from highest expected impact on true end-to-end performance to lowest/conditional:

### Rank 1: Conditional Decision & Feature Bypass / Stable-Regime Reuse (Items 8, 9, 10)
- **Target Operation:** Full `extract_subsample_features` + `select_arm` + `update` pipeline (`0.749–1.677 ms/chunk` combined).
- **Why Expensive:** Runs every single chunk unconditionally—even when `num_bins < rule_bins_cutoff` (where Arm 1 won 100% of `256/4096/8192`-bin chunks in T4 measurements) or when consecutive chunks show negligible distribution change (`jsd_prev << threshold`) or switching savings (`< 0.08 ms/chunk`) cannot recover decision cost (`> 0.75 ms`).
- **Expected Benefit:**
  - *Best-case theoretical ceiling (hypothesis):* Skipping decision/feature extraction on known-regime or stable windows (e.g., `N`-chunk gated re-check or early-exit when `num_bins` is in a single-winner regime on calibrated seed-1 curves, or gating switches via expected margin hysteresis) cuts amortized overhead proportionally (`1/K` chunks -> `< 0.02 ms/chunk` at `K >= 40` or `~0 ms` when static Arm 1 suffices).
  - *Existing evidence nuance:* Naive fixed amortization (`N=5, N=10` in F2 `replay_main_results.csv`) cut `e2e_with_colab_cpu` by `~30–33%` at `12,288` bins (`393.9 ms -> 263.9 ms`) **but** degraded `kernel_only` accuracy (`62.1% -> 45.6%`) because fixed blind intervals miss abrupt shifts at `[10, 20, 30]`. Cost-aware/drift-triggered gating must therefore avoid blind long intervals on dynamic streams.
- **Potential Correctness Risk:** Missing an abrupt distribution transition if re-check cadence is too sparse, or over-freezing like `sample_once` (whose catastrophic `+364.48 ms` block-order collapse proves blind freezing is unsafe). Switching hysteresis can cause sub-optimality if margin estimates are stale.
- **Changes Learning Algorithm?** **Yes** (modifies decision cadence, state update frequency, or action switching threshold).
- **Experimental Validation:** Compare against `N=1` (`full`), `N=5/10`, `rule_based`, and `best_fixed` across all 5 workloads, multi-seed streams, and reversed/shuffled block orderings using true E2E latency and transition delay.

### Rank 2: Moving Subsample Telemetry (`2^14`) to CUDA or C/C++ Extension & Fusing Into Upload (Items 2, 3, 4 + GPU Execution)
- **Target Operation:** `extract_subsample_features` (`0.514 ms` @ `256` bins, `1.441 ms` @ `12,288` bins on Colab Xeon) + `JSDDriftDetector`.
- **Why Expensive:** Python interpreter overhead + NumPy random index generation + 15+ temporary array allocations per chunk on CPU.
- **Expected Benefit (Hypothesis requiring Colab benchmark):** Once `chunk` is uploaded to GPU (`d_input` already resident for the histogram kernel), a lightweight CUDA `2^14`-stride partial histogram + reduction kernel can compute exact `collision_prob`, `entropy`, `max_bin_share`, and `jsd_prev` (or `collision_prob` alone for `rule_based`) directly on T4 in tens of microseconds (`~0.01–0.03 ms` estimated hypothesis), OR a tiny compiled C++/SIMD helper on pre-allocated `int32`/`float64` scratch buffers if chunk starts on host. Also eliminates double-histogramming when `is_probs=True` is reused across `feature_extractor` and `drift_detector`.
- **Potential Correctness Risk:** D2H readback of scalar features (`16–32 bytes`) still requires synchronization before host-side strategy dispatch unless strategy selection (`rule_based` or dot-product linear scoring) also runs on GPU. Floating-point `float32` vs `float64` accumulation precision differences must be bounded (`< 1e-6`).
- **Changes Learning Algorithm?** **No** (if computing the identical statistics; **Yes** only if switching random subsampling to deterministic strided sampling, which must be tested against periodic synthetic/adversarial patterns).
- **Experimental Validation:** Verify bit-close parity (`np.allclose` `< 1e-6`) with `src/validate_data.py` across all 5 workloads and measure true E2E runtime on T4 (`H2D + GPU feature + select + aggregation + D2H`).

### Rank 3: Single-Pass Sparse / Integer Histogram Metrics + Eliminating Dead `freq_variance` & Redundant JSD Work (Items 2, 3, 5)
- **Target Operation:** `extract_chunk_features`, `compute_histogram`, `compute_probabilities`, `shannon_entropy`, `normalized_entropy`, `collision_probability`, `jensen_shannon_divergence`.
- **Why Expensive:** `ent+coll+var+jsd` consumes **`~85%`** of `extract_subsample_features` at `12,288` bins (`1.055 ms` out of `1.241 ms` locally). Computing unused `freq_variance`, re-normalizing already normalized vectors, re-computing `log2(num_bins)`, validating min/max separately, and allocating 15+ dense `num_bins`-sized arrays (even when up to 90% of `12,288` bins are zero on skewed subsamples!) wastes cache and compute.
- **Expected Benefit (Hypothesis):**
  - Computing **only** `collision_prob` for `rule_based` (`np.bincount` + `np.dot(h, h) / N^2`) measured **`0.065–0.134 ms` locally** at `12,288` bins (~`9–19×` faster than `1.241 ms` full feature+JSD pass!).
  - For full 6D LinUCB: looping only over `nz = np.flatnonzero(hist)` (nonzero bins, typically `<= 16,384` and often `< 500` under heavy skew!), using pre-cached `inv_n`, `inv_log2_bins`, maintaining a running single `prev_probs` buffer without double normalization, and using pre-allocated scratch buffers eliminates most allocations and `log2` work.
- **Potential Correctness Risk:** Skipping min/max range validation (`0 <= val < num_bins`) risks out-of-bounds silent bugs if upstream inputs aren't validated (`np.bincount` supports negative errors cleanly, upper-bound `len(h) > num_bins` detects `>= num_bins` in $O(1)$ without a separate `arr.max()` scan!). Changing `p > 0` epsilon handling must preserve exact `JSD(P,P)=0` and `JSD=1` disjoint invariants tested in `tests/test_stage_c.py`.
- **Changes Learning Algorithm?** **No** (mathematically equivalent context vectors; omitting unused `freq_variance` only removes an unused dict key).
- **Experimental Validation:** Run full 72-test pytest suite + exact numerical equivalence checks (`atol=1e-12`) against `validate_data.py` and re-benchmark on Xeon/Colab.

### Rank 4: Incremental / Strided Sampling & Reusable RNG / Pre-Allocated Subsample Buffer (Items 1, 3, 4)
- **Target Operation:** `_resolve_rng`, `rng.integers(0, arr.size, size=2**14, dtype=np.int64)`, `arr[indices]` (`~0.11–0.25 ms` locally). Also rolling `JSDDriftDetector` sliding window (`np.stack` + `np.mean` at `0.2–1.3 ms`).
- **Why Expensive:** Instantiating a new `Generator` per chunk, drawing `16,384` `int64` integers, and copying elements into a new array; plus recomputing sliding window mean via `np.stack` every chunk.
- **Expected Benefit:** Reusing one seeded `Generator` (or precomputed index offset table / smaller `sample_size = 2^12` already supported by `drift_detector.py`), and maintaining an incremental running `ref_sum` vector in `JSDDriftDetector` (`ref_sum += probs - oldest_probs`, $O(\text{num\_bins})$ add/sub instead of `(5, num_bins)` stack+mean) eliminates `np.stack` and RNG setup overhead. Incremental **feature updates** across chunks (`Item 1`) *only* help if chunks overlap (sliding windows); for disjoint non-overlapping chunks (`chunk 0..39`), histograms are computed per independent chunk, though sliding reference histograms in `JSDDriftDetector` *are* cleanly incrementalized!
- **Potential Correctness Risk:** Deterministic fixed-stride sampling (`chunk[::64]`) can alias periodic adversarial patterns; keep randomized/seeded offsets or validate variance across workloads. Using `sample_size = 2^12` slightly increases finite-sample JSD variance (requiring its calibrated threshold `0.120639` already in `SUBSAMPLE_JSD_THRESHOLDS`).
- **Changes Learning Algorithm?** Incremental `ref_sum` in `JSDDriftDetector`: **No** (`exact math`). Changing `sample_size` (`2^14 -> 2^12`) or stride: **Slightly** alters sample variance (needs threshold check).
- **Experimental Validation:** Test statistical accuracy and drift false-positive/delay rates on `scheduled_dynamic` and `rotating_dynamic`.

### Rank 5: Simplifying `DisjointLinUCB` Linear Algebra & Context Churn (Items 3, 4, 5, 6)
- **Target Operation:** `DisjointLinUCB.select_arm` (`0.1759 ms`), `DisjointLinUCB.update` (`0.0601 ms`), `RunningStandardizer`, `adaptive_controller.py:402`.
- **Why Expensive:**
  - `select_arm` performs **6 separate `np.linalg.solve` calls** (`3` for `A_a \ b_a`, `3` for `A_a \ x_t`) on tiny `6×6` matrices (`~90–150 µs` of Python/LAPACK wrapper overhead).
  - `RunningStandardizer.transform` recomputes `np.sqrt` + `np.where` every step.
  - `adaptive_controller.py:402` rebuilds `build_replay_context_6d` and re-standardizes in `update()` despite `select_arm` having cached `_pending_x`.
  - `update()` calls `np.outer` + `0.5*(A + A.T)`.
- **Expected Benefit:**
  - **Sherman–Morrison incremental `A_inv` + cached `theta` (`item 6`):** Maintain `A_inv[arm]` (`(1/reg_lambda)*I` initially) and `theta[arm]` (`0` initially). During `select_arm`, compute `v = A_inv[arm] @ x_t` (one `6×6` matvec, no LAPACK!), `quad = x_t @ v`, `mean = theta[arm] @ x_t` — **zero `np.linalg.solve` calls**! On `update(chosen_arm)`, update ONLY `chosen_arm`'s `A_inv` via rank-1 Sherman–Morrison (`A_inv -= outer(v, v) / (1 + x_t @ v)`, symmetrized periodically) and `theta[chosen_arm] = A_inv[chosen_arm] @ b[chosen_arm]`. Recompute `A_inv` via Cholesky/`linalg.inv` only on infrequent `apply_decay()` (`cooldown >= 15`).
  - Cache `std` in `RunningStandardizer` (update only inside `standardizer.update()`), reuse `_pending_x` in `adaptive_controller.py`, and remove `SelectionInfo` dataclass + `.copy()` allocations in hot loops (or move LinUCB `6×6` arithmetic into a tiny C/ctypes routine).
  - **Expected reduction:** Cuts `select + update` (`0.236 ms` on Colab Xeon) significantly (hypothesis: `~4–10×` in pure NumPy, `> 20×` in C), **though note** that by itself `0.236 ms -> 0.02 ms` still leaves `feat_extract` (`0.514–1.441 ms`) dominant!
- **Potential Correctness Risk:** Sherman–Morrison can accumulate floating-point drift over thousands of rank-1 updates (mitigated cleanly by periodic exact `np.linalg.inv` / Cholesky refresh every ~100 updates or on `apply_decay()`, maintaining SPD).
- **Changes Learning Algorithm?** **No** (exact algebraic inverse of $A_a = \lambda I + \sum x x^T$, identical scores up to floating-point rounding `~1e-13`).
- **Experimental Validation:** Assert exact trajectory match (`chosen_arms`, `scores` within `1e-10`) against current `DisjointLinUCB` across all 200-chunk & 800-chunk `seed=2` replay streams and `tests/test_linucb.py`.

### Rank 6: Reducing Unnecessary Controller Updates (Item 7)
- **Target Operation:** `DisjointLinUCB.update` (`0.0601 ms/chunk` steady-state median on Colab Xeon).
- **Why Expensive:** Updates `A`, `b`, and `RunningStandardizer` after every chunk even once `theta_a` has converged on a stationary regime (e.g., 10–40 identical `uniform` or `extreme_skew` chunks), or updates at `0.060 ms` when the reward confirms an already low-uncertainty winner.
- **Expected Benefit:** Modest **at most `0.060 ms/chunk`** saving (`~8%` of current `0.749 ms` total). Does **not** by itself reach the `< 0.018 ms` break-even threshold while `feat_extract` and `select` remain active.
- **Potential Correctness Risk:** Stopping `update()` too early prevents adaptation when workload drift occurs later (or biases `RunningStandardizer` and `RewardNormalizer` bounds toward early chunks). Notice in F3 (`no_runtime_feedback`), disabling updates completely caused catastrophic collapse (`33.3%` accuracy).
- **Changes Learning Algorithm?** **Yes** (alters posterior precision `A_a` growth, UCB bonus decay rate, and standardizer statistics).
- **Experimental Validation:** Compare stationary vs. `scheduled_dynamic` & `rotating_dynamic` regret and post-drift recovery speed under `uncertainty_threshold` update gating vs. unconditional updates.

---

### Summary Evaluation Matrix of All 10 Prompted Optimization Possibilities

| # | Optimization Idea | Target | Why Expensive | Expected Impact (Hypothesis) | Correctness / Learning Change? |
|---:|---|---|---|---|---|
| 1 | Incremental feature calculation | `ChunkFeatureExtractor`, `JSDDriftDetector` | `np.stack` + `mean` over sliding window; independent chunks need histogram anyway | High for `JSDDriftDetector` `ref_window` (`ref_sum`); minimal for disjoint chunk histograms unless rolling windows used | `JSDDetector`: Exact (No); Rolling approx: Yes |
| 2 | Reuse already computed histograms & probs | `validate_data.py`, `JSDDriftDetector` | Avoids recomputing `bincount` / `probs` & double normalization | Eliminates 100% duplicate `JSDDetector` call (`~0.22–1.31 ms` saved if both ran) & skips redundant normalization | **No** (exact) |
| 3 | Avoid NumPy allocations & copies | `validate_data.py`, `linucb.py`, `adaptive_controller.py` | 15+ temp arrays/chunk in JSD/entropy + redundant `build_replay_context_6d` + `.copy()` | Moderate–High (~20–40% CPU reduction in Python, especially at `12,288` bins) | **No** (exact) |
| 4 | Reduce Python call & object overhead | `_resolve_rng`, `SelectionInfo`, C/CUDA fast path | `default_rng`, dict lookups, dataclasses, ctypes setup per chunk | Low alone in Python; **Large** if moved to C++/CUDA fused helper | **No** |
| 5 | Cache workload-independent calculations | `log2(num_bins)`, `_identity`, `prior`, `RunningStandardizer.std()` | Recomputes `np.log2(B)`, `sqrt`, `where`, `lambda*I` every chunk | Low–Moderate (`~5–15 µs/chunk`) | **No** (exact) |
| 6 | Simplify LinUCB matrix ops | `select_arm` (6× `np.linalg.solve`) & `update` | 6 LAPACK solves per chunk on `6×6` matrices | High for `select+update` (`~0.236 ms -> <0.03 ms` in Python/C), but capped at 31% of total `0.749 ms` | **No** (Sherman–Morrison exact up to fp roundoff) |
| 7 | Reduce unnecessary controller updates | `DisjointLinUCB.update` | Runs every chunk even in stationary regimes | **Low** (`<= 0.060 ms/chunk` ceiling, ~8% of total) | **Yes** (changes posterior precision & UCB width) |
| 8 | Reuse decisions for multiple chunks when stable | `decision_interval` / stability-gated bypass | Amortizes full `0.749 ms` overhead over `K` stable chunks | **Very High** if drift/stability-gated (`~1/K` amortized cost); naive fixed `N=5,10` loses accuracy (`45–48%`) | **Yes** (misses sub-interval shifts unless drift-triggered) |
| 9 | Conditional strategy selection on expected benefit | Skip `LinUCB`/`feature_extract` if `num_bins < cutoff` or small margin | Avoids paying `0.75–1.44 ms` where `Arm 1` wins everywhere (`256–8192` bins) | **Very High** on pooled/multi-bin streams (saves `~100%` overhead on low-bin chunks) | **Yes** (relies on calibrated regime applicability boundary) |
| 10 | Avoid switching when savings < switch cost | Hysteresis / cost-aware switch guard | Prevents churn (e.g. `rotating_dynamic` 201 switches) | Improves accuracy/time on noisy regimes; needs real CUDA switch-cost data to calibrate | **Yes** (adds switch penalty into arm choice) |

---

## 7. Scientific and Implementation Risks

1. **The `0.0188 ms/chunk` Break-Even Reality Check (`N = 2^20`):** Because `static_1` loses only `3.759 ms` across 200 chunks at `12,288` bins, **any CPU-side Python optimization alone is unlikely to win end-to-end on `N = 2^20`** unless controller overhead falls below `~18 µs/chunk` (via C/CUDA execution or conditional regime bypass) OR evaluation considers larger chunks (`N >= 2^22`, where kernel savings scale `~4×` while subsample overhead is $O(1)$ in `N`).
2. **Data Leakage Risk in Conditional Caching / Gating:** Tuning regime bypass boundaries (`num_bins < cutoff` or expected margin) on `seed=2` would create test leakage; all cutoffs and hysteresis thresholds **must** be calibrated strictly on `seed=1` (or independent training seeds).
3. **Unmeasured Real CUDA Switching Penalty:** Trace replay assumes zero switching penalty between consecutive chunks (`Arm 0 -> Arm 1`), whereas real consecutive kernel switching may incur instruction-cache misses or shared-memory/L1 reconfiguration overhead.
4. **Over-Amortization Risk:** As proven by `sample_once` (`+364.48 ms` block-ordering collapse) and `driftaware_amort_N10` (`45.6%` accuracy), caching decisions without fast drift triggers fails under non-stationary skew.
5. **Unfair Comparison Risk:** Charging `0.5136 ms` (`256`-bin overhead) at `12,288` bins under-charges unoptimized Python (`1.441 ms` measured), whereas charging GPU E2E against `kernel_only` mixes incompatible scopes. All optimized variants must use **measured true wall-clock timing under identical scope**.

---

## 8. Proposed Optimized Controller Architecture

To overcome both the `0.514–1.441 ms` feature-extraction bottleneck and the `0.236 ms` LinUCB bottleneck without sacrificing responsiveness:

1. **Tier 1 — Algorithm-Exact Fast Path (Zero Learning Change):**
   - Replace `JSDDriftDetector` matrix stacking with an $O(\text{num\_bins})$ incremental `ref_sum` buffer and sparse nonzero-bin entropy/JSD calculation (eliminating unused `freq_variance`, double normalization, and `np.log2` recomputation).
   - Replace 6× `np.linalg.solve` in `DisjointLinUCB` with Sherman–Morrison `A_inv` rank-1 updates + cached `theta` + cached `RunningStandardizer.std()`, and reuse `_pending_x` in `update()`.
   - Provide a **`rule_based` collision-only fast path** (`num_bins` check -> if `num_bins < rule_bins_cutoff`, return `rule_default_arm` immediately in `< 1 µs`; otherwise compute only integer `bincount` dot product `hist @ hist / N^2` via C/CUDA).
2. **Tier 2 — GPU-Resident Subsample Telemetry (Deployed Runtime Target):**
   - After `da_upload_chunk` copies chunk `d_input` onto the GPU (already paid in every E2E run), launch a lightweight CUDA subsample/sketch kernel (`2^14` strided threads on-device) outputting only a compact scalar summary (`collision_prob`, `jsd_prev`, or direct GPU-side rule decision) rather than copying/subsampling in Python on host CPU.
3. **Tier 3 — Margin-Gated Switching & Stability-Aware Adaptation:**
   - Gate strategy switches behind a `seed=1`-calibrated expected-benefit hysteresis (`expected_saving_ms > decision_and_switch_cost_ms`) and reset/re-evaluate immediately when cheap drift triggers cross threshold.

---

## 9. Experimental Validation Plan & Fair Benchmark Design

To test whether any optimized controller genuinely beats `best_fixed` end-to-end:

### Controllers Compared
1. `static_0`, `static_1`, `static_2` (plus hindsight `best_fixed` and `oracle_hindsight`)
2. Existing `rule_based` (unoptimized baseline overhead)
3. Existing `driftaware_full_curr` (unoptimized 6D LinUCB baseline)
4. `opt_rule_based_fast` (Tier 1 collision-only C/CUDA fast path + regime bypass)
5. `opt_linucb_exact` (Tier 1 Sherman–Morrison + sparse feature extraction — parity-tested)
6. `opt_driftaware_gpu_telemetry` (Tier 2 GPU-side subsample telemetry + Tier 3 margin gating)

### Benchmark Matrix (Live GPU Execution + Multi-Seed Evaluation)
- **Workloads (all 5 + concatenated orderings):** `uniform`, `moderate_skew`, `extreme_skew`, `scheduled_dynamic`, `rotating_dynamic`, plus reversed/shuffled pooled streams.
- **Independent Seeds:** `seed = 1` **strictly** for calibration/tuning; **multiple held-out test seeds** (`seed = 2, 3, 4, 5, 6`) to solve F3's single-seed limitation (`n = 5+` genuinely independent workload streams, not repeat-sampling clones).
- **Sizes & Bin Counts:** `num_bins` in `{256, 4096, 8192, 12288}` across `n_elements` in `{2^18, 2^20, 2^22}` (note: sweeping `12,288` bins at `2^22` tests where kernel margins scale above `~0.08–0.30 ms/chunk`).

### Metrics & Measurement Hygiene
- **Primary Metric:** **True wall-clock End-to-End Execution Time** (`H2D + feature/drift telemetry + controller selection + CUDA aggregation + D2H + controller update`, measured live on a real GPU stream — **no replay subtraction or omitted switch warmups**).
- **Secondary Metrics:** Isolated `kernel_ms`, isolated controller overhead/chunk (split cleanly by feature/drift/select/update), effective throughput (`n_elements / (time_ms * 1000)`), regret vs. `best_fixed`, regret vs. `oracle`, drift detection delay, strategy selection accuracy (%), number of actual CUDA strategy switches, and `100%` histogram equality against `np.bincount`.
- **Anti-Leakage & Fairness Rules:**
  - All thresholds (`rule_based` cutoffs, JSD thresholds, hysteresis) tuned strictly on `seed=1`.
  - Cold consecutive-chunk execution (no untimed per-chunk warmup loops hiding switch penalties).
  - Exact mathematical parity assertions (`max |score_opt - score_orig| < 1e-10`) before benchmarking Tier 1 exact optimizations.

---

## 10. Recommended Implementation Order (Future Phases)

1. **Step 6A — Exact Math & CPU Optimization (`Zero Algorithmic Change`):** Optimize `validate_data.py`, `feature_extractor.py`, `drift_detector.py`, `linucb.py`, and `adaptive_controller.py` (Tier 1), add strict unit parity tests (`tests/`), and re-measure Colab Xeon CPU overhead across `{256, 4096, 8192, 12288}` bins.
2. **Step 6B — Fast `rule_based` & C/CUDA Feature Kernel (`CUDA Extension`):** Implement `da_extract_features_gpu` (or Cython/C++ collision-only path) inside `src/cuda/` + `cuda_harness.py`, validating against `validate_data.py` (`correct == True`).
3. **Step 6C — Live End-to-End Multi-Seed GPU Benchmark:** Run live consecutive-chunk E2E benchmarks (without warmup masking) across `seed = 2..6`, `{2^20, 2^22}`, `{256..12288}` bins on Colab GPU (`T4`/available GPU) to test true end-to-end speedup vs. `best_fixed`.

---

## 11. Files Requiring Modification in Later Phases (Not Modified Here)

- `src/validate_data.py` — Sparse nonzero-bin entropy/JSD, pre-normalized fast paths, integer collision dot-product.
- `src/feature_extractor.py` — Reusable RNG/buffers, collision-only path for `rule_based`, eliminating unused `freq_variance` allocation in controller mode.
- `src/drift_detector.py` — Incremental `ref_sum` sliding window replacing `np.stack`.
- `src/linucb.py` — Sherman–Morrison `A_inv` + cached `theta` + cached `RunningStandardizer.std()`, removing redundant allocations.
- `src/adaptive_controller.py` — Reusing `_pending_x`, bin-count-aware overhead accounting, conditional gating variants.
- `src/cuda/` (`histogram_api.cu`, new telemetry `.cu` / `common.cuh`) & `src/cuda_harness.py` — Live consecutive-chunk stream timing and optional GPU-side subsample telemetry kernel.
- `experiments/` & `tests/` — New live E2E multi-seed benchmark script and algorithmic-parity + leakage unit tests.

---

## 12. Explicit Distinction: Measured Evidence vs. Hypotheses

| Statement / Quantity | Classification | Basis |
|---|---|---|
| `0.7488 ms/chunk` steady-state CPU decision overhead (`0.5136 + 0.1759 + 0.0601`) at `256` bins | **Measured CPU** | `experiments/results/raw/colab_host_overhead.csv` (`chunk_id = 1..39`) |
| `feat_extract_ms_colab` rises from `0.599 ms` (`256` bins) to `1.441 ms` (`12,288` bins) | **Measured CPU** | `experiments/results/raw/gpu_timings_*_seed2.csv` (`N = 2^20`) |
| Oracle `kernel_only` savings at `12,288` bins (`2^20`) = `3.759 ms` (`0.0188 ms/chunk`) | **Replay-Derived (from Measured GPU)** | `experiments/results/processed/replay_main_results.csv` |
| `ent+coll+var+jsd` dominates (`85%` of `feat_extract` at `12,288` bins locally); collision-only `bincount+dot` = `0.065–0.134 ms` | **Local Diagnostic Profiling** | Read-only local Windows timing (relative hotspot evidence only) |
| Sherman–Morrison `A_inv` preserves exact `DisjointLinUCB` math (up to fp roundoff) | **Mathematical / Code Verified** | `src/linucb.py` rank-1 matrix update algebra |
| Moving `2^14` telemetry to CUDA/C++ + gating will make adaptive E2E beat `best_fixed` | **Hypothesis (Unverified)** | Requires Step 6B/6C live multi-seed GPU execution |
| Consecutive-chunk CUDA kernel switching penalty magnitude | **Unmeasured** | All raw T4 runs used `warmup=5` before repeat measurement |

---

## 13. Final Verification & Audit Verdict

- **Git Status Verified Before & After Audit:** Identical pre-existing workspace status (`M README.md`, `M src/linucb.py`, untracked F2–F6/UI files, plus newly created `PHASE5_PERFORMANCE_BOTTLENECK_AUDIT.md`). Zero modifications to `src/`, `src/cuda/`, `experiments/`, `datasets/`, `notebooks/`, `tests/`, F1–F6 reports, `scripts/`, or `frontend/`.
- **Verdict:** **PASS** — Complete, source-verified bottleneck audit with exact provenance separation, verified break-even overhead math, all 10 optimization opportunities evaluated, fair multi-seed validation design, and zero modifications to preserved research files.
