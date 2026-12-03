# STEP F3 — DriftAware GPU Ablation Report (Seed 2)

## 1. Objective
Evaluate the individual contribution of each major component in **DriftAware GPU** on **seed 2** using frozen hyperparameters tuned on **seed 1 ONLY**, comparing the complete system against controlled ablations with selected components disabled.

---

## 2. Experimental Setup
- **Hardware / Raw Data Source:** Real CUDA kernel timings measured on a **Tesla T4** (`experiments/results/raw/gpu_timings_*.csv` and `gpu_repeats_*.csv`), with `correct == True` verified for all 3,600 seed-2 rows across all arms, workloads, and bin counts.
- **Host Decision Overhead Source:** Measured on the Google Colab CPU host (Intel Xeon 2.00 GHz) in `experiments/results/raw/colab_host_overhead.csv`, using steady-state medians after dropping `chunk_id == 0` warm-up outlier:
  - Feature extraction (`2**14` subsample): `0.5136 ms`
  - LinUCB `select_arm`: `0.1759 ms`
  - LinUCB `update`: `0.0601 ms`
  - Total decision overhead (`total_decision_ms_colab`): `0.7488 ms`
- **Workloads & Stream Semantics:** 5 workloads (`uniform`, `moderate_skew`, `extreme_skew`, `scheduled_dynamic`, `rotating_dynamic`), 40 chunks per workload (`2**20` elements/chunk), concatenated per setting with controller state carried across workload boundaries:
  1. `bins_256_at_2p20` (200 chunks; Arm 1 optimal on 100% of chunks)
  2. `bins_12288_at_2p20` (200 chunks; crossover: Arm 0 optimal on `uniform`, Arm 1 optimal on skewed chunks)
  3. `pooled_all_bins_at_2p20` (800 chunks across `256, 4096, 8192, 12288` bins)
- **Evaluation Scopes:**
  - `kernel_only`: repeat-sampled CUDA kernel time from `gpu_repeats_*.csv` (5 replay seeds × 6 tie-break orders = 30 runs per LinUCB variant; 5 replay seeds for deterministic `no_linucb`).
  - `e2e_with_colab_cpu`: `e2e_ms_median` + repeat kernel delta + Colab-host CPU decision overhead.

---

## 3. Ablation Definitions

| Variant | Active Components | Disabled Components | Notes / Isolation Caveat |
|---|---|---|---|
| `full_driftaware` | 6D `DisjointLinUCB`, online `RewardNormalizer` + `bandit.update`, JSD drift detection (`jsd_prev > thresh`) triggering alpha boost + posterior decay | None | Baseline full system |
| `no_jsd` | 6D `DisjointLinUCB`, online `RewardNormalizer` + `bandit.update` | JSD drift detection (`drift_flag=False`, `enable_alpha_boost=False`, `enable_decay=False`) | `jsd_prev` remains in the 6D context vector; only JSD drift-response triggers are disabled |
| `no_linucb` | Seed-1 fitted `rule_based` selector (`num_bins` & `collision_prob` thresholds), `2**14` subsample feature extraction in `e2e` | `DisjointLinUCB`, JSD drift hooks, online reward feedback | Uses static seed-1 rules without runtime adaptation |
| `no_runtime_feedback` | `DisjointLinUCB.select_arm` + JSD drift hooks (`enable_alpha_boost`, `enable_decay`) | `RewardNormalizer` + `bandit.update()` | **Dependency caveat:** Because `DisjointLinUCB` starts from `b_a = 0`, disabling online updates leaves `theta_a = 0` for all arms, so selection collapses deterministically to `tie_break_order[0]` (`0` switches, `33.33%` mean accuracy across 6 permutations) |

---

## 4. Parameter Configuration (Frozen from Seed 1)
Loaded unmodified from `experiments/results/processed/replay_seed1_tuning_params.csv`:

| Setting | `linucb_alpha` | `alpha_boost_factor` / `chunks` | `decay_gamma` / `cooldown` | `rule_bins_cutoff` | `rule_coll_cutoff` | Rule Arms | Per-bin `jsd_threshold` |
|---|---|---|---|---|---|---|---|
| `bins_256_at_2p20` | 0.5 | 1.5 / 5 | 0.5 / 15 | 256 | 0.003959 | `1 -> 1` | `{256: 0.0989}` |
| `bins_12288_at_2p20` | 0.5 | 1.5 / 5 | 0.5 / 15 | 12288 | 0.000830 | `0 -> 1` | `{12288: 0.4230}` |
| `pooled_all_bins_at_2p20` | 0.5 | 1.5 / 5 | 0.7 / 15 | 256 | 0.000173 | `0 -> 1` | `{256: 0.0989, 4096: 0.2299, 8192: 0.3411, 12288: 0.4230}` |

---

## 5. Results Table (MEASURED from `ablation_summary.csv`, Seed 2)

| Setting | Scope | Variant | Cum. Time (ms) | Best Fixed (ms) | Regret vs Best Fixed (ms) | Accuracy (%) | Switches | Drift Events | CPU Overhead (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bins_256_at_2p20` | `kernel_only` | `full_driftaware` | 14.366 | 8.863 | +5.504 | 69.47% | 27.5 | 42 | 0.000 |
| `bins_256_at_2p20` | `kernel_only` | `no_jsd` | 14.545 | 8.863 | +5.683 | 65.12% | 24.4 | 0 | 0.000 |
| `bins_256_at_2p20` | `kernel_only` | `no_linucb` | **8.863** | 8.863 | **0.000** | **100.00%** | 0.0 | 0 | 0.000 |
| `bins_256_at_2p20` | `kernel_only` | `no_runtime_feedback` | 56.656 | 8.863 | +47.794 | 33.33% | 0.0 | 42 | 0.000 |
| `bins_256_at_2p20` | `e2e_with_colab_cpu` | `full_driftaware` | 363.930 | 208.560 | +155.370 | 54.33% | 28.3 | 42 | 149.763 |
| `bins_256_at_2p20` | `e2e_with_colab_cpu` | `no_jsd` | 363.999 | 208.560 | +155.440 | 53.02% | 23.1 | 0 | 149.763 |
| `bins_256_at_2p20` | `e2e_with_colab_cpu` | `no_linucb` | **311.287** | 208.560 | **+102.727** | **100.00%** | 0.0 | 0 | 102.727 |
| `bins_256_at_2p20` | `e2e_with_colab_cpu` | `no_runtime_feedback` | 394.468 | 208.560 | +185.908 | 33.33% | 0.0 | 42 | 137.910 |
| `bins_12288_at_2p20` | `kernel_only` | `full_driftaware` | 41.100 | 37.909 | +3.190 | 62.13% | 54.3 | 42 | 0.000 |
| `bins_12288_at_2p20` | `kernel_only` | `no_jsd` | 43.164 | 37.909 | +5.255 | 59.02% | 31.4 | 0 | 0.000 |
| `bins_12288_at_2p20` | `kernel_only` | `no_linucb` | **34.175** | 37.909 | **-3.734** | **97.90%** | 3.0 | 0 | 0.000 |
| `bins_12288_at_2p20` | `kernel_only` | `no_runtime_feedback` | 58.141 | 37.909 | +20.232 | 33.33% | 0.0 | 42 | 0.000 |
| `bins_12288_at_2p20` | `e2e_with_colab_cpu` | `full_driftaware` | 393.930 | 241.364 | +152.565 | 61.87% | 45.7 | 42 | 149.763 |
| `bins_12288_at_2p20` | `e2e_with_colab_cpu` | `no_jsd` | 396.047 | 241.364 | +154.683 | 59.02% | 27.4 | 0 | 149.763 |
| `bins_12288_at_2p20` | `e2e_with_colab_cpu` | `no_linucb` | **340.529** | 241.364 | **+99.164** | **97.90%** | 3.0 | 0 | 102.727 |
| `bins_12288_at_2p20` | `e2e_with_colab_cpu` | `no_runtime_feedback` | 399.660 | 241.364 | +158.296 | 33.33% | 0.0 | 42 | 137.910 |
| `pooled_all_bins_at_2p20` | `kernel_only` | `full_driftaware` | 86.264 | 76.979 | +9.285 | 78.06% | 201.5 | 168 | 0.000 |
| `pooled_all_bins_at_2p20` | `kernel_only` | `no_jsd` | 85.588 | 76.979 | +8.608 | 72.16% | 64.1 | 0 | 0.000 |
| `pooled_all_bins_at_2p20` | `kernel_only` | `no_linucb` | **73.294** | 76.979 | **-3.685** | **99.45%** | 4.0 | 0 | 0.000 |
| `pooled_all_bins_at_2p20` | `kernel_only` | `no_runtime_feedback` | 204.856 | 76.979 | +127.876 | 33.33% | 0.0 | 168 | 0.000 |
| `pooled_all_bins_at_2p20` | `e2e_with_colab_cpu` | `full_driftaware` | 1491.727 | 883.455 | +608.272 | 66.30% | 231.6 | 168 | 599.052 |
| `pooled_all_bins_at_2p20` | `e2e_with_colab_cpu` | `no_jsd` | 1493.169 | 883.455 | +609.714 | 58.50% | 61.5 | 0 | 599.052 |
| `pooled_all_bins_at_2p20` | `e2e_with_colab_cpu` | `no_linucb` | **1290.850** | 883.455 | **+407.394** | **99.45%** | 4.0 | 0 | 410.908 |
| `pooled_all_bins_at_2p20` | `e2e_with_colab_cpu` | `no_runtime_feedback` | 1563.793 | 883.455 | +680.337 | 33.33% | 0.0 | 168 | 551.640 |

*Note on drift detection delay:* On `scheduled_dynamic` (true boundaries at chunks 10, 20, 30), `full_driftaware` and `no_runtime_feedback` flag `[0, 0, 0]` across all settings (delay `0` is **by construction**, since consecutive-chunk JSD flags the boundary chunk itself). `no_jsd` and `no_linucb` have `0` drift events (`N/A`). All `100%` of raw GPU histograms had `correct == True`.

---

## 6. Performance Graphs
Generated at 300 dpi in `experiments/results/f3_ablation_seed2/plots/`:
- `01_f3_cum_time_comparison.png`: Cumulative time vs Best Fixed (`95%` bootstrap CI) across all 3 settings and both scopes.
- `02_f3_regret_vs_best_fixed.png`: Regret vs Best Fixed (`< 0` beats best fixed).
- `03_f3_accuracy_and_switches.png`: Oracle arm selection accuracy (`%`) and strategy switches across variants.

---

## 7. Comparison with Full System
1. **Removing JSD (`no_jsd` vs `full_driftaware`):**
   - At `12288` bins (`kernel_only`), removing JSD **worsens** performance (`43.164 ms` vs `41.100 ms`, accuracy drops `62.13% -> 59.02%`) because the bandit adapts slower across the `uniform` / skewed regime transitions.
   - At `pooled_all_bins_at_2p20` (`kernel_only`), `full_driftaware` achieves higher accuracy (`78.06%` vs `72.16%`) but incurs `3.1×` more strategy switches (`201.5` vs `64.1`) due to `rotating_dynamic` firing JSD on nearly every chunk (`168` total drift events), yielding slightly higher kernel time (`86.264 ms` vs `85.588 ms`).
2. **Replacing LinUCB with Rule-Based (`no_linucb` vs `full_driftaware`):**
   - In `kernel_only`, `no_linucb` outperforms `full_driftaware` in all 3 settings and **beats `best_fixed`** at `12288` bins (`-3.734 ms`, `97.90%` acc) and `pooled` (`-3.685 ms`, `99.45%` acc) because the true crossover boundary (`uniform` vs skewed at `12288` bins) is cleanly separable by a single `collision_prob` + `num_bins` threshold without online exploration loss.
   - In `e2e_with_colab_cpu`, `no_linucb` still loses to `best_fixed` (`+99.16 ms` at 12288 bins; `+407.39 ms` pooled) because Colab-host feature extraction (`0.514 ms/chunk`) exceeds the `~0.019 ms/chunk` kernel saving.
3. **Removing Runtime Feedback (`no_runtime_feedback` vs `full_driftaware`):**
   - Removing runtime feedback degrades performance severely across every setting (`56.656 ms` at 256 bins, `58.141 ms` at 12288 bins, `204.856 ms` pooled; `33.33%` accuracy) because online `DisjointLinUCB` cannot learn without `bandit.update()`.

---

## 8. Interpretation and Research Implications
- **Online adaptation is unnecessary when the regime boundary is low-dimensional and static** (`num_bins` + `collision_prob` threshold suffices in `kernel_only`), **and counterproductive end-to-end when host CPU feature extraction (`0.514 ms/chunk`) exceeds the GPU kernel margin (`~0.019 ms/chunk`).**
- **JSD drift hooks help abrupt regime transitions (`12288` bins)** by boosting exploration and decaying stale posteriors, **but trigger excessive re-exploration (`201.5` switches) under continuous rotation (`rotating_dynamic`)** despite the `decay_cooldown_chunks=15` safeguard (due to `alpha_boost` firing on every flagged chunk).
- **Runtime feedback is essential for `DisjointLinUCB`**, as an un-updated bandit defaults to its tie-break prior.

---

## 9. Limitations
1. **Trace-driven replay:** Excludes real CUDA strategy-switching costs (workspace reallocation, instruction cache coldness).
2. **Host-side feature extraction:** `0.514 ms/chunk` reflects Colab Intel Xeon CPU time; GPU-side or kernel-fused feature estimation could reduce this overhead.
3. **`no_runtime_feedback` isolation:** Since `DisjointLinUCB` has no offline pretraining, disabling `bandit.update()` leaves `theta_a = 0` everywhere and collapses to `tie_break_order[0]`.
4. **Single GPU architecture:** Measurements are from a single Tesla T4 GPU.

---

## 10. Reproducibility Instructions
Run from the `DriftAware-GPU` repository root using the parent `.venv`:
```powershell
..\.venv\Scripts\python.exe experiments/run_f3_ablation.py
```
All outputs are written to `experiments/results/f3_ablation_seed2/`.
