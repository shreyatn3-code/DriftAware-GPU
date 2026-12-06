# Final Hybrid Controller Trace-Replay Validation Report (Held-Out Seed 2)

> **Scope & Guardrails:** Evaluates `HybridStrategyAwareController` (`enable_drift_detector=False` and `True`) against `static_1`, `rule_based`, `driftaware_full_curr`, and `oracle_hindsight` on held-out `seed=2` NVIDIA Tesla T4 trace data (`N = 2^20`, `5` workloads) using strictly `seed=1`-calibrated parameters. **Trace-driven replay excludes real CUDA kernel-switching costs and live GPU execution (`live_gpu_executed: false`); no GPU or E2E speedup claims are made from replay.**

---

## 1. Executive Summary

| Setting (`seed=2`, `repeat_sampled`, `N=2^20`) | `static_1` | `rule_based` | `driftaware_full_curr` | `hybrid_det_off` (Pre / Raw) | `hybrid_det_on` (Pre / Raw) |
|---|---:|---:|---:|---:|---:|
| **`bins_256_at_2p20` Kernel Time (`ms`)** | `8.862541` | `8.862541` | `14.366196` | `10.397779` / `10.397779` | `20.589082` / `20.589082` |
| **`bins_256` Regret vs. `best_fixed` (`ms`)** | `0.000000` | `0.000000` | `+5.503655` | `+1.535238` | `+11.726541` |
| **`bins_256` Accuracy (%) / Switches** | `100.00% / 0.0` | `100.00% / 0.0` | `69.47% / 27.5` | `98.00% / 7.0` | `86.50% / 53.0` |
| **`bins_12288_at_2p20` Kernel Time (`ms`)** | `37.909344` | **`34.175136`** | `41.099787` | **`34.175136`** / **`34.175136`** | **`34.175136`** / **`34.175136`** |
| **`bins_12288` Regret vs. `best_fixed` (`ms`)** | `0.000000` | **`-3.734208`** | `+3.190443` | **`-3.734208`** | **`-3.734208`** |
| **`bins_12288` Accuracy (%) / Switches** | `72.90% / 0.0` | **`97.90% / 3.0`** | `62.13% / 54.33` | **`97.90% / 3.0`** | **`97.90% / 3.0`** |
| **`pooled_all_bins_at_2p20` Kernel Time (`ms`)** | `76.979475` | **`73.294368`** | `86.264100` | `77.182906` / `77.182906` | `91.999034` / `91.999034` |
| **`pooled` Regret vs. `best_fixed` (`ms`)** | `0.000000` | **`-3.685107`** | `+9.284625` | `+0.203430` | `+15.019558` |
| **`pooled` Accuracy (%) / Switches** | `93.20% / 0.0` | **`99.45% / 4.0`** | `78.06% / 201.53` | `97.95% / 27.0` | `93.45% / 93.6` |

**Core Conclusions:**
1. **Target `12,288`-Bin Regime (`bins_12288_at_2p20`) Matches Best Controller Exactly:** Both `hybrid_det_off` and `hybrid_det_on` (on both `precomputed_features` and live `raw_chunk` subsampling) achieve **`-3.734208 ms` regret vs. `static_1`**, **`97.90%` accuracy**, and **`3.0` switches** — identical (`0.000 ms` paired diff) to `rule_based` and beating `driftaware_full_curr` by **`-6.924651 ms`** (`[-7.154651, -6.719933]`, `-51.33` switches).
2. **`raw_chunk` Matches `precomputed_features` Bit-for-Bit on Kernel Outcomes:** Regenerating all `seed=2` `2^20`-element chunks and running Phase 8.7 `select_for_chunk` produces identical cumulative kernel latency, regret, accuracy, and switches across all settings (`0.000000 ms` divergence).
3. **Genuine Tier-0 Failure Modes Exposed at `256` Bins (and Pooled `256/4096/8192`):**
   - *Periodic probes (`hybrid_det_off`):* Probing `Arm 0` every `50` chunks in Tier 0 (`256/4096/8192` bins) costs `+1.535 ms` on `bins_256_at_2p20` (`98.0%` acc) and `+3.889 ms` vs. `rule_based` across the `600` low-bin chunks in `pooled_all_bins_at_2p20` (`+0.203 ms` net vs. `static_1`).
   - *Tier-0 latency-anomaly probe loop (`hybrid_det_on`):* On `bins_256_at_2p20` `extreme_skew`, `Arm 1` median runtime shifts from `0.0378 ms` (`uniform`) to `0.0594 ms` (`extreme_skew`), triggering `25` causal latency anomalies. With `update_latency_on_anomaly=False` and `tier0_probe_on_latency_anomaly=True`, alternating `tier0_probe` executions hit `Arm 0` (`~0.8888 ms` at `256` bins, `~15×` slower than `Arm 1`), causing **`39.0` switches on `40` `extreme_skew` chunks** (`50.0%` acc, `+8.466 ms` regret) and raising `bins_256_at_2p20` regret to `+11.727 ms` (`53.0` switches) and `pooled` regret to `+15.020 ms`.

---

## 2. Harness Methodology, Fairness, and Leakage Controls

- **Runner & Outputs:** [run_final_hybrid_validation.py](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/run_final_hybrid_validation.py) writes outputs exclusively under `experiments/results/final_hybrid_validation/`:
  - [final_hybrid_validation_runs.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/final_hybrid_validation/final_hybrid_validation_runs.csv), [final_hybrid_validation_summary.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/final_hybrid_validation/final_hybrid_validation_summary.csv), [final_hybrid_validation_paired.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/final_hybrid_validation/final_hybrid_validation_paired.csv), [final_hybrid_validation_per_workload.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/final_hybrid_validation/final_hybrid_validation_per_workload.csv), [final_hybrid_validation_overhead.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/final_hybrid_validation/final_hybrid_validation_overhead.csv), [final_hybrid_validation_metadata.json](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/final_hybrid_validation/final_hybrid_validation_metadata.json).
- **Strict Seed Separation:** Baselines load frozen `seed=1` parameters from [replay_seed1_tuning_params.csv](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/experiments/results/processed/replay_seed1_tuning_params.csv); `HybridStrategyAwareController` uses frozen `Seed1HybridCalibration()` (`bypass_bins_cutoff=12288`, `rule_coll_cutoff=0.0008303442597389249`). Zero parameters were tuned on `seed=2`.
- **Fair Pairing & Initialization:** All controllers share the identical `(T × 3)` `sample_stream_latencies` matrix per `replay_seed` (`0..4` × `6` tie-break orders = `30` runs in `repeat_sampled`, plus `median_only`), starting from clean uncalibrated initial state. In `pooled_all_bins_at_2p20`, one `HybridStrategyAwareController(num_bins=nb)` instance is maintained per bin count without cross-bin state corruption or future chunk visibility.

---

## 3. Paired Statistical Comparisons & Per-Workload Breakdown (`seed=2`, `repeat_sampled`)

### 3.1 Exact 30-Run Paired Contrasts (`candidate - baseline`, `raw_chunk == precomputed_features`)

| Setting | Pair | Metric | Mean Diff | 95% Bootstrap CI | Excludes 0 |
|---|---|---|---:|---|---:|
| `bins_12288_at_2p20` | `hybrid_det_off - static_1` | Kernel Time (`ms`) | **`-3.734208`** | `[-3.750397, -3.719252]` | True |
| `bins_12288_at_2p20` | `hybrid_det_on - static_1` | Kernel Time (`ms`) | **`-3.734208`** | `[-3.750397, -3.719252]` | True |
| `bins_12288_at_2p20` | `hybrid_det_on - rule_based` | Kernel / Acc / Sw | `0.000 / 0.0% / 0.0` | `[0.0, 0.0]` | False |
| `bins_12288_at_2p20` | `hybrid_det_on - driftaware_full_curr` | Kernel Time (`ms`) | **`-6.924651`** | `[-7.154651, -6.719933]` | True |
| `bins_12288_at_2p20` | `hybrid_det_on - driftaware_full_curr` | Acc (%) / Switches | **`+35.77% / -51.33`** | `[+32.50, +39.30]` / `[-53.70, -49.07]` | True |
| `bins_256_at_2p20` | `hybrid_det_off - driftaware_full_curr` | Kernel Time (`ms`) | **`-3.968417`** | `[-4.545858, -3.484671]` | True |
| `bins_256_at_2p20` | `hybrid_det_on - rule_based` | Kernel Time (`ms`) | `+11.726541` | `[+11.722165, +11.730529]` | True |
| `pooled_all_bins_at_2p20` | `hybrid_det_off - driftaware_full_curr` | Kernel Time (`ms`) | **`-9.081195`** | `[-9.615569, -8.598842]` | True |
| `pooled_all_bins_at_2p20` | `hybrid_det_on - driftaware_full_curr` | Kernel / Switches | `+5.734933` / **`-107.93`** | `[+3.880893, +7.539379]` | True |

### 3.2 `bins_12288_at_2p20` & `bins_256_at_2p20` Per-Workload Highlights

- **`bins_12288_at_2p20` (`hybrid_det_on` == `hybrid_det_off` == `rule_based` on all 5 workloads):**
  - `uniform`: `4.8076 ms` (`-2.9844 ms` vs `static_1`, `100.0%` acc, `0.0` switches).
  - `scheduled_dynamic`: `6.8929 ms` (`-0.7498 ms` vs `static_1`, `97.5%` acc, `1.0` switch vs `driftaware_full_curr`'s `10.8461 ms`, `36.08%` acc).
  - `rotating_dynamic`: `7.5091 ms` (`0.0000 ms` vs `static_1`, `99.0%` acc, `0.0` switches; `37` contention shifts evaluated with `0` false strategy triggers vs `driftaware_full_curr`'s `8.6793 ms`, `57.33%` acc, `24.77` switches).
  - Across `bins_12288_at_2p20`, `tier2_count = 200.0`, `tier3_count = 0.0`, `bandit_select_count = 0.0`, `relevant_drift_count = 3.0` (`[10, 20, 30]` boundaries). Zero `seed=2` chunks entered `[gray_zone_low, gray_zone_high]`.
- **`bins_256_at_2p20` (`hybrid_det_off` vs `hybrid_det_on`):**
  - `uniform`: both `1.4301 ms` (`100%` acc, `0` switches).
  - `moderate_skew`: both `2.0774 ms` (`+0.6706 ms` from single `Arm 0` periodic probe).
  - `extreme_skew`: `hybrid_det_off` = `2.4723 ms` (`97.5%` acc, `2.0` switches) vs `hybrid_det_on` = `10.9194 ms` (`+8.4661 ms` regret, `50.0%` acc, `39.0` switches caused by the non-updating anomaly baseline + Tier-0 `Arm 0` probe loop).

---

## 4. Measured Host CPU Controller Overhead (`raw_chunk` Replay, Steady-State `chunk_id > 0`)

*(Measured on local Windows 11 Intel x64 CPU, Python `3.14.4`; provenance `local_windows_cpu_host_steady_state`. Separate from trace kernel time.)*

| Setting | Controller | Tier Bucket | Obs | Total Mean (`ms`) | Total Median (`ms`) | Total P95 (`ms`) | Feat Median | Drift Median |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `bins_256_at_2p20` | `hybrid_det_off` | `TIER_0` | `5850` | `0.000767` | `0.0007` | `0.0012` | `0.0` | `0.0` |
| `bins_256_at_2p20` | `hybrid_det_on` | `TIER_0` | `5850` | `0.001680` | `0.0010` | `0.0019` | `0.0` | `0.0` |
| `bins_12288_at_2p20` | `hybrid_det_off` | `TIER_2` | `5850` | `0.531647` | `0.3781` | `0.9122` | `0.3775` | `0.0` |
| `bins_12288_at_2p20` | `hybrid_det_on` | `TIER_2` | `5850` | `0.601824` | `0.4632` | `1.1439` | `0.4241` | `0.0363` |
| `pooled_all_bins_at_2p20` | `hybrid_det_off` | `ALL` (`600` T0 + `200` T2) | `23400` | `0.103953` | `0.0008` | `0.4299` | `0.0` | `0.0` |
| `pooled_all_bins_at_2p20` | `hybrid_det_on` | `ALL` (`600` T0 + `200` T2) | `23400` | `0.125602` | `0.0012` | `0.5065` | `0.0` | `0.0` |

Even with Tier-0 bypass lowering pooled host mean overhead to `~0.104–0.126 ms/chunk` vs `~0.532–0.602 ms/chunk` in pure `12,288`-bin Tier 2 (`select_ms` = `0.0006 ms`, `feat_extract_ms` = `0.378–0.424 ms`), host Python feature extraction at `12,288` bins still far exceeds the `~0.0187 ms/chunk` (`3.734 / 200`) kernel savings margin at `N = 2^20`.

---

## 5. Verification, Tests, and Preservation

- **Added Tests:** [test_final_hybrid_validation.py](file:///c:/Users/Windows/OneDrive/Pictures/Documents/7th_Sem/PAGP/DriftAware-GPU/tests/test_final_hybrid_validation.py) (`5` tests covering baseline parity with F2/F3 `replay_main_results.csv`, zero future-chunk leakage on both `precomputed_features` and `raw_chunk`, pooled multi-bin determinism/isolation, switch counting, and smoke output generation).
- **Full Test Suite:** `.\.venv\Scripts\python.exe -m pytest DriftAware-GPU\tests -q --tb=short` passed **`228 passed in 14.46s`** (`0` failed, `0` skipped across `17` test files).
- **Baseline & History Preservation:** `git -C DriftAware-GPU diff --name-only` confirms zero changes to historical F1–F6 modules, CUDA kernels, raw/processed/Phase 6–8.7 CSVs, or Phase 1–8.7 reports.
