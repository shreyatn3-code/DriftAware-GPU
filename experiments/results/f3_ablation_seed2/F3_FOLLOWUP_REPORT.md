# F3 Follow-Up & Validation Report (Seed 2)

> **Preservation & Scope:** No controller implementations, seed-1 tuned parameters, CUDA `.cu` files, raw CSVs, or existing F2/F3 outputs were modified or overwritten. All new outputs are stored separately in `experiments/results/f3_ablation_seed2/`.

---

## 1. Investigation of `no_jsd` (Source-Code Trace)

In `experiments/run_f3_ablation.py` (lines 113–131 and 155–156):
```python
use_jsd_hooks = variant in ("full_driftaware", "no_runtime_feedback")  # False for "no_jsd"
...
enable_alpha_boost=use_jsd_hooks,   # False
enable_decay=use_jsd_hooks,         # False
...
drift_flag = (float(rec["jsd_prev"]) > thresh) if use_jsd_hooks else False
```
And in `src/linucb.py` (`DisjointLinUCB.select_arm`, lines 383–395), `drift_flag` ONLY controls `enable_decay` and `enable_alpha_boost`. Meanwhile, `jsd_prev` remains present as feature index 4 in the 6D context vector (`build_replay_context_6d`), and `bandit.update()` remains active.

**Conclusion:** `no_jsd` disables **the JSD drift flag (`drift_flag = False` everywhere), alpha boost (`enable_alpha_boost = False`), AND posterior decay (`enable_decay = False`)** — which is why its outputs match F2's `driftaware_no_hook_curr` identically.

---

## 2. Investigation of `no_runtime_feedback` (Why 33.33% Accuracy & Mean of 3 Static Arms)

In `experiments/run_f3_ablation.py` (lines 114 and 189–195), `use_online_update = False` for `no_runtime_feedback`, so `bandit.update()` is **never called**. Inside `src/linucb.py`:
1. `DisjointLinUCB` initializes `A_a = reg_lambda * I` and `b_a = 0` for all arms `a in {0, 1, 2}`.
2. Even when `drift_flag = True` triggers `apply_decay()`, `A_a <- prior + gamma * (A_a - prior) = prior` and `b_a <- gamma * 0 = 0`, so all three arms remain mathematically identical (`theta_a = 0`, `scores[0] == scores[1] == scores[2]`).
3. Consequently, `select_arm` does **not** cycle through arms across chunks; each individual run stays **permanently locked on `tie_break_order[0]`** (`strategy_switches = 0`).
4. Because evaluation averages over all 6 permutations `ALL_TIE_BREAK_ORDERS` (2 starting with Arm 0, 2 with Arm 1, 2 with Arm 2), the aggregate mean is `(static_0 + static_1 + static_2) / 3`:
   - At 256 bins (`kernel_only`): `(148.396 + 8.863 + 12.711) / 3 = 56.656 ms`, accuracy = `(0% + 100% + 0%) / 3 = 33.33%`.

---

## 3. Separate Drift-Hook Ablations (`ablation_hooks_split.csv`, Seed 2)

| Setting | Scope | Variant | Cum. Time (ms) [95% CI] | Regret vs Best Fixed (ms) | Accuracy (%) |
|---|---|---|---:|---:|---:|
| `bins_256_at_2p20` | `kernel_only` | `full_driftaware` | 14.366 [13.883, 14.940] | +5.504 | 69.47% |
| `bins_256_at_2p20` | `kernel_only` | `no_alpha_boost` (decay only) | 14.558 [13.991, 15.255] | +5.695 | 64.33% |
| `bins_256_at_2p20` | `kernel_only` | `no_decay` (boost only) | 14.389 [13.878, 14.972] | +5.526 | 68.92% |
| `bins_256_at_2p20` | `kernel_only` | `no_hooks` (both off) | 14.545 [13.983, 15.237] | +5.683 | 65.12% |
| `bins_12288_at_2p20` | `kernel_only` | `full_driftaware` | 41.100 [40.879, 41.334] | +3.190 | 62.13% |
| `bins_12288_at_2p20` | `kernel_only` | `no_alpha_boost` (decay only) | **40.613** [40.301, 40.974] | **+2.704** | **68.87%** |
| `bins_12288_at_2p20` | `kernel_only` | `no_decay` (boost only) | 42.843 [42.427, 43.223] | +4.934 | 61.02% |
| `bins_12288_at_2p20` | `kernel_only` | `no_hooks` (both off) | 43.164 [42.785, 43.537] | +5.255 | 59.02% |
| `pooled_all_bins_at_2p20` | `kernel_only` | `full_driftaware` | 86.264 [85.784, 86.809] | +9.285 | 78.06% |
| `pooled_all_bins_at_2p20` | `kernel_only` | `no_alpha_boost` (decay only) | **84.220** [83.180, 85.419] | **+7.240** | 77.99% |
| `pooled_all_bins_at_2p20` | `kernel_only` | `no_decay` (boost only) | 84.605 [83.148, 86.429] | +7.626 | 76.79% |
| `pooled_all_bins_at_2p20` | `kernel_only` | `no_hooks` (both off) | 85.588 [83.353, 87.967] | +8.608 | 72.16% |

---

## 4. Exploratory Variant: Pretrained on Seed 1, Frozen on Seed 2 (`exploratory_frozen_seed1_linucb.csv`)

> **Label:** *Exploratory, defined post-hoc after seeing F3 results.* Trained on seed-1 trace only with `A_a, b_a, standardizer` frozen before seed-2 evaluation (no online updates on seed 2).

| Setting | Scope | Cum. Time (ms) [95% CI] | Regret vs Best Fixed (ms) | Accuracy (%) | Switches |
|---|---|---:|---:|---:|---:|
| `bins_256_at_2p20` | `kernel_only` | 9.504 [8.997, 10.022] | +0.641 | 83.33% | 0.0 |
| `bins_256_at_2p20` | `e2e_with_colab_cpu` | 348.019 [347.420, 348.529] | +139.460 | 54.17% | 0.5 |
| `bins_12288_at_2p20` | `kernel_only` | 66.938 [61.831, 71.164] | +29.028 | 49.97% | 8.8 |
| `bins_12288_at_2p20` | `e2e_with_colab_cpu` | 391.344 [385.800, 396.973] | +149.980 | 51.67% | 10.5 |
| `pooled_all_bins_at_2p20` | `kernel_only` | 204.303 [199.120, 209.929] | +127.323 | 16.52% | 27.3 |
| `pooled_all_bins_at_2p20` | `e2e_with_colab_cpu` | 1559.225 [1554.016, 1564.174] | +675.770 | 21.67% | 37.5 |

**Interpretation:** Freezing seed-1 weights helps at `256` bins (`9.504 ms`, `83.3%` acc) where Arm 1 always wins, but fails at `12288` bins (`66.938 ms`, `50.0%` acc) and `pooled` (`204.303 ms`, `16.5%` acc) because the weights at the end of seed 1 reflect only the final decayed regime (`rotating_dynamic` at `12288` bins) and cannot re-adapt on seed 2.

---

## 5. Confidence Interval Overlap Summary (`f3_ci_comparisons.csv`)

- **256 bins (`kernel_only` & `e2e`):** All pairwise 95% CIs among `full_driftaware`, `no_alpha_boost`, `no_decay`, and `no_hooks` **overlap**. No hook difference is statistically distinguishable at 256 bins.
- **12288 bins (`kernel_only` & `e2e`):**
  - `full_driftaware` (`[40.879, 41.334]`) vs `no_hooks` (`[42.785, 43.537]`): **do NOT overlap** (`full` faster).
  - `full_driftaware` (`[40.879, 41.334]`) vs `no_decay` (`[42.427, 43.223]`): **do NOT overlap** (`decay` helps).
  - `no_alpha_boost` (`[40.301, 40.974]`) vs `no_decay` (`[42.427, 43.223]`): **do NOT overlap** (posterior decay is the primary driver).
  - `full_driftaware` vs `no_alpha_boost`: **overlap** (`[40.879, 41.334]` vs `[40.301, 40.974]`) — alpha boost alone shows no detectable gain over decay alone.
- **Pooled (`kernel_only`):**
  - `full_driftaware` (`[85.784, 86.809]`) vs `no_hooks` (`[83.353, 87.967]`): **overlap** — the numeric difference (`86.264` vs `85.588 ms`) is **not** statistically distinguishable.
  - `full_driftaware` (`[85.784, 86.809]`) vs `no_alpha_boost` (`[83.180, 85.419]`): **do NOT overlap** in `kernel_only` (alpha boost hurts slightly under pooled `rotating_dynamic` churn), though they **overlap** in `e2e_with_colab_cpu`.
- **`no_linucb` (`rule_based`) vs `full_driftaware`:** CIs **do NOT overlap** in any setting or scope (`no_linucb` faster in both `kernel_only` and `e2e_with_colab_cpu`, though still slower than `best_fixed` in `e2e`).
- **`no_runtime_feedback` vs `full_driftaware`:** CIs **do NOT overlap** in `kernel_only` (`no_runtime_feedback` much worse), nor in `256`/`pooled` `e2e`; in `12288` `e2e` they overlap (`[393.688, 394.176]` vs `[390.380, 409.196]`).
