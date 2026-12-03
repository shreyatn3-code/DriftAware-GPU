# F4 — Controller Unit Tests, Correctness & Leakage Validation Report

## 1. Repository State Before and After Validation
- **Before F4:**
  - Modified tracked file: `src/linucb.py`
  - Untracked F2/F3 files: `src/adaptive_controller.py`, `experiments/run_replay.py`, `experiments/run_f3_ablation.py`, `experiments/run_f3_followup.py`, `experiments/results/processed/replay_*.csv`, `experiments/results/processed/replay_first_run_log.txt`, and `experiments/results/f3_ablation_seed2/`.
- **After F4:**
  - All existing modified and untracked F2/F3 files preserved untouched.
  - Added `tests/test_adaptive_controller.py` (6 new controller/leakage tests).
  - Added `F4_CONTROLLER_VALIDATION_REPORT.md`.
  - Nothing staged, committed, or pushed.

---

## 2. Existing `src/linucb.py` Modification Analysis
Inspected `git diff -- src/linucb.py`:
- `build_raw_context(features, expected_dim: int = CONTEXT_DIM)` was extended from a hardcoded 5D shape check to accept `expected_dim` (supporting 6D replay contexts `[1.0, collision_prob, norm_entropy, max_bin_share, jsd_prev, log2(num_bins)]` while preserving `CONTEXT_DIM = 5` as the default).
- `DisjointLinUCB._prepare_context` passes `expected_dim=self.context_dim` to `build_raw_context`.
- **Assessment:** Minimal, backwards-compatible change required for 6D pooled-bin replay; all existing 5D tests continue to pass unchanged.

---

## 3. Tests Added (`tests/test_adaptive_controller.py`)
1. `test_linucb_6d_init_context_and_invalid_inputs`: verifies 6D `A_a = reg_lambda * I`, `b_a = 0`, 6D context construction from dict and 5-element array, and `ValueError` on invalid hyperparameters/dimensions/`update()` before `select_arm()`.
2. `test_tie_breaking_and_no_feedback_behavior`: verifies all 6 `ALL_TIE_BREAK_ORDERS` permutations lock onto `order[0]` when `update()` is never called (confirming `standardizer.count == 0`, `b_a == 0`, `A_a == I` even with `drift_flag=True`).
3. `test_evaluate_policy_stream_invalid_args`: verifies `ValueError` on invalid `timing_mode`, `decision_interval < 1`, and unknown `policy`.
4. `test_bandit_feedback_ignores_unchosen_arm_latencies`: mutates unchosen arms' latencies on chunk 0 and verifies identical trajectory/cumulative time; mutates chosen arm's latency and verifies state/cumulative time changes.
5. `test_seed1_tuning_functions_only_use_provided_seed1_records`: verifies `tune_on_seed1`, `calibrate_jsd_thresholds_by_bins_from_seed1`, and `fit_rule_based_on_seed1` derive cutoffs strictly from the passed seed-1 records.
6. `test_no_future_chunk_leakage_current_and_lagged_modes`: corrupts chunks `5..9` and verifies identical arm choices on chunks `0..4` in both `lagged=False` and `lagged=True` modes; additionally verifies in `lagged=True` mode that corrupting chunk `t=3`'s own features does not alter chunk `3`'s selection.

---

## 4. Test Execution Commands & Results (MEASURED)

1. **Controller tests:**
   ```powershell
   ..\.venv\Scripts\python.exe -m pytest tests/test_linucb.py tests/test_adaptive_controller.py -v --tb=short
   ```
   Result: **`14 passed in 4.86s`** (`0` failed, `0` skipped, `0` errors).

2. **Complete project test suite:**
   ```powershell
   ..\.venv\Scripts\python.exe -m pytest tests -v --tb=short
   ```
   Result: **`72 passed in 8.72s`** (`0` failed, `0` skipped, `0` errors).

---

## 5. Bandit Feedback Validation
- **Verified:** In `evaluate_policy_stream`, `select_arm` runs before observing `k_arms[arm]`, `RewardNormalizer.compute_reward` uses only the chosen arm's latency, and `bandit.update(arm, reward, ...)` updates only `A[arm]` and `b[arm]`.
- `test_bandit_feedback_ignores_unchosen_arm_latencies` confirms zero counterfactual leakage from unchosen arms.

---

## 6. Seed & Tuning Leakage Findings
- **Verified safeguards:** `run_replay.py` loads `seed=1` and `seed=2` separately, passes only `rec_s1` to `tune_on_seed1`, and evaluates on `rec_s2`. `run_f3_ablation.py` and `run_f3_followup.py` load frozen parameters from `replay_seed1_tuning_params.csv` without ever touching `seed=2` during parameter loading.
- **Process caveat (documented in F2):** After the first run of `run_replay.py`, inspecting the combined stdout revealed `rule_based` collapsing to `static_1` at 12,288 bins and `sched_delays = [-1, -1, -1]` in pooled mode, which triggered widening the seed-1 candidate grid and per-`num_bins` JSD calibration (still computed strictly on `seed=1` records). Both first-run and final-run logs are preserved.

---

## 7. Future-Chunk Leakage Findings
- **Verified:** `RunningStandardizer` and `RewardNormalizer(use_running_bounds=True)` update strictly after `select_arm` on chunk `t`, using only chunks `0..t-1` (for standardization) and `0..t` (post-decision reward update).
- **Verified:** In `lagged=True` mode, chunk `t`'s context and `drift_flag` come strictly from `t-1` (or neutral prior at `t=0`).
- **Confirmed by test:** `test_no_future_chunk_leakage_current_and_lagged_modes` passes.

---

## 8. Bugs Discovered and Status
- **No bugs discovered** in `src/linucb.py`, `src/adaptive_controller.py`, or the F3 scripts during F4 validation.

---

## 9. Remaining Limitations & Unresolved Risks
- Trace-driven replay excludes real CUDA strategy-switching costs.
- `no_runtime_feedback` collapses to `tie_break_order[0]` because `DisjointLinUCB` has no offline pretraining.
- All 30 F3 runs share the single `seed=2` test stream (not 30 independent workload seeds).
- Local Windows environment has no NVIDIA GPU; CUDA kernel execution was performed earlier on Colab T4 (`correct=True` verified in raw CSVs).

---

## 10. Overall Assessment
**PASS** — All 72 tests pass (`14/14` controller tests, `72/72` total), bandit-feedback isolation and causal/no-future-leakage properties are verified by deterministic tests, and all F2/F3 historical outputs remain intact.
