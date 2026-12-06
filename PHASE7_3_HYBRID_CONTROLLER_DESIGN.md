# PHASE 7.3 — Strategy-Aware Hybrid Controller Design

> **Design Scope & Preservation:** Strictly **READ-ONLY** architectural specification synthesizing verified findings from `PHASE7_1_DRIFT_VS_RULE_AUDIT.md`, `PHASE7_2_ROOT_CAUSE_ANALYSIS.md`, `PHASE6_OPTIMIZATION_IMPLEMENTATION_REPORT.md`, `PHASE5_PERFORMANCE_BOTTLENECK_AUDIT.md`, and F1–F6 results. No Python or CUDA source files were modified, no controller was implemented, no benchmarks were run, and all performance projections below are explicitly labeled as **design hypotheses / analytical targets**, never measured results.

---

## 1. Executive Synthesis & Design Goals

Phases 7.1 and 7.2 established six verified problems in `DriftAware-GPU`:
1. **`rule_based` outperforms `full_driftaware` in every kernel-only comparison** (`-5.504` to `-12.970 ms` paired diffs; `97.9%–100.0%` vs. `62.1%–78.1%` accuracy).
2. **Python/NumPy host overhead exceeds GPU kernel savings by `19×–125×` at `N = 2^20`** (`0.3608 ms` even in `opt_rule_fast` vs. `0.0188 ms/chunk` average kernel margin over `static_1` at `12,288` bins).
3. **Label-sensitive JSD fires `168` drift events on `seed=2`, but only `1` (`0.60%`) coincides with an actual change in optimal GPU strategy** (`156/168` fire on `rotating_dynamic` where `Arm 1` wins `40/40` chunks).
4. **`alpha_boost` causes excessive exploration & strategy ping-ponging** (`201.5–231.6` switches in `pooled`, `86.4%` boost-window error on `12,288`-bin `scheduled_dynamic`; F3 hook-split confirms disabling boost improves kernel time `-0.487 ms`).
5. **`DisjointLinUCB` massively over-selects Arm 2 (`privatized_histogram`)** (`27.0%–42.3%` at `256` bins, `24.7%` at `12,288` bins) even though **Arm 2 wins `0 / 1,600` raw median chunks** across `seed=1` and `seed=2` and suffers a `3.55×` reward-contrast collapse (`0.1319 -> 0.0372`) under `RewardNormalizer`'s additive E2E CPU offset.
6. **Neither controller beats `static_1` end-to-end at `N = 2^20`** in trace replay due to host CPU feature extraction overhead.

**Hybrid Design Objective:** Retain `rule_based`'s zero-regret stability in clear regimes (`256–8,192` bins; clear `uniform` vs. heavy skew at `12,288` bins), restrict contextual learning (`LinUCB`) strictly to **calibrated boundary/crossover uncertainty zones** or **verified strategy-relevant regime shifts**, eliminate Arm 2 spam and boost churn, enforce switching-cost hysteresis without permanent lock-in, and drive telemetry below the GPU break-even threshold.

---

## 2. Hybrid System Architecture & Decision Cascade

### 2.1 End-to-End Architecture Diagram

```mermaid
flowchart TD
    IN["Chunk d_input / host slice + num_bins B"] --> T0{"Tier 0: B < B_bypass?<br/>(Seed-1 Single-Winner Bypass)"}
    T0 -- Yes --> ARM1["Return Arm 1 (shared_histogram)<br/>0 telemetry, 0 LinUCB"]
    T0 -- No --> T1["Tier 1: Fast Contention Sketch<br/>coll_t = ||h||^2 / M^2, H_t, act_t<br/>(GPU warp sketch or C++ O(M) integer path)"]
    T1 --> GATE{"Decision Reuse Gate:<br/>streak < K_max AND<br/>~S_rel(coll_t, H_t)?"}
    GATE -- "Stable (Reused)" --> HOLD["Reuse a_{t-1}<br/>Zero LinUCB, Zero JSD"]
    GATE -- "Triggered / K_max Reached" --> T2{"Tier 2: Confident Rule Zone?<br/>|coll_t - c_cut| > margin(B)<br/>AND ~anom_regime?"}
    T2 -- "Yes (Confident)" --> RULE["Rule-Based Arm a_rule<br/>(Arm 0 if coll_t < c_cut else Arm 1)"]
    T2 -- "No (Gray Zone / Unseen)" --> T3["Tier 3: Selective Cost-Aware LinUCB<br/>Warm-started 6D/7D UCB over eligible arms {0,1} (or {0,1,2})"]
    RULE --> HYST{"Tier 4: Switching-Cost Hysteresis<br/>a_cand != a_{t-1}?"}
    T3 --> HYST
    HYST -- "E[saving_ms] < C_switch + tau_hyst<br/>AND cooldown active" --> KEEP["Keep a_{t-1}<br/>(Suppress Thrashing)"]
    HYST -- "Benefit > Barrier OR Cooldown Expired" --> SW["Switch to a_cand"]
    KEEP --> GPU["Execute CUDA Kernel -> kernel_ms"]
    SW --> GPU
    HOLD --> GPU
    ARM1 --> GPU
    GPU --> FB{"Only if Tier 3 Invoked<br/>(max_bonus > eps_unc)"}
    FB -- Yes --> UPD["Bounded Kernel-Relative Reward<br/>Update Chosen Arm (Sherman-Morrison)"]
    FB -- No --> DONE["Next Chunk"]
    UPD --> DONE
```

---

## 3. Detailed Mechanism Analysis (Mechanisms A–E)

### Mechanism A — Rule-First Strategy Selection (Tier 0 & Tier 2)

1. **Verified Problems Addressed:** Problems **1**, **2**, and **5** (`rule_based` beats `DriftAware`; CPU overhead; Arm 2 over-selection).
2. **Algorithmic Design:**
   - **Tier 0 (Single-Winner Bin Bypass):** If `num_bins < B_bypass` (strictly calibrated on `seed=1` where Arm 1 dominates 100% across all workloads, correcting Phase 6's `cutoff=256` non-firing bug by setting `B_bypass = 12288` on T4 tuning curves), immediately select `a_t = 1` with **zero telemetry, zero drift check, and zero bandit invocation**.
   - **Tier 2 (Rule-First with Calibrated Gray Zone):** When `num_bins >= B_bypass`, extract minimal collision probability $\hat{c}_t$ and apply the `seed=1` threshold $c_{\text{cut}}$:
     - **Confident Zone:** If $\hat{c}_t \le c_{\text{low}}$ (`Arm 0` clear `uniform`: $\le 0.5\,c_{\text{cut}}$) or $\hat{c}_t \ge c_{\text{high}}$ (`Arm 1` clear skew: $\ge 2.0\,c_{\text{cut}}$), return $a_{\text{rule}}(\hat{c}_t)$ immediately without invoking LinUCB. Note that on `seed=1` at `12,288` bins, `uniform` lies in $[0.000142, 0.000145]$ while `moderate_skew` starts at $[0.002593, 0.003092]$ around $c_{\text{cut}} = 0.000830$, leaving an `18×` clear margin.
     - **Contextual Uncertainty ("Gray") Zone:** LinUCB is invoked **only** when $c_{\text{low}} < \hat{c}_t < c_{\text{high}}$ (e.g., mild skew `Zipf s ∈ [0.2, 0.7]`, unseen bin counts, or degraded kernel behavior).
3. **Expected Performance Benefit *(Design Hypothesis)*:** Eliminates 100% of LinUCB exploration errors in stationary low-bin (`256–8,192`) and extreme-skew/uniform regimes (`~80%–100%` of current workloads), retaining `rule_based`'s `-3.734 ms` kernel regret advantage while allowing adaptation if a workload lands inside the crossover gray zone or shifts on new hardware.
4. **Potential Disadvantages:** If `B_bypass` or `[c_low, c_high]` is mis-calibrated for a **different GPU architecture** (where crossover occurs at `4,096` bins instead of `12,288`), Tier 0 could permanently bypass adaptation on that unseen GPU unless paired with a periodic slow probe (e.g., 1 probe every $K_{\text{probe}} \approx 100$ chunks or architecture-keyed calibration).
5. **Computational Overhead:** Tier 0: **`< 0.0005 ms`** (`O(1)` integer check; measured `0.0003–0.0007 ms` in `overhead_aware_controller.py`). Tier 2: **`select = ~0.0007 ms`** plus `collision_prob` extraction (`0.36 ms` in Python today; `< 0.02 ms` target in C++/CUDA).
6. **Leak-Free Validation:** Fit `B_bypass`, `c_cut`, `c_low`, `c_high` strictly on `seed=1` (`tune_on_seed1` curves). Evaluate on `seeds 2..6`, *plus* synthetic out-of-calibration gray-zone Zipfian streams (`s = 0.3, 0.45, 0.6`, never seen during `seed=1` threshold fitting).

---

### Mechanism B — Strategy-Relevance-Aware Drift Detection (Contention Shift, Not Label JSD)

1. **Verified Problems Addressed:** Problems **3** and **4** (`167/168` JSD triggers without oracle arm change; `rotating_dynamic` `156`-event churn).
2. **Algorithmic Design:**
   Replace raw bin-label $\mathrm{JSD}(P_{t-1}, P_t)$ with a **permutation-invariant contention shift detector** built from cheap summary features already needed for telemetry:
   - Define the chunk contention signature $\mathbf{s}_t = [\log_{10}(\hat{c}_t),\, H_{\text{norm}, t},\, p_{\max, t}]$, where $\hat{c}_t = \frac{1}{M^2}\sum_b h_b^2$ is collision probability, $H_{\text{norm},t}$ is normalized entropy, and $p_{\max,t}$ is maximum bin share (all **strictly invariant to bin index permutation**, so hot-bin rotation produces $\Delta \mathbf{s}_t \approx \mathbf{0}$!).
   - Define **Contention-Relevance Score** $S_{\text{rel}}(t)$ using two multiplicative gates:
     $$S_{\text{rel}}(t) = \mathbb{I}\!\left(\left|\log_{10}\hat{c}_t - \log_{10}\hat{c}_{\text{ref}}\right| > \delta_c \;\lor\; \left|H_{\text{norm},t} - H_{\text{norm},\text{ref}}\right| > \delta_H\right) \;\land\; \mathbb{I}\!\left(R_{\text{cross}}(B, \hat{c}_t, \hat{c}_{\text{ref}}) = 1\right)$$
     where the **strategy-crossing relevance gate** $R_{\text{cross}} = 1$ iff **either** (a) $\hat{c}_t$ and $\hat{c}_{\text{ref}}$ fall on opposite sides of $c_{\text{cut}}$ (or enter the gray zone $[c_{\text{low}}, c_{\text{high}}]$) for $B \ge B_{\text{bypass}}$, **or** (b) observed chosen-arm kernel latency deviates significantly from its running EMA ($\left|k_{\text{obs}} - \hat{k}_a\right| > \kappa \cdot \text{MAD}_a$, catching non-collision hardware anomalies).
   - Update reference $(\hat{c}_{\text{ref}}, H_{\text{norm},\text{ref}})$ via exponential smoothing ($\beta = 0.2$) when stationary, resetting cleanly on $S_{\text{rel}}(t) = 1$.
3. **Expected Performance Benefit *(Design Hypothesis)*:** Drops unnecessary drift triggers on `rotating_dynamic` from **`39/40` (`156/160` pooled)** down to **`~0/40`** (`~100%` reduction), and eliminates triggers at `chunks 20, 30` of `scheduled_dynamic` where `moderate <-> extreme` skew keeps `Arm 1` optimal, while retaining **`0`-chunk detection delay** at `chunk 10` (`uniform <-> moderate_skew`) where `log10(c)` jumps `18×` (`-3.84 -> -2.54`) across $c_{\text{cut}}$.
4. **Potential Disadvantages:** Purely label-based shifts that preserve both collision probability and entropy (e.g., stride changes affecting L2 spatial coalescing without changing frequency spectrum) are only caught via the **observed-latency residual fallback** (`1`-chunk lag after execution), not zero-delay pre-kernel.
5. **Computational Overhead:** Eliminates `np.stack`, reference window buffering, and all `O(B)` dense `log2(p/m)` JSD passes (**saving `~0.84–1.04 ms/chunk` at `12,288` bins** vs. `JSDDriftDetector` / `OptimizedJSDDriftDetector` in `cpu_microbenchmark_summary.csv`!). Scalar check costs **`< 0.001 ms`**.
6. **Leak-Free Validation:** Calibrate $\delta_c, \delta_H, \kappa$ strictly from stationary vs. boundary deltas on `seed=1` `scheduled_dynamic` and `rotating_dynamic`. Measure true strategy-transition recall, false-trigger rate on `rotating_dynamic`, and detection delay on held-out `seeds 2..6`.

---

### Mechanism C — Selective Contextual Learning (Warm-Start, Arm-2 Pruning, Kernel-Scale Reward)

1. **Verified Problems Addressed:** Problems **1**, **4**, and **5** (cold-start regret, Arm 2 over-selection `27%–42%`, `alpha_boost` churn, `RewardNormalizer` E2E SNR collapse).
2. **Algorithmic Design:**
   Three targeted fixes inside `DisjointLinUCB` (invoked **only** in Tier 3 uncertainty / latency-anomaly states):
   - **C1. Non-Additive Net-Latency Reward (Fixes `3.55×` E2E SNR Collapse):**
     Instead of $u = -\ln(k_{\text{ms}} + \text{cpu\_ms})$, define reward from **kernel latency plus only marginal switching cost**, normalized against `seed=1` reference kernel scale:
     $$r_t = \mathrm{clip}\!\left(\frac{-\ln(k_t(a_t) + C_{\text{switch}}\,\mathbb{I}(a_t \ne a_{t-1})) - u_{\min}(B)}{u_{\max}(B) - u_{\min}(B)},\; 0,\; 1\right)$$
     Because constant host overhead cancels across arms when $a_t$ is already in Tier 3, removing `cpu_ms` from inside $\ln(\cdot)$ restores the full **`3.55×`** reward gap between `Arm 1` and `Arm 2` (`0.1319` vs. `0.0372` at `256` bins).
   - **C2. Physics-Informed 7D Context + Offline `seed=1` Regularized Prior:**
     Add the interaction term $\phi_6 = \hat{c}_t \cdot \log_2(B)$ (capturing the multiplicative bins × collision boundary), standardize using **fixed `seed=1` bounds** (eliminating `RunningStandardizer` non-stationarity across concatenated workloads), and initialize each arm around a **bounded offline prior** $(A_{a,0}, b_{a,0})$ fit on `seed=1` with shrunk confidence ($\omega_{\text{prior}} \in (0, 1)$, e.g. trace scaled so posterior adapts within `~5–10` new samples without locking to the last `seed=1` block like `exploratory_frozen_seed1_linucb` did!).
   - **C3. Eligible-Arm Pruning & No `alpha_boost`:**
     - **Remove `alpha_boost` completely** (`enable_alpha_boost=False`, proven superior in F3 `ablation_hooks_split.csv`); rely solely on **cooldown-gated posterior decay** (`decay_gamma = 0.5`) triggered *only* when $S_{\text{rel}}(t) = 1$.
     - **Conservative Arm-2 Dominance Mask:** On a calibrated GPU/bin regime where Arm 2 is strictly dominated by Arm 1 across `seed=1` (`20/20` repeat medians slower in every workload by `> delta_dom`) *and* Arm 1's observed latency matches expectation, restrict Tier 3 candidates to `{0, 1}` unless latency anomaly triggers a full 3-arm re-probe (`K_probe = 100` chunks or anomaly residual), cutting Arm-2 exploration pulls from `27%–42%` toward `< 2%`.
     - **Conservative `alpha`:** Reduce `alpha` from `0.5` to `0.15–0.25` in the contextual bandit when warm-started.
3. **Expected Performance Benefit *(Design Hypothesis)*:** Fixes cold-start `Arm 0` disasters (`-5 ms` saving potential on `256`-bin `uniform`), cuts `Arm 2` pulls by `> 90%`, eliminates the `3.55×` E2E accuracy drop, and removes `alpha_boost` oscillation (`-0.487 ms` already seen in F3).
4. **Potential Disadvantages:** Offline prior + Arm-2 pruning assumes `seed=1` kernel rankings are approximately right on the target hardware; on an unseen GPU with smaller per-SM shared memory where `Arm 2` wins under extreme skew, an overly aggressive static mask would suppress `Arm 2` unless overridden by the anomaly residual / periodic re-probe.
5. **Computational Overhead:** Zero overhead when bypassed by Tier 0 / Tier 2; inside Tier 3, Sherman–Morrison `OptimizedDisjointLinUCB` takes **`~0.081–0.091 ms/chunk`** (`0.036 ms` select + `0.054 ms` update locally).
6. **Leak-Free Validation:** Fit prior $(A_{a,0}, b_{a,0})$, scaler bounds, and dominance margin strictly on `seed=1`; evaluate without modification on `seeds 2..6` and on adversarial synthetic shifts where Arm 2 *is* artificially made optimal (testing latency-anomaly recovery).

---

### Mechanism D — Switching-Cost-Aware Control & Bounded Anti-Lock-In (Tier 4)

1. **Verified Problems Addressed:** Problems **4** and **6** (`201.5–231.6` churn switches; lack of expected-benefit justification before switching).
2. **Algorithmic Design:**
   Let $\hat{\mu}_a(x_t)$ be the predicted latency utility (mapped back to estimated milliseconds $\hat{k}_t(a) = \exp(-\hat{u}_t(a))$ or directly via expected kernel-time margin $\Delta \hat{k}_t = \hat{k}_t(a_{t-1}) - \hat{k}_t(a_{\text{cand}})$), or on Tier 2 rules use the `seed=1`-calibrated expected kernel delta $\Delta \hat{k}_{\text{rule}}(B, \hat{c}_t)$:
   - **Switching-Cost + Hysteresis Bar:** Permit a switch $a_{t-1} \to a_{\text{cand}}$ only if:
     $$\Delta \hat{k}_t > \hat{C}_{\text{switch}} + \tau_{\text{hyst}} \quad \land \quad \left((t - t_{\text{last\_switch}}) \ge T_{\text{cool}} \;\lor\; S_{\text{rel}}(t) = 1\right)$$
     where $\hat{C}_{\text{switch}} \ge 0$ is the empirically measured (or conservative lower-bound) CUDA switch cost and $\tau_{\text{hyst}}$ prevents tie oscillation near $c_{\text{cut}}$.
   - **Anti-Lock-In Safeguard (Guaranteed Escape from Suboptimal Arm):** Notice why `sample_once` suffered `+364.48 ms` collapse: permanent lock-in! To guarantee **zero permanent lock-in**:
     1. A strategy-relevant drift $S_{\text{rel}}(t) = 1$ **immediately bypasses $T_{\text{cool}}$** and forces fresh arm evaluation.
     2. Even without drift triggers, cap maximum un-rechecked hold duration at $K_{\text{max}}$ chunks (`decision_interval` / `K_max`), **and** if observed execution time $k_{\text{obs}}(a_{t-1})$ exceeds its running baseline by $>\kappa \cdot \text{MAD}$, immediately unlock `a_cand`.
3. **Expected Performance Benefit *(Design Hypothesis)*:** Collapses pointless `50/50` boundary switches (`201.5 -> ~3–6` switches across `800` pooled chunks) while guaranteeing fast recovery (`0–1` chunk) on true regime changes like `scheduled_dynamic` chunk `10`.
4. **Potential Disadvantages:** On `12,288`-bin `scheduled_dynamic`, `uniform <-> moderate_skew` transitions happen every `10` chunks (`0.073 ms/chunk` saving), so $T_{\text{cool}}$ must be `<= 5` chunks (and overridden by $S_{\text{rel}} = 1$) or hysteresis would delay beneficial `Arm 1 -> Arm 0` transitions.
5. **Computational Overhead:** `< 0.001 ms` (two scalar float comparisons per decision).
6. **Leak-Free Validation:** Verify anti-lock-in on `pooled_reversed_bins` and `pooled_random_blocks_seed10/20/30` (where `sample_once` failed `+364.48 ms`), asserting `regret_vs_best_fixed < 0` on `kernel_only` regardless of block order.

---

### Mechanism E — Host Computational Efficiency & Gating (Breaking the `0.0188 ms` Wall)

1. **Verified Problems Addressed:** Problems **2** and **6** (`0.36–2.35 ms/chunk` host CPU overhead > `0.0188 ms/chunk` GPU savings at `N = 2^20`).
2. **Algorithmic Design:**
   Phase 7.1–7.2 proved a fundamental lower bound: **in pure Python/NumPy (`np.random.default_rng` + `np.bincount`), even collision-only extraction costs `0.301–0.361 ms/chunk`**, which cannot beat `static_1` end-to-end at `N = 2^20`. Therefore, Mechanism E operates on **two layers**:
   - **Layer E1 (Host / Python Zero-Allocation Fast Path — Already Partially Validated in Phase 6):**
     - Reuse integer histogram `hist` directly: $\hat{c}_t = (\mathbf{h} \cdot \mathbf{h}) / M^2$ without float64 probability vectors unless Tier 3 is triggered; skip `freq_variance`, `shannon_entropy`, and dense JSD unless entering Tier 3 or $S_{\text{rel}} = 1$ checks `H_norm`.
     - Bounded decision gating (`reuse_streak < K_max`) triggered **only after confirming stability** ($|\hat{c}_t - \hat{c}_{t-1}|$ not probed every chunk if Tier 0 already bypassed `256–8,192` bins, OR probed at $K_{\text{check}}$ intervals).
   - **Layer E2 (GPU-Resident / C++ Telemetry Kernel — Necessary for True E2E Speedup at `N = 2^20..2^22`):**
     - Because `da_upload_chunk` *already* copies `d_input` over PCIe in every E2E run (`~1.0 ms` PCIe cost shared by `static_1`), launch a tiny **on-device strided warp-sketch kernel** (`M = 4,096` or `16,384` evenly-strided elements with seeded rotating offset) directly on `d_input` to compute scalar $(\hat{c}_t, p_{\max,t})$ in shared/warp registers and read back `8 bytes` (instead of CPU subsampling + `bincount` in Python!).
     - *Alternative Host Fallback:* If operating on host pointers before upload, implement collision counting in compiled C (`ctypes` inside `libdriftaware_hist` or Cython) with a pre-allocated zero-copy integer scratch array (eliminating NumPy dispatch/fancy indexing).
3. **Expected Performance Benefit *(Design Hypothesis — Requires Measurement)*:**
   - **With Tier 0 bypass alone on `pooled_all_bins_at_2p20` (where 75% of chunks are `256–8,192` bins):** cuts average host controller overhead by `~75%` automatically (`< 0.001 ms` on `600/800` chunks).
   - **With GPU/C++ strided `collision_prob` telemetry:** targets `< 0.015–0.030 ms/chunk` on `12,288` bins, which is below the `~0.073 ms/chunk` gain on `uniform` (`12,288` bins) and well below projected `~0.25–0.30 ms/chunk` gains at `N = 2^22`.
4. **Potential Disadvantages:**
   - GPU-resident telemetry before kernel dispatch requires a lightweight D2H sync (`8 bytes`), preventing asynchronous CPU/GPU pipelining across chunks unless predicted from chunk `t-1` (`lagged` mode, which had `69.5%` vs `62.1%` comparable accuracy in F2!).
   - Deterministic strided sampling (`i = offset + k * stride`) can alias periodic synthetic inputs if `stride` divides `num_bins` or input period; use a coprime/XOR-hashed stride per chunk.
5. **Computational Overhead Summary (Verified vs. Analytical Target):**

| Pipeline Stage | Unoptimized `baseline_driftaware` (Measured Local @ `12,288`) | Phase 6 `opt_rule_fast` (Measured Local @ `12,288`) | Proposed Hybrid (Pure-Python Host, Analytical) | Proposed Hybrid (C++/CUDA Telemetry + Bypass, Target) |
|---|---:|---:|---:|---:|
| Tier 0 Bypass (`B < 12,288`) | `1.11–1.63 ms` | `0.30–0.32 ms` *(bug: cutoff=256)* | **`~0.0005 ms`** | **`~0.0005 ms`** |
| Telemetry (`B >= 12,288`) | `1.0684 ms` | `0.3602 ms` | `~0.35 ms` *(still > margin)* | **`~0.010–0.030 ms`** *(target)* |
| Drift Check ($S_{\text{rel}}$) | `1.0422 ms` (`JSD`) | `0.0000 ms` | **`< 0.001 ms`** | **`< 0.001 ms`** |
| Select + Gate (`Tier 2` / `Tier 3`) | `0.1190 ms` | `0.0007 ms` | `0.001 ms` (Tier 2) / `0.037 ms` (Tier 3) | `0.001 ms` (Tier 2) / `< 0.010 ms` (Tier 3 C) |
| Update (`Tier 3` only) | `0.0517 ms` | `0.0000 ms` | `0.000 ms` (Tier 2) / `0.054 ms` (Tier 3) | `0.000 ms` (Tier 2) / `< 0.010 ms` (Tier 3 C) |
| **Total Expected (`12,288` steady)** | `2.3483 ms` (measured) | `0.3608 ms` (measured) | `~0.35 ms` (insufficient at `2^20`) | **`~0.012–0.040 ms` target** |

6. **Leak-Free Validation:** Benchmark pure-Python Tier 0+Tier 2+Tier 3 *separately* from C++/CUDA telemetry so software-logic gains and systems-implementation gains are cleanly attributed without confounding variables.

---

## 4. Formal Hybrid Decision Pseudocode & Mathematical Logic

```text
ALGORITHM: HybridStrategyAwareController (Calibrated Strictly on Seed 1)

STATE (persistent across chunks):
  B_bypass, c_cut, c_low, c_high       # From seed 1 (B_bypass=12288, c_low=0.5*c_cut, c_high=2.0*c_cut)
  delta_c, delta_H, kappa_anom         # Relevance & anomaly thresholds from seed 1
  C_switch, tau_hyst, T_cool, K_max    # Switch barrier, hysteresis, cooldown, max reuse cap
  bandit <- WarmStartLinUCB(dim=7, alpha=0.2, prior_seed1, enable_alpha_boost=False, decay_gamma=0.5)
  a_prev <- rule_default_arm (1), last_switch_t <- -T_cool, hold_streak <- 0
  c_ref <- None, H_ref <- None, ema_k[a] <- seed1_mean_k[a], mad_k[a] <- seed1_mad_k[a]

FUNCTION select_for_chunk(chunk_t, num_bins B, step t):
  // TIER 0: Single-winner bin regime bypass
  IF B < B_bypass AND NOT anomaly_mode:
      hold_streak <- hold_streak + 1
      IF (hold_streak % K_probe) != 0:   // rare sanity probe every K_probe=100 chunks
          RETURN (arm = 1, mode = "TIER0_BYPASS", used_bandit = False)

  // TIER 1: Decision-reuse check or fast permutation-invariant contention sketch
  IF hold_streak < K_max AND NOT recent_transition:
      (c_t, H_t) <- fast_sketch(chunk_t, B, sample_size=M)  // GPU warp sketch or C integer bincount
      anom <- |last_k_obs - ema_k[a_prev]| > kappa_anom * mad_k[a_prev]
      S_rel <- compute_relevance(c_t, H_t, c_ref, H_ref, c_cut, c_low, c_high, anom)
      IF NOT S_rel:
          hold_streak <- hold_streak + 1
          update_ema(c_ref, H_ref, c_t, H_t)
          RETURN (arm = a_prev, mode = "TIER1_REUSE", used_bandit = False)
  ELSE:
      (c_t, H_t, pmax_t) <- fast_sketch(chunk_t, B, sample_size=M)
      anom <- |last_k_obs - ema_k[a_prev]| > kappa_anom * mad_k[a_prev]
      S_rel <- compute_relevance(c_t, H_t, c_ref, H_ref, c_cut, c_low, c_high, anom)

  // TIER 2: Rule-first confident regime check
  a_rule <- (0 IF (B >= B_bypass AND c_t < c_cut) ELSE 1)
  in_confident_zone <- (B >= B_bypass) AND (c_t <= c_low OR c_t >= c_high) AND NOT anom

  IF in_confident_zone:
      a_cand <- a_rule
      est_saving_ms <- seed1_expected_margin(B, c_t, a_cand, a_prev)
      used_bandit <- False
  ELSE:
      // TIER 3: Selective Cost-Aware LinUCB in gray zone / anomaly
      x_t <- fixed_scale_7d([1.0, c_t, H_t, pmax_t, delta_c, log2(B), c_t * log2(B)])
      eligible <- ({0, 1, 2} IF anom ELSE eligible_arms_for_bins(B))  // masks dominated Arm 2 when safe
      a_cand, ucb_scores, max_bonus <- bandit.select_masked(x_t, eligible, apply_decay=S_rel)
      est_saving_ms <- map_score_diff_to_ms(ucb_scores[a_cand] - ucb_scores[a_prev])
      used_bandit <- True

  // TIER 4: Switching-cost hysteresis & anti-lock-in gate
  a_final <- a_cand
  IF a_cand != a_prev:
      cooldown_ok <- (t - last_switch_t >= T_cool) OR S_rel OR anom
      IF NOT cooldown_ok OR (est_saving_ms < C_switch + tau_hyst AND NOT S_rel):
          a_final <- a_prev
      ELSE:
          last_switch_t <- t

  a_prev <- a_final; hold_streak <- 0; update_ema(c_ref, H_ref, c_t, H_t)
  RETURN (arm = a_final, used_bandit = used_bandit, S_rel = S_rel)

FUNCTION observe_feedback(decision, obs_kernel_ms, switch_occurred):
  update_ema_and_mad(ema_k[decision.arm], mad_k[decision.arm], obs_kernel_ms)
  last_k_obs <- obs_kernel_ms
  IF decision.used_bandit AND (decision.max_bonus > eps_unc OR decision.S_rel):
      r_net <- kernel_relative_reward(obs_kernel_ms, C_switch * int(switch_occurred), B)
      bandit.update(decision.arm, r_net, x_t)
```

---

## 5. Fair Experimental Validation Protocol (Next Phase)

### 5.1 Controllers Compared on Identical Streams
1. **`static_0`**, **`static_1`**, **`static_2`** (fixed baselines + empirical `best_fixed` & hindsight `oracle`).
2. **Existing `rule_based`** (`src/adaptive_controller.py`) and Phase 6 **`opt_rule_fast`**.
3. **Existing `full_driftaware`** (`driftaware_full_curr`) and Phase 6 **`opt_combined_exact`**.
4. **Proposed `hybrid_strategy_aware`** (plus ablations isolating Mechanisms A+B, C, D, and E1 vs E2 GPU/C++ telemetry).

### 5.2 Workload Matrix, Seed Separation & Sample-Size Requirements
- **Tuning Split (Strict Isolation):** **`seed = 1` ONLY** for all thresholds (`B_bypass`, `c_cut`, `c_low`, `c_high`, $\delta_c$, $\delta_H$, $\tau_{\text{hyst}}$), fixed feature scaler, and warm-start prior. Zero inspection of test seeds during calibration.
- **Held-Out Validation Split:** **`n = 5` (recommended `n = 10` if budget permits)** genuinely **independent random workload seeds (`seeds 2..6` or `2..11`)** across:
  - Standard 5 workloads (`uniform`, `moderate_skew`, `extreme_skew`, `scheduled_dynamic`, `rotating_dynamic`),
  - **Out-of-calibration Gray-Zone Dynamic Streams:** e.g., stepped `Zipf s ∈ {0.0, 0.35, 0.55, 0.85, 1.4}` (directly testing whether Tier 3 LinUCB adds measurable value over fixed `rule_based` where $c_{\text{cut}}$ was not trained!),
  - **Pooled Reordered Streams:** `default`, `reversed_bins`, and randomized block permutations.
- **Sizes & Bin Counts:** `N ∈ {2^20, 2^22}` × `num_bins ∈ {256, 4096, 8192, 12288}` (specifically filling the missing `N = 2^22 × 12,288` cell!).
- **Statistical Power & CIs:** Report **paired mean differences** and **`95%` percentile/t-bootstrap CIs** across the **`n_streams = n_seeds × n_workloads` (`>= 25` independent streams)**—never treating repeat-sampling clones of one seed as independent workload seeds. At `n = 25` paired streams (like Phase 6 CPU benchmarks, where `25/25` consistency easily achieved `p < 1e-4`), a sign/Wilcoxon test has `> 90%` power for consistent medium-to-large effects (`d >= 0.7`), while `n = 10` independent seeds (`50` streams) resolves small kernel differences (`~0.02 ms/chunk`).

### 5.3 Strict Measurement Scope Separation
Every result table must separately report:
1. **`kernel_only` (Measured GPU / Replay-Derived):** Isolated CUDA kernel execution time without host CPU time.
2. **Host `CPU Overhead` (Measured):** Breakdown into telemetry, drift check, selection, update (`time.perf_counter_ns()`).
3. **`live_gpu_e2e` (Measured Wall-Clock on Same Machine — NO replay subtraction, NO per-chunk untimed `warmup=5` hiding switch costs!):** True end-to-end wall time including `H2D + telemetry + selection + CUDA kernel + D2H + update` across consecutive cold chunks.
4. **Telemetry/Replay Provenance:** Never mix replay-derived estimates (`e2e_with_host_cpu`) in the same table column as true live wall-clock GPU runs (`live_gpu_e2e`).

---

## 6. Acceptance Criteria (Go / No-Go Gates)

Implementation passes into acceptance **only if all 5 quantitative gates pass** on held-out independent test seeds (`seeds 2..6`):
1. **Correctness Gate:** **`100%`** histogram bit-equality against `np.bincount` across every chunk, seed, and policy (`0` mismatches).
2. **Kernel-Only Dominance Gate (`>= rule_based`, `>> full_driftaware`):**
   - Matches `rule_based` within `<= +0.05 ms` on standard `256` & `12,288` bin streams (`0` regression) while beating `full_driftaware` across every setting (`paired 95% CI < 0`), **and** outperforms `rule_based` on gray-zone (`s ∈ [0.3, 0.6]`) / cross-regime shifts.
3. **True End-to-End Beat-Best-Fixed Gate (Live GPU Wall-Clock):**
   - At `N = 2^22, num_bins = 12,288` (and pooled multi-bin streams with Tier 0 bypass + Tier 1 GPU/C++ telemetry), **Hybrid E2E wall-clock time must strictly beat `static_1` (`best_fixed`)** with the paired `95%` CI of `(Hybrid_E2E - static_1_E2E)` strictly `< 0` (`regret_vs_best_fixed_e2e < 0`).
4. **Overhead Gate:** Steady-state per-chunk host/controller overhead `<= 0.030 ms/chunk` amortized (with C++/CUDA telemetry) and `< 0.002 ms/chunk` in Tier 0 bypassed bin regimes.
5. **Stability & Anti-Lock-In Gate:** `rotating_dynamic` triggers `<= 2` drift events per 40 chunks (vs. `39/40` baseline) and switches `<= 8` times across `800` pooled chunks (vs. `201.5` baseline), while maintaining `regret_vs_best_fixed < 0` on all reversed/shuffled pooled orderings.

---

## 7. Scientific Recommendation: Is Implementation Justified?

**Conditional Recommendation: `YES — ONLY IF paired with C++/CUDA telemetry and gray-zone/large-chunk validation; NO if restricted purely to Python at N = 2^20 on the existing 5 workloads.`**

Specifically:
- **Do NOT implement in pure Python for `N = 2^20` alone:** As proven in Phases 6, 7.1, and 7.2, `rule_based` already gets `97.9%–100.0%` accuracy (`-3.734 ms` regret) in `kernel_only`, and Python `np.bincount` (`0.30–0.36 ms`) hits an unbreakable overhead floor `19×` larger than the `0.0188 ms/chunk` GPU margin at `N = 2^20`. Adding hybrid gating in pure Python cannot deliver end-to-end speedup over `static_1` on that setting.
- **DO implement as the Phase 8 experimental controller if executed alongside two necessary extensions:**
  1. **Systems completion (Mechanism E2):** Complete Colab `--live-gpu` baseline validation, then move `collision_prob` subsampling into a tiny **CUDA warp-strided kernel / C fast path** (`< 0.03 ms`) and include **`N = 2^22` × `12,288` bins**, creating realistic headroom for genuine live end-to-end speedup over `static_1`.
  2. **Benchmark richness (Mechanisms A–D):** Test on continuous/intermediate skews (`Zipf s ∈ [0.25, 0.7]`), finer bin sweeps, and multi-GPU targets where static seed-1 thresholds blur into genuine contextual uncertainty—demonstrating statistically significant value of selective, switching-cost-aware adaptive control over both `static_1` and brittle static rules.
