import { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Compass,
  FlaskConical,
  ShieldAlert,
} from 'lucide-react';
import { useJsonBundle } from '../hooks/useJsonBundle';
import { ProvenanceBadge } from '../components/ProvenanceBadge';
import { SectionHeader } from '../components/SectionHeader';
import { FilterBar } from '../components/FilterBar';
import { CaveatBanner } from '../components/CaveatBanner';
import type {
  DataManifest,
  F3AblationsBundle,
  HostOverheadBundle,
  ReplayResultsBundle,
} from '../types/research';

type EvidenceStatus =
  | 'Supported by current experiments'
  | 'Partially supported'
  | 'Exploratory'
  | 'Requires further experiments';

interface ClaimEntry {
  id: string;
  claim: string;
  source: string;
  evidence: string;
  status: EvidenceStatus;
  limitation: string;
}

interface ReplayMainRow {
  setting: string;
  eval_scope: string;
  timing_mode: string;
  controller: string;
  cum_time_ms_mean: number;
  regret_vs_best_fixed_ms_mean: number;
  accuracy_pct_mean: number;
}

interface SensitivityRow {
  analysis: string;
  setting: string;
  controller: string;
  regret_vs_best_fixed_ms_mean: number;
}

interface ExploratoryRow {
  setting: string;
  eval_scope: string;
  cum_time_ms: number;
  regret_vs_best_fixed_ms: number;
  accuracy_pct: number;
}

interface ResearchInsightsPageProps {
  manifest: DataManifest;
}

const STATUS_STYLES: Record<EvidenceStatus, string> = {
  'Supported by current experiments':
    'border-emerald-500/35 bg-emerald-500/10 text-emerald-300',
  'Partially supported':
    'border-amber-500/35 bg-amber-500/10 text-amber-300',
  Exploratory: 'border-cyan-500/35 bg-cyan-500/10 text-cyan-300',
  'Requires further experiments':
    'border-rose-500/35 bg-rose-500/10 text-rose-300',
};

const FRAMEWORK_STEPS = [
  {
    idx: '01',
    title: 'Input Workload Chunk',
    module: 'src/data_generator.py',
    desc: 'Sequential int32 bin-index chunks (2¹⁸, 2²⁰, 2²² elements; 256–12,288 bins).',
  },
  {
    idx: '02',
    title: 'Extract Runtime Features',
    module: 'src/feature_extractor.py',
    desc: 'extract_subsample_features / ChunkFeatureExtractor computes collision_prob, normalized_entropy, max_bin_share, and jsd_prev.',
  },
  {
    idx: '03',
    title: 'Estimate Contention & Skew',
    module: 'src/contention_estimator.py',
    desc: 'estimate_contention_from_probs computes statistical atomic-contention proxy (collision_prob, contention_score, effective_active_bins).',
  },
  {
    idx: '04',
    title: 'Detect Distribution Drift',
    module: 'src/drift_detector.py',
    desc: 'JSDDriftDetector compares base-2 Jensen–Shannon divergence against seed-1 calibrated jsd_thresholds_by_bins.',
  },
  {
    idx: '05',
    title: 'Select Aggregation Strategy',
    module: 'src/adaptive_controller.py · src/linucb.py',
    desc: '6D DisjointLinUCB (with online RunningStandardizer) or seed-1 fitted 2D rule_based policy selects Arm 0, 1, or 2.',
  },
  {
    idx: '06',
    title: 'Observe Execution Feedback',
    module: 'src/linucb.py (RewardNormalizer)',
    desc: 'Bandit feedback observes ONLY the selected arm latency total_ms = kernel_ms + cpu_overhead_ms -> r_t in [0, 1].',
  },
  {
    idx: '07',
    title: 'Update Controller State',
    module: 'src/linucb.py (DisjointLinUCB.update)',
    desc: 'Updates chosen arm ridge matrix A_a += x xᵀ and response b_a += r x; solves via np.linalg.solve.',
  },
  {
    idx: '08',
    title: 'Apply Drift Hooks (If Enabled)',
    module: 'src/linucb.py (Mechanisms A & B)',
    desc: 'Triggers temporary alpha boost (enable_alpha_boost) and cooldown-guarded posterior decay γ (enable_decay).',
  },
];

const LIMITATIONS = [
  {
    title: 'Single NVIDIA Tesla T4 GPU Evaluated',
    detail: 'All 7,200 raw timing rows and 144,000 repeats were recorded on one Colab Tesla T4 (CUDA 13.0, Driver 580.82.07).',
    effect:
      'Kernel crossover points (such as Arm 0 beating Arm 1 on 12,288-bin uniform chunks) reflect Tesla T4 shared-memory and global atomic characteristics and cannot be extrapolated to Ampere/Hopper/AMD GPUs without new benchmarks.',
  },
  {
    title: 'Host Overhead Measured on Colab Intel Xeon (2.00 GHz)',
    detail: 'colab_host_overhead.csv records Python feature extraction and LinUCB latencies on a shared Colab Xeon CPU (0.7488 ms steady-state median).',
    effect:
      'End-to-end (e2e_with_colab_cpu) conclusions are coupled to this CPU-host dispatch model; faster hosts or GPU-resident feature extraction would change the host-vs-kernel balance.',
  },
  {
    title: 'Limited Workload & Seed Coverage',
    detail: 'Experiments cover 5 synthetic distributions across only seed 1 (tuning) and seed 2 (held-out evaluation).',
    effect:
      'Confidence in generalization to unseen real-world data streams, adversarial skew sequences, or diverse chunk sizes beyond 2¹⁸–2²² remains limited.',
  },
  {
    title: 'F3 Runs Share One Seed-2 Workload Stream',
    detail: 'F3’s 30 LinUCB runs vary 5 repeat-sampling seeds × 6 tie-break orders on the single seed-2 timing stream.',
    effect:
      'Reported 95% bootstrap CIs quantify replay sampling and tie-break variance on seed 2, NOT variance across 30 independent workload realizations.',
  },
  {
    title: 'F4 Controller Evidence Review Was PARTIAL',
    detail: 'All 72 unit tests pass, but F4 audit noted that test_no_future_chunk_leakage_current_and_lagged_modes tested evaluate_policy_stream on a 5-chunk prefix and a manual DisjointLinUCB loop.',
    effect:
      'Direct regression testing of evaluate_policy_stream over a full 10-chunk future-corrupted stream remains a documented unit-test gap.',
  },
  {
    title: 'Reconstructed Per-Chunk Timeline (Not Saved Live Trace)',
    detail: 'F2 and F3 saved aggregate CSVs rather than per-chunk arm-selection logs.',
    effect:
      'The 40-chunk scheduled_dynamic timeline on Page 4 is a deterministic median_only reconstruction on a fresh slice, not an original saved execution log.',
  },
  {
    title: 'Replay Excludes Real CUDA Strategy-Switching Costs',
    detail: 'Trace-driven replay sums per-chunk timings from pre-benchmarked arms.',
    effect:
      'Any real runtime penalties from switching kernels (workspace buffer allocation, instruction-cache coldness, CUDA stream overhead) are omitted, making adaptive switching appear cleaner than in live multi-kernel execution.',
  },
  {
    title: 'No Nsight Hardware Profiler Measurements Exist',
    detail: 'Raw CSVs record CUDA event elapsed times (kernel_ms, memset_ms, H2D/D2H) and output correctness only.',
    effect:
      'Attributions regarding SM occupancy, memory bandwidth (GB/s), GPU utilization %, or warp stall causes cannot be claimed from measured telemetry.',
  },
  {
    title: 'Multi-GPU Generalization Not Tested',
    detail: 'Benchmark harness runs strictly single-device (cudaGetDevice(&dev)).',
    effect:
      'Multi-GPU scaling, NVLink/PCIe multi-device partitioning, and cross-GPU load balancing are outside the current experimental evidence.',
  },
];

const FUTURE_DIRECTIONS = [
  {
    category: 'Experimental Generalization',
    items: [
      'Evaluate >= 10 independent workload seeds beyond seed 1/2 to establish true multi-seed statistical variance.',
      'Benchmark broader distribution shifts (gradual linear drift, multi-modal hot spots, bursty real-world trace datasets).',
      'Test across multiple NVIDIA GPU architectures (Ampere, Ada, Hopper) to verify where strategy crossovers shift.',
    ],
  },
  {
    category: 'Runtime Efficiency',
    items: [
      'Implement GPU-fused/kernel-side skew and JSD feature estimation to eliminate the 0.514 ms/chunk CPU subsample + transfer penalty.',
      'Lower controller decision latency or execute lightweight threshold/bandit logic directly on GPU/C++ extension.',
      'Benchmark live CUDA strategy switching end-to-end and explicitly measure buffer/cache switching costs.',
    ],
  },
  {
    category: 'Validation',
    items: [
      'Add end-to-end future-suffix corruption tests directly inside evaluate_policy_stream (closing the F4 PARTIAL test gap).',
      'Expand counterfactual-feedback isolation tests across lagged, amortized, and drift-hook variants.',
      'Add long-horizon (> 1,000 chunk) online adaptation stress tests comparing LinUCB against rule-based baselines.',
    ],
  },
  {
    category: 'Profiling (Nsight)',
    items: [
      'Capture Nsight Systems (nsys) timelines for H2D/kernel/D2H overlap and multi-stream launch overhead.',
      'Collect Nsight Compute (ncu) hardware counters: actual achieved SM occupancy, L2/DRAM bandwidth, shared-memory bank conflicts, and atomic stall percentages.',
      'Link verified kernel execution traces to the contention proxy score.',
    ],
  },
];

export function ResearchInsightsPage({ manifest }: ResearchInsightsPageProps) {
  const [statusFilter, setStatusFilter] = useState('all');

  const replayState = useJsonBundle<ReplayResultsBundle>('replay_results.json');
  const f3State = useJsonBundle<F3AblationsBundle>('f3_ablations.json');
  const hostState = useJsonBundle<HostOverheadBundle>('host_overhead.json');

  const claims: ClaimEntry[] = useMemo(() => {
    const mainRows =
      replayState.status === 'ready' && replayState.data
        ? (replayState.data.main_results as unknown as ReplayMainRow[])
        : [];
    const sensRows =
      replayState.status === 'ready' && replayState.data
        ? (replayState.data.sensitivity as unknown as SensitivityRow[])
        : [];
    const expRows =
      f3State.status === 'ready' && f3State.data
        ? (f3State.data.exploratory_frozen_seed1 as unknown as ExploratoryRow[])
        : [];
    const hostMed =
      hostState.status === 'ready' && hostState.data
        ? hostState.data.steady_state_medians_excl_chunk0_ms
        : null;

    const findMain = (setting: string, scope: string, ctrl: string) =>
      mainRows.find(
        (r) =>
          r.setting === setting &&
          r.eval_scope === scope &&
          r.timing_mode === 'repeat_sampled' &&
          r.controller === ctrl,
      );

    const rb12k = findMain('bins_12288_at_2p20', 'kernel_only', 'rule_based');
    const rbPool = findMain('pooled_all_bins_at_2p20', 'kernel_only', 'rule_based');
    const da12kKernel = findMain('bins_12288_at_2p20', 'kernel_only', 'driftaware_full_curr');
    const da12kE2e = findMain('bins_12288_at_2p20', 'e2e_with_colab_cpu', 'driftaware_full_curr');
    const rb12kE2e = findMain('bins_12288_at_2p20', 'e2e_with_colab_cpu', 'rule_based');
    const sOnceDefault = findMain('pooled_all_bins_at_2p20', 'kernel_only', 'sample_once');
    const sOnceWorst = sensRows
      .filter((r) => r.controller === 'sample_once' && r.analysis === 'sensitivity_pooled_ordering')
      .sort((a, b) => b.regret_vs_best_fixed_ms_mean - a.regret_vs_best_fixed_ms_mean)[0];

    const pair12kDecay = f3State.data?.paired_ci_comparisons?.find(
      (p) =>
        p.setting === 'bins_12288_at_2p20' &&
        p.eval_scope === 'kernel_only' &&
        p.comparison === 'full - no_decay',
    );
    const pair12kBoost = f3State.data?.paired_ci_comparisons?.find(
      (p) =>
        p.setting === 'bins_12288_at_2p20' &&
        p.eval_scope === 'kernel_only' &&
        p.comparison === 'full - no_alpha_boost',
    );
    const exp12k = expRows.find(
      (e) => e.setting === 'bins_12288_at_2p20' && e.eval_scope === 'kernel_only',
    );

    return [
      {
        id: 'claim-1',
        claim:
          'The three CUDA aggregation strategies exhibit distinct skew- and bin-dependent performance regimes.',
        source: 'raw/gpu_timings_*.csv (seed 1 & 2, 7,200 rows)',
        evidence:
          'At 256–8,192 bins (2²⁰ elements), Arm 1 (shared_histogram) dominates all 5 workloads. At 12,288 bins, Arm 0 (global_atomic) wins uniform chunks (0.1197 ms vs. 0.1923 ms) while Arm 1 wins skewed chunks (moderate/extreme/rotating).',
        status: 'Supported by current experiments',
        limitation: 'Verified only on a single NVIDIA Tesla T4 GPU with int32 chunks.',
      },
      {
        id: 'claim-2',
        claim: 'Rule-based control performs strongly in kernel-only evaluation.',
        source: 'replay_main_results.csv, F3 ablation_summary.csv',
        evidence: rb12k && rbPool
          ? `rule_based achieves ${rb12k.regret_vs_best_fixed_ms_mean.toFixed(3)} ms regret (${rb12k.accuracy_pct_mean.toFixed(1)}% acc.) at 12,288 bins and ${rbPool.regret_vs_best_fixed_ms_mean.toFixed(3)} ms (${rbPool.accuracy_pct_mean.toFixed(2)}% acc.) pooled, outperforming both static_1 and DriftAware Full.`
          : 'rule_based outperforms static_1 and DriftAware Full across 12,288-bin and pooled kernel_only settings.',
        status: 'Supported by current experiments',
        limitation: 'Assumes kernel_only scope (excludes CPU overhead and CUDA switching costs).',
      },
      {
        id: 'claim-3',
        claim: 'Host-side decision overhead outweighs GPU kernel savings at 2²⁰ elements.',
        source: 'raw/colab_host_overhead.csv + replay_main_results.csv',
        evidence: hostMed && rb12kE2e && da12kE2e
          ? `Colab Xeon steady-state decision overhead is ${hostMed.total_decision_ms_colab.toFixed(4)} ms/chunk (feat ${hostMed.feat_extract_ms_colab.toFixed(4)} ms), exceeding ~0.019 ms/chunk kernel savings. In e2e_with_colab_cpu at 12,288 bins, rule_based is +${rb12kE2e.regret_vs_best_fixed_ms_mean.toFixed(2)} ms and DriftAware is +${da12kE2e.regret_vs_best_fixed_ms_mean.toFixed(2)} ms vs. static_1.`
          : 'Colab Xeon host overhead (~0.749 ms/chunk) exceeds ~0.019 ms/chunk GPU kernel gain.',
        status: 'Supported by current experiments',
        limitation: 'Host timing reflects Colab Xeon CPU; GPU-fused feature extraction has not been tested.',
      },
      {
        id: 'claim-4',
        claim:
          'Full DriftAware has not demonstrated end-to-end superiority over the best fixed strategy in current experiments.',
        source: 'replay_main_results.csv & ablation_summary.csv',
        evidence: da12kKernel && da12kE2e
          ? `driftaware_full_curr incurs +${da12kKernel.regret_vs_best_fixed_ms_mean.toFixed(3)} ms regret (${da12kKernel.accuracy_pct_mean.toFixed(1)}% acc.) in kernel_only and +${da12kE2e.regret_vs_best_fixed_ms_mean.toFixed(3)} ms in e2e_with_colab_cpu at 12,288 bins; even N=10 amortization remains slower than static_1 E2E.`
          : 'driftaware_full_curr trails best_fixed in both kernel_only and e2e_with_colab_cpu.',
        status: 'Supported by current experiments',
        limitation: 'Short 200-chunk evaluation streams impose cold-start exploration cost relative to a simple 2D boundary.',
      },
      {
        id: 'claim-5',
        claim: 'Workload block ordering strongly affects sample_once behavior in pooled streams.',
        source: 'processed/replay_sensitivity.csv + replay_main_results.csv',
        evidence: sOnceDefault && sOnceWorst
          ? `sample_once (k=3) achieves +${sOnceDefault.regret_vs_best_fixed_ms_mean.toFixed(3)} ms in default order (256 bins first) but collapses to +${sOnceWorst.regret_vs_best_fixed_ms_mean.toFixed(2)} ms (${sOnceWorst.setting}) when a 12,288-bin uniform block lands first, whereas rule_based remains -3.40 to -3.73 ms.`
          : 'sample_once regret shifts from +0.596 ms (default order) up to +364.48 ms under shuffled/reversed block ordering.',
        status: 'Supported by current experiments',
        limitation: 'Observed in concatenated synthetic benchmark streams without real stream resets.',
      },
      {
        id: 'claim-6',
        claim: 'JSD drift hooks have setting-dependent effects on DisjointLinUCB.',
        source: 'ablation_hooks_split.csv & F3_FINAL_VALIDATION_REPORT.md',
        evidence: pair12kDecay && pair12kBoost
          ? `At 12,288 bins (kernel_only), posterior decay improves performance (full - no_decay = ${pair12kDecay.mean_diff_ms.toFixed(4)} ms, 95% CI [${pair12kDecay.ci95_low_ms.toFixed(4)}, ${pair12kDecay.ci95_high_ms.toFixed(4)}]), while alpha_boost adds switching churn (full - no_alpha_boost = +${pair12kBoost.mean_diff_ms.toFixed(4)} ms, CI [+${pair12kBoost.ci95_low_ms.toFixed(4)}, +${pair12kBoost.ci95_high_ms.toFixed(4)}]). In pooled_all_bins_at_2p20, full - no_hooks includes 0.`
          : 'Posterior decay helps at 12,288 bins while alpha boost increases switching churn on rotating_dynamic.',
        status: 'Partially supported',
        limitation: 'Derived from 30 shared runs on a single seed-2 stream (not 30 independent workload seeds).',
      },
      {
        id: 'claim-7',
        claim: 'Post-hoc frozen seed-1 LinUCB weights generalize poorly to seed 2.',
        source: 'f3_ablation_seed2/exploratory_frozen_seed1_linucb.csv',
        evidence: exp12k
          ? `Freezing seed-1 trained weights at 12,288 bins yields ${exp12k.cum_time_ms.toFixed(2)} ms (+${exp12k.regret_vs_best_fixed_ms.toFixed(2)} ms regret, ${exp12k.accuracy_pct.toFixed(1)}% acc.) because weights reflect seed 1’s terminal regime.`
          : 'Post-hoc frozen seed-1 LinUCB fails on 12,288-bin and pooled seed-2 streams.',
        status: 'Exploratory',
        limitation: 'Defined post-hoc as an exploratory diagnostic check rather than a pre-specified hypothesis.',
      },
      {
        id: 'claim-8',
        claim: 'Generalization across independent workload seeds, newer GPU architectures, and GPU-fused feature extraction.',
        source: 'Gap analysis across F4, F5, F6 reports',
        evidence:
          'Current data covers only seed 1/2 on one Tesla T4 with CPU host overhead and trace-driven replay lacking switching costs or Nsight hardware counters.',
        status: 'Requires further experiments',
        limitation: 'Cannot be validated from existing repository CSVs; requires new GPU benchmarks.',
      },
    ];
  }, [replayState, f3State, hostState]);

  const filteredClaims = useMemo(() => {
    if (statusFilter === 'all') return claims;
    return claims.filter((c) => c.status === statusFilter);
  }, [claims, statusFilter]);

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-8"
    >
      {/* 5.1 Research Problem and Framework */}
      <section className="space-y-4">
        <SectionHeader
          title="Research Problem & DriftAware GPU Framework"
          description="Adaptive CUDA histogram aggregation under dynamic skew and bin-count shifts (hardware baseline: NVIDIA Tesla T4, 580.82.07 driver)."
          provenance="conceptual_illustration"
          methodologyNote="Terminology aligns with src/data_generator.py, src/feature_extractor.py, src/contention_estimator.py, src/drift_detector.py, src/linucb.py, and src/adaptive_controller.py."
        />

        <div className="rounded-xl border border-slate-800 bg-[#111827]/90 p-5 text-xs leading-relaxed text-slate-300">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <BookOpen className="h-4 w-4 text-cyan-400" />
            Core Research Problem
          </div>
          <p className="mt-2">
            GPU parallel histogram aggregation exhibits strong kernel sensitivity to both{' '}
            <strong className="text-slate-100">input skew</strong> and{' '}
            <strong className="text-slate-100">bin count</strong>. A fixed kernel (<span className="font-mono-metric">global_atomic</span>,{' '}
            <span className="font-mono-metric">shared_histogram</span>, or{' '}
            <span className="font-mono-metric">privatized_histogram</span>) that excels in one regime can lag in another when chunk distributions shift mid-stream. DriftAware GPU investigates pairing lightweight runtime statistical features and Jensen–Shannon divergence drift signals with online contextual bandit control (<span className="font-mono-metric">DisjointLinUCB</span>) vs. simple threshold rules (<span className="font-mono-metric">rule_based</span>).
          </p>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-4">
            <span className="text-xs font-semibold text-slate-200">
              Implemented 8-Stage Control &amp; Feedback Pipeline
            </span>
            <ProvenanceBadge kind="conceptual_illustration" />
          </div>

          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {FRAMEWORK_STEPS.map((st, i) => (
              <div
                key={st.idx}
                className="flex flex-col justify-between rounded-lg border border-slate-800 bg-slate-900/60 p-3"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="font-mono-metric text-[11px] font-bold text-cyan-400">
                      Step {st.idx}
                    </span>
                    {i < FRAMEWORK_STEPS.length - 1 && (
                      <ArrowRight className="h-3.5 w-3.5 text-slate-600" />
                    )}
                  </div>
                  <div className="mt-1 text-xs font-semibold text-slate-100">{st.title}</div>
                  <div className="mt-0.5 font-mono-metric text-[10px] text-slate-500">
                    {st.module}
                  </div>
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-slate-400">{st.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* 5.2 Claims and Evidence Matrix */}
      <section className="space-y-4">
        <SectionHeader
          title="Claims & Experimental Evidence Matrix"
          description="Transparent synthesis of what the completed experiments prove vs. what remains unverified."
          provenance="replay_derived"
          methodologyNote={`Cross-checked against ${manifest.total_source_files} source artifacts, F3_FINAL_VALIDATION_REPORT.md, and F6_FINAL_ANALYSIS_REPORT.md.`}
        />

        <FilterBar
          controls={[
            {
              id: 'claims-status-filter',
              label: 'Validation Status',
              value: statusFilter,
              options: [
                { value: 'all', label: `All claims (${claims.length})` },
                { value: 'Supported by current experiments', label: 'Supported by current experiments' },
                { value: 'Partially supported', label: 'Partially supported' },
                { value: 'Exploratory', label: 'Exploratory' },
                { value: 'Requires further experiments', label: 'Requires further experiments' },
              ],
              onChange: setStatusFilter,
            },
          ]}
        />

        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-[#111827]">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="px-4 py-2.5 font-medium">Research Claim</th>
                <th className="px-4 py-2.5 font-medium">Supporting Dataset / Source</th>
                <th className="px-4 py-2.5 font-medium">Verified Evidence</th>
                <th className="px-4 py-2.5 font-medium">Validation Status</th>
                <th className="px-4 py-2.5 font-medium">Limitation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {filteredClaims.map((row) => (
                <tr key={row.id} className="align-top hover:bg-slate-800/30">
                  <td className="px-4 py-3 font-medium text-slate-100 min-w-[200px]">
                    {row.claim}
                  </td>
                  <td className="px-4 py-3 font-mono-metric text-[11px] text-cyan-300 min-w-[170px]">
                    {row.source}
                  </td>
                  <td className="px-4 py-3 leading-relaxed text-slate-300 min-w-[260px]">
                    {row.evidence}
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap">
                    <span
                      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${STATUS_STYLES[row.status]}`}
                    >
                      {row.status === 'Supported by current experiments' ? (
                        <CheckCircle2 className="h-3 w-3" />
                      ) : (
                        <AlertTriangle className="h-3 w-3" />
                      )}
                      {row.status}
                    </span>
                  </td>
                  <td className="px-4 py-3 leading-relaxed text-slate-400 min-w-[200px]">
                    {row.limitation}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 5.3 Prominent Limitations & Threats to Validity */}
      <section className="space-y-4">
        <SectionHeader
          title="Limitations & Threats to Validity"
          description="Explicit scope constraints and audit gaps required for accurate interpretation of all dashboard figures."
          provenance="derived_metric"
        />

        <CaveatBanner
          severity="limitation"
          title="Critical Boundary Conditions on Experimental Claims"
          message="These nine limitations are integral to the scientific findings in F3, F4, and F6 reports. None of the gaps below can be resolved without new GPU/test runs."
        />

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {LIMITATIONS.map((lim) => (
            <div
              key={lim.title}
              className="rounded-xl border border-rose-500/25 bg-[#111827]/95 p-4 text-xs"
            >
              <div className="flex items-start gap-2 font-semibold text-rose-200">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                <span>{lim.title}</span>
              </div>
              <p className="mt-2 leading-relaxed text-slate-300">{lim.detail}</p>
              <p className="mt-2 border-t border-slate-800 pt-2 text-[11px] leading-relaxed text-slate-400">
                <strong className="text-slate-300">Effect on interpretation: </strong>
                {lim.effect}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* 5.4 Future Research Directions */}
      <section className="space-y-4">
        <SectionHeader
          title="Future Research Directions (Not Completed Experiments)"
          description="Concrete engineering and experimental next steps derived directly from the observed bottlenecks and validation gaps."
          provenance="conceptual_illustration"
        />

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {FUTURE_DIRECTIONS.map((dir) => (
            <div
              key={dir.category}
              className="rounded-xl border border-slate-800 bg-[#111827]/90 p-5 text-xs"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                  {dir.category === 'Profiling (Nsight)' ? (
                    <FlaskConical className="h-4 w-4 text-cyan-400" />
                  ) : (
                    <Compass className="h-4 w-4 text-cyan-400" />
                  )}
                  <span>{dir.category}</span>
                </div>
                <span className="rounded-full border border-slate-700 bg-slate-800 px-2.5 py-0.5 text-[10px] font-medium text-slate-300">
                  Proposed Future Work
                </span>
              </div>
              <ul className="mt-3 space-y-2 text-slate-300">
                {dir.items.map((item) => (
                  <li key={item} className="flex items-start gap-2 leading-relaxed">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>
    </motion.div>
  );
}
