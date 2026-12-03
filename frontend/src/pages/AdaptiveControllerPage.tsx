import { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  ArrowRight,
  GitCompare,
  Layers,
  RefreshCw,
  Sliders,
} from 'lucide-react';
import { useJsonBundle } from '../hooks/useJsonBundle';
import { ProvenanceBadge } from '../components/ProvenanceBadge';
import { SectionHeader } from '../components/SectionHeader';
import { FilterBar } from '../components/FilterBar';
import { MetricCard } from '../components/MetricCard';
import { CaveatBanner } from '../components/CaveatBanner';
import { EmptyState } from '../components/EmptyState';
import {
  ArmTimelineChart,
  type ReconstructedChunkPoint,
} from '../charts/ArmTimelineChart';
import {
  ControllerComparisonChart,
  type ControllerChartMetric,
  type ControllerComparisonItem,
} from '../charts/ControllerComparisonChart';
import type { F3AblationsBundle, ReplayResultsBundle } from '../types/research';
import { formatConfidenceInterval, formatMs, formatPct } from '../utils/formatters';

interface ReconstructedTimelinesBundle {
  schema_version: string;
  provenance: string;
  provenance_banner: string;
  configuration: {
    workload: string;
    num_bins: number;
    n_elements: number;
    seed: number;
    timing_mode: string;
    controller_state: string;
    tie_break_order: number[];
    tuned_params_setting: string;
    tuned_on_seed: number;
    phase_boundaries: number[];
  };
  source_files: string[];
  summary: {
    total_chunks: number;
    drift_events: number;
    driftaware_accuracy_pct: number;
    driftaware_switches: number;
    rule_based_accuracy_pct: number;
    rule_based_switches: number;
    oracle_switches: number;
  };
  chunks: ReconstructedChunkPoint[];
}

interface ReplayMainRow {
  setting: string;
  eval_scope: string;
  timing_mode: string;
  controller: string;
  cum_time_ms_mean: number;
  cum_time_ms_ci95_low: number;
  cum_time_ms_ci95_high: number;
  regret_vs_best_fixed_ms_mean: number;
  regret_vs_best_fixed_ci95_low: number;
  regret_vs_best_fixed_ci95_high: number;
  regret_vs_oracle_ms_mean: number;
  regret_vs_oracle_ci95_low: number;
  regret_vs_oracle_ci95_high: number;
  accuracy_pct_mean: number;
  accuracy_pct_ci95_low: number;
  accuracy_pct_ci95_high: number;
  beats_best_fixed: boolean;
  best_fixed_arm: number;
  best_fixed_total_ms: number;
  oracle_total_ms: number;
  n_runs: number;
}

interface F3SummaryRow {
  setting: string;
  eval_scope: string;
  variant: string;
  strategy_switches_mean: number;
  n_runs: number;
}

const SETTING_OPTIONS = [
  { value: 'bins_12288_at_2p20', label: '12,288 bins (2²⁰ elements)' },
  { value: 'bins_256_at_2p20', label: '256 bins (2²⁰ elements)' },
  { value: 'pooled_all_bins_at_2p20', label: 'Pooled all bins (2²⁰ elements)' },
];

const TIMING_MODE_OPTIONS = [
  { value: 'repeat_sampled', label: 'Repeat-sampled (primary)' },
  { value: 'median_only', label: 'Median-only' },
];

const SCOPE_OPTIONS = [
  { value: 'kernel_only', label: 'kernel_only (GPU kernel only)' },
  { value: 'e2e_with_colab_cpu', label: 'e2e_with_colab_cpu (with Xeon CPU)' },
];

const METRIC_OPTIONS: Array<{ value: string; label: string }> = [
  { value: 'cum_time_ms_mean', label: 'Cumulative Time (ms)' },
  { value: 'regret_vs_best_fixed_ms_mean', label: 'Regret vs Best Fixed (ms)' },
  { value: 'accuracy_pct_mean', label: 'Selection Accuracy (%)' },
];

const CONTROLLER_DISPLAY_LABELS: Record<string, string> = {
  oracle_hindsight: 'Oracle',
  rule_based: 'Rule-Based',
  sample_once: 'Sample Once',
  driftaware_full_curr: 'DriftAware Full',
  driftaware_full_lagged: 'DriftAware Lagged',
  driftaware_no_hook_curr: 'DriftAware No-Hook',
  driftaware_amort_N5: 'Amort N=5',
  driftaware_amort_N10: 'Amort N=10',
  static_0: 'Static 0',
  static_1: 'Static 1',
  static_2: 'Static 2',
};

const CONTROLLER_ORDER = [
  'oracle_hindsight',
  'rule_based',
  'sample_once',
  'driftaware_full_curr',
  'driftaware_full_lagged',
  'driftaware_no_hook_curr',
  'driftaware_amort_N5',
  'driftaware_amort_N10',
  'static_0',
  'static_1',
  'static_2',
];

const F3_VARIANT_MAP: Record<string, string> = {
  driftaware_full_curr: 'full_driftaware',
  driftaware_no_hook_curr: 'no_jsd',
  rule_based: 'no_linucb',
};

const STRATEGY_CARDS = [
  {
    arm: 'Arm 0',
    name: 'Global Atomic',
    kernel: 'global_atomic_kernel (src/cuda/global_atomic.cu)',
    accent: 'border-amber-500/30 bg-amber-500/5',
    badgeColor: 'text-amber-300 border-amber-500/30 bg-amber-500/10',
    mechanics:
      'Each thread traverses d_input via a 64-bit grid-stride loop and issues atomicAdd(&d_hist[val], 1u) directly into global device memory.',
    tradeoff:
      'Minimal setup and zero shared-memory constraints. Low contention on uniform 12,288-bin chunks (fastest on 12,288-bin uniform at 0.1197 ms mean), but suffers severe serialization on hot bins under skewed distributions.',
  },
  {
    arm: 'Arm 1',
    name: 'Shared Histogram',
    kernel: 'shared_histogram_kernel (src/cuda/shared_histogram.cu)',
    accent: 'border-emerald-500/30 bg-emerald-500/5',
    badgeColor: 'text-emerald-300 border-emerald-500/30 bg-emerald-500/10',
    mechanics:
      'Allocates per-block dynamic shared memory (__shared__ uint32_t s_hist[], num_bins × 4 B, guarded by cudaDevAttrMaxSharedMemoryPerBlock), accumulates locally via shared atomicAdd, and merges non-zero bins into d_hist (<= 1 global atomic per bin per block).',
    tradeoff:
      'Fastest measured strategy across 256, 4,096, and 8,192 bins on all workloads, and wins skewed 12,288-bin chunks. Overhead of zeroing/merging 12,288 shared bins loses to Arm 0 on uniform low-collision chunks.',
  },
  {
    arm: 'Arm 2',
    name: 'Privatized Histogram',
    kernel: 'privatized_partial_kernel + reduce_partials_kernel (src/cuda/privatized_histogram.cu)',
    accent: 'border-cyan-500/30 bg-cyan-500/5',
    badgeColor: 'text-cyan-300 border-cyan-500/30 bg-cyan-500/10',
    mechanics:
      'Two-kernel design: accumulates per-block shared histograms and writes each block’s full slice to d_partials (grid_size × num_bins × 4 B) with zero cross-block global atomics, then runs reduce_partials_kernel across blocks.',
    tradeoff:
      'Completely eliminates global atomic contention during merge, at the cost of extra d_partials global memory writes, storage footprint, and a second reduction kernel launch.',
  },
];

const PIPELINE_STEPS = [
  {
    step: '1. Input Chunk',
    detail: 'int32 bin indices (chunk t)',
    sub: '2²⁰ elements @ N_bins',
  },
  {
    step: '2. Feature Extraction',
    detail: 'collision_prob, norm_entropy, max_bin_share',
    sub: '2¹⁴ CPU subsample (~0.514 ms)',
  },
  {
    step: '3. Drift Detection',
    detail: 'jsd_prev vs. seed-1 JSD threshold',
    sub: 'Signals abrupt skew/regime shift',
  },
  {
    step: '4. LinUCB / Strategy Select',
    detail: '6D DisjointLinUCB or 2D rule_based',
    sub: 'α boost + posterior decay γ hooks',
  },
  {
    step: '5. CUDA Strategy',
    detail: 'Arm 0 / Arm 1 / Arm 2',
    sub: 'Selected kernel executes on GPU',
  },
  {
    step: '6. Reward Feedback',
    detail: 'r_t = norm(-ln(total_ms))',
    sub: 'Strictly chosen-arm bandit feedback',
  },
  {
    step: '7. Controller Update',
    detail: 'A_a += x xᵀ, b_a += r x',
    sub: 'Online Welford + ridge update',
  },
];

export function AdaptiveControllerPage() {
  const [showOracle, setShowOracle] = useState(true);
  const [showRuleBased, setShowRuleBased] = useState(true);
  const [showDriftAware, setShowDriftAware] = useState(true);

  const [setting, setSetting] = useState('bins_12288_at_2p20');
  const [timingMode, setTimingMode] = useState('repeat_sampled');
  const [evalScope, setEvalScope] = useState('kernel_only');
  const [chartMetric, setChartMetric] = useState<ControllerChartMetric>('cum_time_ms_mean');

  const timelineState = useJsonBundle<ReconstructedTimelinesBundle>('reconstructed_timelines.json');
  const replayState = useJsonBundle<ReplayResultsBundle>('replay_results.json');
  const f3State = useJsonBundle<F3AblationsBundle>('f3_ablations.json');

  const comparisonData = useMemo(() => {
    if (replayState.status !== 'ready' || !replayState.data) {
      return { items: [] as ControllerComparisonItem[], bestFixedMs: 0, bestFixedArm: 1 };
    }
    const rows = (replayState.data.main_results as unknown as ReplayMainRow[]).filter(
      (r) =>
        r.setting === setting &&
        r.timing_mode === timingMode &&
        r.eval_scope === evalScope,
    );
    const f3Summary =
      f3State.status === 'ready' && f3State.data
        ? (f3State.data.summary as unknown as F3SummaryRow[])
        : [];

    const items: ControllerComparisonItem[] = [];
    for (const ctrlId of CONTROLLER_ORDER) {
      const r = rows.find((row) => row.controller === ctrlId);
      if (!r) continue;

      let switchesMean: number | null = null;
      let switchesNote = 'Not logged in F2 CSV';

      if (ctrlId.startsWith('static_')) {
        switchesMean = 0;
        switchesNote = 'Fixed policy (0 switches)';
      } else if (timingMode === 'repeat_sampled' && ctrlId in F3_VARIANT_MAP) {
        const f3Variant = F3_VARIANT_MAP[ctrlId];
        const f3Match = f3Summary.find(
          (s) =>
            s.setting === setting &&
            s.eval_scope === evalScope &&
            s.variant === f3Variant,
        );
        if (f3Match) {
          switchesMean = f3Match.strategy_switches_mean;
          switchesNote = `F3 mean (${f3Match.n_runs} runs)`;
        }
      }

      items.push({
        controller: ctrlId,
        label: CONTROLLER_DISPLAY_LABELS[ctrlId] ?? ctrlId,
        cum_time_ms_mean: r.cum_time_ms_mean,
        cum_time_ms_ci95_low: r.cum_time_ms_ci95_low,
        cum_time_ms_ci95_high: r.cum_time_ms_ci95_high,
        regret_vs_best_fixed_ms_mean: r.regret_vs_best_fixed_ms_mean,
        regret_vs_best_fixed_ci95_low: r.regret_vs_best_fixed_ci95_low,
        regret_vs_best_fixed_ci95_high: r.regret_vs_best_fixed_ci95_high,
        regret_vs_oracle_ms_mean: r.regret_vs_oracle_ms_mean,
        regret_vs_oracle_ci95_low: r.regret_vs_oracle_ci95_low,
        regret_vs_oracle_ci95_high: r.regret_vs_oracle_ci95_high,
        accuracy_pct_mean: r.accuracy_pct_mean,
        accuracy_pct_ci95_low: r.accuracy_pct_ci95_low,
        accuracy_pct_ci95_high: r.accuracy_pct_ci95_high,
        beats_best_fixed: r.beats_best_fixed,
        strategy_switches_mean: switchesMean,
        strategy_switches_note: switchesNote,
        n_runs: r.n_runs,
      });
    }

    const ref = rows[0];
    return {
      items,
      bestFixedMs: ref?.best_fixed_total_ms ?? 0,
      bestFixedArm: ref?.best_fixed_arm ?? 1,
    };
  }, [replayState, f3State, setting, timingMode, evalScope]);

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-8"
    >
      {/* A. Strategy Explanation */}
      <section>
        <SectionHeader
          title="CUDA Histogram Aggregation Strategies (Arms 0, 1, 2)"
          description="Verified mechanics and skew/bin trade-offs from src/cuda/ kernels benchmarked on Tesla T4."
          provenance="derived_metric"
          methodologyNote="Strategy descriptions verified directly against src/cuda/global_atomic.cu, shared_histogram.cu, and privatized_histogram.cu."
        />

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-3">
          {STRATEGY_CARDS.map((card) => (
            <div
              key={card.arm}
              className={`rounded-xl border p-4 ${card.accent}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className={`rounded-full border px-2.5 py-0.5 font-mono-metric text-[11px] font-semibold ${card.badgeColor}`}>
                  {card.arm}
                </span>
                <span className="text-[11px] text-slate-400">CUDA Kernel</span>
              </div>
              <h3 className="mt-2.5 text-sm font-semibold text-slate-100">
                {card.name}
              </h3>
              <div className="mt-0.5 font-mono-metric text-[10px] text-slate-400">
                {card.kernel}
              </div>
              <p className="mt-3 text-xs leading-relaxed text-slate-300">
                <span className="font-semibold text-slate-200">Mechanics: </span>
                {card.mechanics}
              </p>
              <p className="mt-2 text-xs leading-relaxed text-slate-400">
                <span className="font-semibold text-slate-300">Trade-off: </span>
                {card.tradeoff}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* B. Conceptual Controller Architecture */}
      <section>
        <SectionHeader
          title="Conceptual Controller Architecture"
          description="Closed-loop control flow connecting statistical skew/drift signals, 6D DisjointLinUCB selection, and chosen-arm reward updates."
          provenance="conceptual_illustration"
          methodologyNote="Explanatory architecture diagram matching src/adaptive_controller.py and src/linucb.py — not a measured GPU execution trace."
        />

        <div className="mt-4 rounded-xl border border-rose-500/25 bg-[#111827] p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <span className="rounded-md border border-rose-500/35 bg-rose-500/10 px-2.5 py-1 text-[11px] font-semibold tracking-wide text-rose-200">
              CONCEPTUAL CONTROLLER ARCHITECTURE — EXPLANATORY DIAGRAM (NOT A LIVE EXECUTION TRACE)
            </span>
            <ProvenanceBadge kind="conceptual_illustration" />
          </div>

          <div className="flex flex-col gap-2 lg:flex-row lg:items-stretch lg:justify-between">
            {PIPELINE_STEPS.map((node, idx) => (
              <div key={node.step} className="flex flex-1 items-center gap-1.5">
                <div className="flex h-full w-full flex-col justify-between rounded-lg border border-slate-700/80 bg-slate-900/70 p-3">
                  <div className="font-mono-metric text-[11px] font-semibold text-cyan-300">
                    {node.step}
                  </div>
                  <div className="mt-1.5 text-xs font-medium text-slate-200">
                    {node.detail}
                  </div>
                  <div className="mt-1.5 text-[10px] leading-snug text-slate-400">
                    {node.sub}
                  </div>
                </div>
                {idx < PIPELINE_STEPS.length - 1 && (
                  <ArrowRight className="hidden h-4 w-4 shrink-0 text-cyan-500/70 lg:block" />
                )}
              </div>
            ))}
          </div>

          <div className="mt-4 grid grid-cols-1 gap-3 border-t border-slate-800 pt-4 text-xs text-slate-300 md:grid-cols-3">
            <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3">
              <div className="flex items-center gap-1.5 font-semibold text-cyan-300">
                <Layers className="h-3.5 w-3.5" />
                6D Context Vector
              </div>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                <span className="font-mono-metric text-slate-300">[1, collision_prob, norm_entropy, max_bin_share, jsd_prev, log₂(num_bins)]</span>, online Welford-standardized using past-only statistics (<span className="font-mono-metric">RunningStandardizer</span>).
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3">
              <div className="flex items-center gap-1.5 font-semibold text-amber-300">
                <RefreshCw className="h-3.5 w-3.5" />
                JSD Drift Hooks
              </div>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                When <span className="font-mono-metric">jsd_prev &gt; threshold</span>, Mechanism A boosts exploration (<span className="font-mono-metric">α × 1.5</span> for 5 chunks) and Mechanism B shrinks ridge posteriors (<span className="font-mono-metric">γ = 0.5</span> or <span className="font-mono-metric">0.7</span>, 15-chunk cooldown).
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3">
              <div className="flex items-center gap-1.5 font-semibold text-emerald-300">
                <Sliders className="h-3.5 w-3.5" />
                Bandit Feedback Reward
              </div>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                Observes only the selected arm’s latency (<span className="font-mono-metric">total_ms = kernel_ms + cpu_overhead_ms</span>), mapping <span className="font-mono-metric">-ln(total_ms)</span> via running min/max bounds into <span className="font-mono-metric">[0, 1]</span>.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* C. Reconstructed Strategy-Selection Timeline */}
      <section>
        <SectionHeader
          title="Per-Chunk Strategy Selection Timeline"
          description="Deterministic controller replay on scheduled_dynamic (12,288 bins, 2²⁰ elements, seed 2, median_only, fresh 40-chunk slice, tie-break (0,1,2))."
          provenance="reconstructed_replay"
          methodologyNote="Reconstructed deterministically via DisjointLinUCB and RewardNormalizer in scripts/export_frontend_data.py using frozen seed-1 parameters."
        />

        <div className="mt-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-bold tracking-wide text-amber-200">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
              RECONSTRUCTED DETERMINISTIC REPLAY — NOT A RECORDED LIVE EXECUTION TRACE
            </div>
            <ProvenanceBadge kind="reconstructed_replay" />
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-amber-100/85">
            F2 and F3 saved aggregate metrics rather than per-chunk controller decision logs. This timeline deterministically replays the exact Python controller on measured <span className="font-mono-metric">seed=2</span> <span className="font-mono-metric">scheduled_dynamic</span> kernel medians (<span className="font-mono-metric">median_only</span>) in a fresh 40-chunk slice (not carried-over state from chunks 120–159 of the 200-chunk stream).
          </p>
        </div>

        {timelineState.status === 'ready' && timelineState.data && (
          <>
            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <MetricCard
                label="Rule-Based Accuracy"
                value={formatPct(timelineState.data.summary.rule_based_accuracy_pct, 1)}
                sublabel={`${timelineState.data.summary.rule_based_switches} strategy switch`}
                provenance="reconstructed_replay"
                accent="emerald"
              />
              <MetricCard
                label="DriftAware Full Accuracy"
                value={formatPct(timelineState.data.summary.driftaware_accuracy_pct, 1)}
                sublabel={`${timelineState.data.summary.driftaware_switches} strategy switches`}
                provenance="reconstructed_replay"
                accent="amber"
              />
              <MetricCard
                label="Drift Events Triggered"
                value={`${timelineState.data.summary.drift_events} / ${timelineState.data.summary.total_chunks}`}
                sublabel="Exact boundaries [10, 20, 30]"
                provenance="reconstructed_replay"
                accent="cyan"
              />
              <MetricCard
                label="Replay Scope"
                value="median_only"
                sublabel={`Fresh 40-chunk · Order (${timelineState.data.configuration.tie_break_order.join(',')})`}
                provenance="reconstructed_replay"
                accent="blue"
              />
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-4 rounded-xl border border-slate-800 bg-[#111827]/80 px-4 py-2.5 text-xs">
              <span className="font-medium text-slate-400">Visible Policies:</span>
              <label className="flex cursor-pointer items-center gap-2 text-cyan-300">
                <input
                  type="checkbox"
                  checked={showOracle}
                  onChange={(e) => setShowOracle(e.target.checked)}
                  className="accent-cyan-400"
                />
                Oracle (hindsight)
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-emerald-300">
                <input
                  type="checkbox"
                  checked={showRuleBased}
                  onChange={(e) => setShowRuleBased(e.target.checked)}
                  className="accent-emerald-400"
                />
                Rule-Based
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-amber-300">
                <input
                  type="checkbox"
                  checked={showDriftAware}
                  onChange={(e) => setShowDriftAware(e.target.checked)}
                  className="accent-amber-400"
                />
                DriftAware Full
              </label>
              <span className="ml-auto text-[11px] text-slate-400">
                Red markers = JSD drift trigger &amp; α boost/decay
              </span>
            </div>

            <div className="mt-4 rounded-xl border border-slate-800 bg-[#111827] p-4">
              <ArmTimelineChart
                data={timelineState.data.chunks}
                phaseBoundaries={timelineState.data.configuration.phase_boundaries}
                showOracle={showOracle}
                showRuleBased={showRuleBased}
                showDriftAware={showDriftAware}
              />
            </div>
          </>
        )}

        {timelineState.status === 'loading' && (
          <div className="mt-4">
            <EmptyState
              title="Loading reconstructed timeline"
              description="Reading deterministic scheduled_dynamic trace…"
              badgeText="Loading…"
            />
          </div>
        )}
        {timelineState.status === 'error' && (
          <div className="mt-4">
            <EmptyState
              title="Failed to load reconstructed timeline"
              description={timelineState.error ?? 'Unknown error.'}
              badgeText="Error"
            />
          </div>
        )}
      </section>

      {/* D. Controller Comparison */}
      <section>
        <SectionHeader
          title="Controller Performance Comparison (Seed 2 Replay)"
          description="Cumulative time, regret vs. best-fixed and oracle, accuracy, and F3 strategy-switch counts. kernel_only and e2e_with_colab_cpu are never mixed."
          provenance="replay_derived"
          methodologyNote="Primary metrics from replay_main_results.csv; strategy_switches_mean joined from F3 ablation_summary.csv where recorded (repeat_sampled)."
        />

        {setting === 'pooled_all_bins_at_2p20' && (
          <div className="mt-3">
            <CaveatBanner
              severity="warning"
              title="Pooled sample_once Ordering Sensitivity Disclosure"
              message="In pooled_all_bins_at_2p20, sample_once freezes after the first 3 chunks (256-bin uniform). Under default ordering it gets +0.596 ms regret, but under reversed or shuffled block ordering it freezes on Arm 0 and degrades up to +364.48 ms regret (see F2 replay_sensitivity.csv)."
            />
          </div>
        )}

        <div className="mt-4">
          <FilterBar
            controls={[
              {
                id: 'ctrl-setting',
                label: 'Setting',
                value: setting,
                options: SETTING_OPTIONS,
                onChange: setSetting,
              },
              {
                id: 'ctrl-timing-mode',
                label: 'Timing Mode',
                value: timingMode,
                options: TIMING_MODE_OPTIONS,
                onChange: setTimingMode,
              },
              {
                id: 'ctrl-scope',
                label: 'Eval Scope',
                value: evalScope,
                options: SCOPE_OPTIONS,
                onChange: setEvalScope,
              },
              {
                id: 'ctrl-metric',
                label: 'Chart Metric',
                value: chartMetric,
                options: METRIC_OPTIONS,
                onChange: (v) => setChartMetric(v as ControllerChartMetric),
              },
            ]}
          />
        </div>

        <div className="mt-4 rounded-xl border border-slate-800 bg-[#111827] p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
              <GitCompare className="h-4 w-4 text-cyan-400" />
              <span>
                {evalScope === 'kernel_only'
                  ? 'Scope: kernel_only (GPU kernel execution only)'
                  : 'Scope: e2e_with_colab_cpu (GPU E2E + Colab Xeon CPU overhead)'}
              </span>
            </div>
            <ProvenanceBadge kind="replay_derived" />
          </div>

          {replayState.status === 'loading' && (
            <EmptyState
              title="Loading replay comparison"
              description="Reading F2/F3 controller metrics…"
              badgeText="Loading…"
            />
          )}
          {replayState.status === 'ready' && comparisonData.items.length > 0 && (
            <ControllerComparisonChart
              data={comparisonData.items}
              metric={chartMetric}
              bestFixedMs={comparisonData.bestFixedMs}
              bestFixedArm={comparisonData.bestFixedArm}
            />
          )}
        </div>

        {comparisonData.items.length > 0 && (
          <div className="mt-4 overflow-x-auto rounded-xl border border-slate-800 bg-[#111827]">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="px-4 py-2.5 font-medium">Controller</th>
                  <th className="px-4 py-2.5 font-medium">Cum. Time (95% CI)</th>
                  <th className="px-4 py-2.5 font-medium">Regret vs Best Fixed</th>
                  <th className="px-4 py-2.5 font-medium">Regret vs Oracle</th>
                  <th className="px-4 py-2.5 font-medium">Accuracy</th>
                  <th className="px-4 py-2.5 font-medium">Strategy Switches</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {comparisonData.items.map((item) => {
                  const isBestFixed = item.controller === `static_${comparisonData.bestFixedArm}`;
                  return (
                    <tr key={item.controller} className="hover:bg-slate-800/30">
                      <td className="px-4 py-2.5 font-mono-metric text-slate-100">
                        <span className="font-semibold">{item.controller}</span>
                        {isBestFixed && (
                          <span className="ml-2 rounded border border-blue-500/40 bg-blue-500/10 px-1.5 py-0.5 text-[10px] text-blue-300">
                            best_fixed
                          </span>
                        )}
                        {item.beats_best_fixed && (
                          <span className="ml-2 rounded border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] text-emerald-300">
                            beats best_fixed
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-2.5 font-mono-metric text-slate-200">
                        <div>{formatMs(item.cum_time_ms_mean)}</div>
                        <div className="text-[10px] text-slate-500">
                          {formatConfidenceInterval(
                            item.cum_time_ms_ci95_low,
                            item.cum_time_ms_ci95_high,
                            'ms',
                            2,
                          )}
                        </div>
                      </td>
                      <td
                        className={`px-4 py-2.5 font-mono-metric ${
                          item.regret_vs_best_fixed_ms_mean < -0.001
                            ? 'font-semibold text-emerald-300'
                            : item.regret_vs_best_fixed_ms_mean > 0.001
                              ? 'text-amber-300'
                              : 'text-slate-300'
                        }`}
                      >
                        {item.regret_vs_best_fixed_ms_mean > 0 ? '+' : ''}
                        {formatMs(item.regret_vs_best_fixed_ms_mean)}
                      </td>
                      <td className="px-4 py-2.5 font-mono-metric text-slate-300">
                        +{formatMs(item.regret_vs_oracle_ms_mean)}
                      </td>
                      <td className="px-4 py-2.5 font-mono-metric text-slate-200">
                        {formatPct(item.accuracy_pct_mean, 1)}
                      </td>
                      <td className="px-4 py-2.5 font-mono-metric text-slate-300">
                        {item.strategy_switches_mean !== null
                          ? `${item.strategy_switches_mean.toFixed(1)} (${item.strategy_switches_note})`
                          : `— (${item.strategy_switches_note})`}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* E. Limitations */}
      <section>
        <CaveatBanner
          severity="limitation"
          title="Controller & Replay Methodological Limitations"
          message="1) The per-chunk timeline above is reconstructed deterministically rather than loaded from original benchmark logs (F2/F3 saved aggregate CSVs, not per-chunk arm traces). 2) Replay evaluates measured per-chunk timings but excludes real CUDA strategy-switching costs (e.g., workspace/buffer allocation or instruction-cache coldness). 3) All seed-2 evaluations rely on frozen hyperparameters tuned strictly on seed 1, and in e2e_with_colab_cpu no adaptive controller overcomes the 0.749 ms/chunk Xeon host overhead."
        />
      </section>
    </motion.div>
  );
}
