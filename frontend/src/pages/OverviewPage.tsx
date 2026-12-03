import { useMemo, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  FileCheck2,
  Gauge,
  HardDrive,
} from 'lucide-react';
import { CaveatBanner } from '../components/CaveatBanner';
import { EmptyState } from '../components/EmptyState';
import { FilterBar } from '../components/FilterBar';
import { MetricCard } from '../components/MetricCard';
import { ProvenanceBadge } from '../components/ProvenanceBadge';
import { SectionHeader } from '../components/SectionHeader';
import {
  ScopeComparisonChart,
  type ScopeComparisonRow,
} from '../charts/ScopeComparisonChart';
import { useJsonBundle } from '../hooks/useJsonBundle';
import type {
  DataManifest,
  HostOverheadBundle,
  ProvenanceKind,
  ReplayResultsBundle,
} from '../types/research';
import { formatCount, formatMs, formatPct, formatUtcTimestamp } from '../utils/formatters';

interface OverviewPageProps {
  manifest: DataManifest;
}

interface ConditionSummaryRecord {
  workload: string;
  seed: number;
  n_elements: number;
  num_bins: number;
  arm: number;
  chunk_count: number;
  all_correct: boolean;
  kernel_ms_mean_of_medians: number;
  kernel_ms_std_of_medians: number;
  e2e_ms_mean_of_medians: number;
}

interface RawTimingsSummaryBundle {
  schema_version: string;
  provenance: ProvenanceKind;
  summary_by_condition: {
    provenance: ProvenanceKind;
    records: ConditionSummaryRecord[];
  };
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
  accuracy_pct_mean: number;
  beats_best_fixed: boolean;
  best_fixed_arm: number;
  best_fixed_total_ms: number;
  oracle_total_ms: number;
}

const PROVENANCE_LEGEND: Array<{ kind: ProvenanceKind; note: string }> = [
  { kind: 'measured_gpu', note: 'Direct CUDA kernel & E2E timings on Tesla T4' },
  { kind: 'measured_cpu', note: 'Direct Colab Intel Xeon decision overhead timings' },
  { kind: 'replay_derived', note: 'Trace-driven F2/F3 controller & ablation outputs' },
  { kind: 'derived_metric', note: 'Aggregations/histograms computed strictly from source CSVs' },
  { kind: 'reconstructed_replay', note: 'Deterministic per-chunk replay (not saved raw logs)' },
  { kind: 'conceptual_illustration', note: 'Architecture diagrams without profiler traces' },
];

const SETTING_OPTIONS = [
  { value: 'bins_12288_at_2p20', label: '12,288 bins (2²⁰ elements)' },
  { value: 'bins_256_at_2p20', label: '256 bins (2²⁰ elements)' },
  { value: 'pooled_all_bins_at_2p20', label: 'Pooled all bins (2²⁰ elements)' },
];

const TIMING_MODE_OPTIONS = [
  { value: 'repeat_sampled', label: 'Repeat-sampled (primary)' },
  { value: 'median_only', label: 'Median-only' },
];

const KEY_CONTROLLERS: Array<{ id: string; label: string }> = [
  { id: 'oracle_hindsight', label: 'Oracle' },
  { id: 'rule_based', label: 'Rule-Based' },
  { id: 'driftaware_full_curr', label: 'DriftAware' },
  { id: 'static_0', label: 'Static 0' },
  { id: 'static_1', label: 'Static 1' },
  { id: 'static_2', label: 'Static 2' },
];

const BIN_COUNTS_PRIMARY = [256, 4096, 8192, 12288];

function buildScopeRows(
  rows: ReplayMainRow[],
  setting: string,
  timingMode: string,
  evalScope: string,
): { items: ScopeComparisonRow[]; bestFixedMs: number; bestFixedArm: number | null } {
  const filtered = rows.filter(
    (r) =>
      r.setting === setting &&
      r.timing_mode === timingMode &&
      r.eval_scope === evalScope,
  );
  const items: ScopeComparisonRow[] = [];
  for (const ctrl of KEY_CONTROLLERS) {
    const match = filtered.find((r) => r.controller === ctrl.id);
    if (match) {
      items.push({
        controller: ctrl.id,
        label: ctrl.label,
        cum_time_ms_mean: match.cum_time_ms_mean,
        cum_time_ms_ci95_low: match.cum_time_ms_ci95_low,
        cum_time_ms_ci95_high: match.cum_time_ms_ci95_high,
        regret_vs_best_fixed_ms_mean: match.regret_vs_best_fixed_ms_mean,
        accuracy_pct_mean: match.accuracy_pct_mean,
        beats_best_fixed: match.beats_best_fixed,
      });
    }
  }
  const ref = filtered[0];
  return {
    items,
    bestFixedMs: ref?.best_fixed_total_ms ?? 0,
    bestFixedArm: ref ? ref.best_fixed_arm : null,
  };
}

export function OverviewPage({ manifest }: OverviewPageProps) {
  const { validated_counts: vc, hardware_metadata: hw, experiments_metadata: exp } = manifest;

  const [setting, setSetting] = useState('bins_12288_at_2p20');
  const [timingMode, setTimingMode] = useState('repeat_sampled');
  const [baselineWorkload, setBaselineWorkload] = useState('scheduled_dynamic');

  const replayState = useJsonBundle<ReplayResultsBundle>('replay_results.json');
  const hostState = useJsonBundle<HostOverheadBundle>('host_overhead.json');
  const rawState = useJsonBundle<RawTimingsSummaryBundle>('raw_timings_summary.json');

  const mainRows = useMemo(
    () =>
      replayState.status === 'ready' && replayState.data
        ? (replayState.data.main_results as unknown as ReplayMainRow[])
        : [],
    [replayState],
  );

  const kernelScope = useMemo(
    () => buildScopeRows(mainRows, setting, timingMode, 'kernel_only'),
    [mainRows, setting, timingMode],
  );

  const e2eScope = useMemo(
    () => buildScopeRows(mainRows, setting, timingMode, 'e2e_with_colab_cpu'),
    [mainRows, setting, timingMode],
  );

  const headlineCards = useMemo(() => {
    const rbKernel = kernelScope.items.find((r) => r.controller === 'rule_based');
    const daKernel = kernelScope.items.find((r) => r.controller === 'driftaware_full_curr');
    const daE2e = e2eScope.items.find((r) => r.controller === 'driftaware_full_curr');
    const hostMed =
      hostState.status === 'ready' && hostState.data
        ? hostState.data.steady_state_medians_excl_chunk0_ms
        : null;
    return { rbKernel, daKernel, daE2e, hostMed };
  }, [kernelScope, e2eScope, hostState]);

  const gpuBaselineMatrix = useMemo(() => {
    if (rawState.status !== 'ready' || !rawState.data) return [];
    const conds = rawState.data.summary_by_condition.records.filter(
      (c) =>
        c.workload === baselineWorkload &&
        c.seed === 2 &&
        c.n_elements === 1048576,
    );
    return BIN_COUNTS_PRIMARY.map((bins) => {
      const arm0 = conds.find((c) => c.num_bins === bins && c.arm === 0);
      const arm1 = conds.find((c) => c.num_bins === bins && c.arm === 1);
      const arm2 = conds.find((c) => c.num_bins === bins && c.arm === 2);
      const bestArm =
        arm0 && arm1 && arm2
          ? [arm0, arm1, arm2].reduce((best, cur) =>
            cur.kernel_ms_mean_of_medians < best.kernel_ms_mean_of_medians ? cur : best,
          ).arm
          : null;
      return {
        num_bins: bins,
        arm0_ms: arm0?.kernel_ms_mean_of_medians ?? null,
        arm1_ms: arm1?.kernel_ms_mean_of_medians ?? null,
        arm2_ms: arm2?.kernel_ms_mean_of_medians ?? null,
        bestArm,
      };
    });
  }, [rawState, baselineWorkload]);

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Research Overview & Headline Findings"
        description="Executive summary of DriftAware GPU on Tesla T4, verified data manifest, and kernel-only vs. end-to-end scope separation."
        provenance="derived_metric"
        methodologyNote={`Schema v${manifest.schema_version} exported at ${formatUtcTimestamp(manifest.exported_at_utc)}`}
      />

      <CaveatBanner
        severity="warning"
        title="Key Scientific Finding: Kernel-Only Gains vs. End-to-End Host CPU Bottleneck"
        message="In kernel_only evaluation at 12,288 bins, rule_based outperforms best-fixed static_1 (-3.734 ms regret, 97.9% accuracy) and outperforms DriftAware Full (+3.190 ms regret, 62.1% accuracy). In e2e_with_colab_cpu, neither adaptive controller beats best-fixed because Colab Xeon host decision overhead (0.749 ms/chunk steady-state median) exceeds per-chunk kernel savings (~0.019 ms/chunk)."
      />

      {/* Row 1: Verified Manifest & Hardware Baseline KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="GPU Hardware"
          value={hw.gpu_name}
          sublabel={`CUDA ${hw.cuda_version.toFixed(1)} · Driver ${hw.driver}`}
          provenance="measured_gpu"
          accent="emerald"
          icon={<Cpu className="h-4 w-4" />}
        />
        <MetricCard
          label="Raw GPU Timing Rows"
          value={formatCount(vc.raw_timing_rows)}
          sublabel={`${formatCount(vc.raw_timing_files)} CSVs · ${formatCount(vc.raw_repeat_rows)} repeats`}
          provenance="measured_gpu"
          accent="cyan"
          icon={<Database className="h-4 w-4" />}
        />
        <MetricCard
          label="Replay & F3 Runs"
          value={formatCount(vc.replay_main_results_rows + vc.f3_ablation_seed2_rows)}
          sublabel={`${formatCount(vc.replay_main_results_rows)} F2 rows · ${formatCount(vc.f3_ablation_seed2_rows)} F3 runs`}
          provenance="replay_derived"
          accent="blue"
          icon={<FileCheck2 className="h-4 w-4" />}
        />
        <MetricCard
          label="Raw Histogram Correctness"
          value={exp.all_raw_histograms_correct ? '100% Verified' : 'Check Needed'}
          sublabel={`${formatCount(manifest.total_source_files)} SHA-256 verified files`}
          provenance="measured_gpu"
          accent="emerald"
          icon={<CheckCircle2 className="h-4 w-4" />}
        />
      </div>

      {/* Row 2: Interactive Replay Headline Comparison (Separated Scopes) */}
      <section className="space-y-4">
        <SectionHeader
          title="Headline Controller Performance by Evaluation Scope"
          description="kernel_only and e2e_with_colab_cpu are rendered on separate axes so CPU host overhead never distorts kernel comparisons."
          provenance="replay_derived"
          methodologyNote="F2 replay on held-out seed=2 timings with frozen seed=1 thresholds and hyperparameters."
        />

        <FilterBar
          controls={[
            {
              id: 'overview-setting',
              label: 'Setting',
              value: setting,
              options: SETTING_OPTIONS,
              onChange: setSetting,
            },
            {
              id: 'overview-timing-mode',
              label: 'Timing Mode',
              value: timingMode,
              options: TIMING_MODE_OPTIONS,
              onChange: setTimingMode,
            },
          ]}
        />

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Rule-Based (Kernel Only)"
            value={
              headlineCards.rbKernel
                ? `${headlineCards.rbKernel.regret_vs_best_fixed_ms_mean > 0 ? '+' : ''}${formatMs(headlineCards.rbKernel.regret_vs_best_fixed_ms_mean)}`
                : '—'
            }
            sublabel={
              headlineCards.rbKernel
                ? `Δ best-fixed · ${formatPct(headlineCards.rbKernel.accuracy_pct_mean, 1)} acc.`
                : 'Loading…'
            }
            provenance="replay_derived"
            accent={
              headlineCards.rbKernel && headlineCards.rbKernel.regret_vs_best_fixed_ms_mean < 0
                ? 'emerald'
                : 'amber'
            }
            icon={<Gauge className="h-4 w-4" />}
          />
          <MetricCard
            label="DriftAware Full (Kernel)"
            value={
              headlineCards.daKernel
                ? `${headlineCards.daKernel.regret_vs_best_fixed_ms_mean > 0 ? '+' : ''}${formatMs(headlineCards.daKernel.regret_vs_best_fixed_ms_mean)}`
                : '—'
            }
            sublabel={
              headlineCards.daKernel
                ? `Δ best-fixed · ${formatPct(headlineCards.daKernel.accuracy_pct_mean, 1)} acc.`
                : 'Loading…'
            }
            provenance="replay_derived"
            accent="amber"
            icon={<Activity className="h-4 w-4" />}
          />
          <MetricCard
            label="DriftAware Full (E2E)"
            value={
              headlineCards.daE2e
                ? `${headlineCards.daE2e.regret_vs_best_fixed_ms_mean > 0 ? '+' : ''}${formatMs(headlineCards.daE2e.regret_vs_best_fixed_ms_mean)}`
                : '—'
            }
            sublabel={
              headlineCards.daE2e
                ? `Total ${formatMs(headlineCards.daE2e.cum_time_ms_mean, 1)} w/ host CPU`
                : 'Loading…'
            }
            provenance="replay_derived"
            accent="rose"
            icon={<Clock className="h-4 w-4" />}
          />
          <MetricCard
            label="Host CPU Decision Median"
            value={
              headlineCards.hostMed
                ? formatMs(headlineCards.hostMed.total_decision_ms_colab)
                : '—'
            }
            sublabel={
              headlineCards.hostMed
                ? `Feat ${headlineCards.hostMed.feat_extract_ms_colab.toFixed(3)} + Sel ${headlineCards.hostMed.select_ms_colab.toFixed(3)} + Upd ${headlineCards.hostMed.update_ms_colab.toFixed(3)} ms`
                : 'Loading…'
            }
            provenance="measured_cpu"
            accent="cyan"
            icon={<Cpu className="h-4 w-4" />}
          />
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Scope: kernel_only (GPU Kernel Time)
                </h3>
                <p className="text-[11px] text-slate-400">
                  Lower is better · Excludes PCIe transfer and host CPU decision time
                </p>
              </div>
              <ProvenanceBadge kind="replay_derived" />
            </div>
            {replayState.status === 'ready' && kernelScope.items.length > 0 ? (
              <ScopeComparisonChart
                data={kernelScope.items}
                bestFixedMs={kernelScope.bestFixedMs}
                bestFixedLabel={`static_${kernelScope.bestFixedArm ?? 1}`}
              />
            ) : (
              <EmptyState
                title="Loading kernel-only replay data"
                description="Reading F2 replay results…"
                badgeText="Loading…"
              />
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Scope: e2e_with_colab_cpu (End-to-End + Xeon Overhead)
                </h3>
                <p className="text-[11px] text-slate-400">
                  Separate axis · Includes measured Colab Xeon controller overhead
                </p>
              </div>
              <ProvenanceBadge kind="replay_derived" />
            </div>
            {replayState.status === 'ready' && e2eScope.items.length > 0 ? (
              <ScopeComparisonChart
                data={e2eScope.items}
                bestFixedMs={e2eScope.bestFixedMs}
                bestFixedLabel={`static_${e2eScope.bestFixedArm ?? 1}`}
              />
            ) : (
              <EmptyState
                title="Loading end-to-end replay data"
                description="Reading F2 replay results…"
                badgeText="Loading…"
              />
            )}
          </div>
        </div>
      </section>

      {/* Row 3: Measured Tesla T4 Kernel Baseline by Bin Count & Arm */}
      <section className="rounded-xl border border-slate-800 bg-[#111827]/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-sm font-semibold text-slate-100">
                Measured Tesla T4 Kernel Medians (Seed 2, 2²⁰ Elements)
              </h3>
              <ProvenanceBadge kind="measured_gpu" />
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Mean of per-chunk kernel medians across 40 chunks per arm. Notice Arm 1 wins at 256 bins while Arm 0 wins at 12,288 bins for low-collision chunks.
            </p>
          </div>
          <label className="flex items-center gap-2 text-xs text-slate-300">
            <span className="text-slate-400">Workload</span>
            <select
              value={baselineWorkload}
              onChange={(e) => setBaselineWorkload(e.target.value)}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
            >
              {exp.workloads.map((w) => (
                <option key={w} value={w}>
                  {w.replace(/_/g, ' ')}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4 font-medium">Num Bins</th>
                <th className="py-2 pr-4 font-medium">Arm 0: global_atomic</th>
                <th className="py-2 pr-4 font-medium">Arm 1: shared_histogram</th>
                <th className="py-2 pr-4 font-medium">Arm 2: privatized_histogram</th>
                <th className="py-2 font-medium">Fastest Mean Kernel</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {gpuBaselineMatrix.map((row) => (
                <tr key={row.num_bins} className="hover:bg-slate-800/30">
                  <td className="py-2.5 pr-4 font-mono-metric text-slate-200">
                    {formatCount(row.num_bins)}
                  </td>
                  <td
                    className={`py-2.5 pr-4 font-mono-metric ${row.bestArm === 0 ? 'font-semibold text-emerald-300' : 'text-slate-300'
                      }`}
                  >
                    {formatMs(row.arm0_ms, 4)}
                  </td>
                  <td
                    className={`py-2.5 pr-4 font-mono-metric ${row.bestArm === 1 ? 'font-semibold text-emerald-300' : 'text-slate-300'
                      }`}
                  >
                    {formatMs(row.arm1_ms, 4)}
                  </td>
                  <td
                    className={`py-2.5 pr-4 font-mono-metric ${row.bestArm === 2 ? 'font-semibold text-emerald-300' : 'text-slate-300'
                      }`}
                  >
                    {formatMs(row.arm2_ms, 4)}
                  </td>
                  <td className="py-2.5 font-mono-metric text-cyan-300">
                    {row.bestArm !== null ? `Arm ${row.bestArm} (${exp.arms[String(row.bestArm)]})` : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Row 4: Manifest Scope & Provenance Legend */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-800 bg-[#111827]/90 p-5">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <HardDrive className="h-4 w-4 text-cyan-400" />
            Verified Experiment Scope (from Manifest)
          </div>
          <dl className="mt-4 space-y-3 text-xs">
            <div className="flex justify-between gap-4 border-b border-slate-800/80 pb-2">
              <dt className="text-slate-400">Workloads</dt>
              <dd className="text-right font-mono-metric text-slate-200">
                {exp.workloads.join(', ')}
              </dd>
            </div>
            <div className="flex justify-between gap-4 border-b border-slate-800/80 pb-2">
              <dt className="text-slate-400">Seeds</dt>
              <dd className="text-right font-mono-metric text-slate-200">
                {exp.seeds.join(', ')} (1 = tuning, 2 = held-out eval)
              </dd>
            </div>
            <div className="flex justify-between gap-4 border-b border-slate-800/80 pb-2">
              <dt className="text-slate-400">Bin Counts</dt>
              <dd className="text-right font-mono-metric text-slate-200">
                {exp.num_bins.map((b) => formatCount(b)).join(', ')}
              </dd>
            </div>
            <div className="flex justify-between gap-4 border-b border-slate-800/80 pb-2">
              <dt className="text-slate-400">Chunk Element Sizes</dt>
              <dd className="text-right font-mono-metric text-slate-200">
                {exp.n_elements.map((n) => formatCount(n)).join(', ')}
              </dd>
            </div>
            <div className="flex justify-between gap-4 border-b border-slate-800/80 pb-2">
              <dt className="text-slate-400">CUDA Strategies (Arms)</dt>
              <dd className="text-right font-mono-metric text-slate-200">
                {Object.entries(exp.arms)
                  .map(([k, v]) => `${k}: ${v}`)
                  .join(' · ')}
              </dd>
            </div>
            <div className="flex justify-between gap-4">
              <dt className="text-slate-400">Host Overhead Source</dt>
              <dd className="text-right font-mono-metric text-slate-200">
                {hw.host_cpu_note} ({formatCount(vc.host_overhead_rows)} chunks)
              </dd>
            </div>
          </dl>
        </section>

        <section className="rounded-xl border border-slate-800 bg-[#111827]/90 p-5">
          <div className="text-sm font-semibold text-slate-100">
            Scientific Provenance Badge System
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Every chart and metric card displays one of these six provenance tags so measured hardware data is never conflated with replay or conceptual diagrams.
          </p>
          <div className="mt-4 space-y-2.5">
            {PROVENANCE_LEGEND.map((item) => (
              <div
                key={item.kind}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800/80 bg-slate-900/50 px-3 py-2"
              >
                <ProvenanceBadge kind={item.kind} />
                <span className="text-xs text-slate-300">{item.note}</span>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
