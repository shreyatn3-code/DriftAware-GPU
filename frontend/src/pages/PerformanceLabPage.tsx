import { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import { Activity, Cpu, Gauge, GitCompare, Layers } from 'lucide-react';
import { useJsonBundle } from '../hooks/useJsonBundle';
import { ProvenanceBadge } from '../components/ProvenanceBadge';
import { SectionHeader } from '../components/SectionHeader';
import { FilterBar } from '../components/FilterBar';
import { MetricCard } from '../components/MetricCard';
import { CaveatBanner } from '../components/CaveatBanner';
import { EmptyState } from '../components/EmptyState';
import { TimeVsBinsChart, type BinSweepPoint } from '../charts/TimeVsBinsChart';
import { CrossoverScatterChart, type CrossoverPoint } from '../charts/CrossoverScatterChart';
import { ThroughputBarChart, type ThroughputArmRow } from '../charts/ThroughputBarChart';
import { ScopeComparisonChart, type ScopeComparisonRow } from '../charts/ScopeComparisonChart';
import type { DataManifest, ReplayResultsBundle } from '../types/research';
import { formatConfidenceInterval, formatCount, formatMs, formatPct } from '../utils/formatters';

interface RepeatDistSummary {
  seed: number;
  n_elements: number;
  num_bins: number;
  workload: string;
  arm: number;
  repeat_count: number;
  mean_ms: number;
  std_ms: number;
  min_ms: number;
  p25_ms: number;
  median_ms: number;
  p75_ms: number;
  max_ms: number;
  iqr_ms: number;
}

interface ConditionSummary {
  seed: number;
  n_elements: number;
  num_bins: number;
  workload: string;
  arm: number;
  chunk_count: number;
  kernel_ms_mean_of_medians: number;
  kernel_ms_std_of_medians: number;
  e2e_ms_mean_of_medians: number;
}

interface PerChunkTiming {
  workload: string;
  seed: number;
  chunk_id: number;
  arm: number;
  num_bins: number;
  n_elements: number;
  collision_prob: number;
  norm_entropy: number;
  max_bin_share: number;
  kernel_ms_median: number;
  kernel_ms_iqr: number;
  e2e_ms_median: number;
}

interface RawTimingsBundle {
  schema_version: string;
  provenance: string;
  repeat_distribution_summary: { records: RepeatDistSummary[] };
  summary_by_condition: { records: ConditionSummary[] };
  per_chunk_records: { records: PerChunkTiming[] };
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
  accuracy_pct_mean: number;
  accuracy_pct_ci95_low: number;
  accuracy_pct_ci95_high: number;
  beats_best_fixed: boolean;
  best_fixed_arm: number;
  best_fixed_total_ms: number;
  oracle_total_ms: number;
}

interface PerformanceLabPageProps {
  manifest: DataManifest;
}

const WORKLOAD_OPTIONS = [
  { value: 'uniform', label: 'uniform' },
  { value: 'moderate_skew', label: 'moderate skew' },
  { value: 'extreme_skew', label: 'extreme skew' },
  { value: 'scheduled_dynamic', label: 'scheduled dynamic' },
  { value: 'rotating_dynamic', label: 'rotating dynamic' },
];

const SEED_OPTIONS = [
  { value: '2', label: 'Seed 2 (held-out eval)' },
  { value: '1', label: 'Seed 1 (tuning)' },
];

const N_ELEMENTS_OPTIONS = [
  { value: '1048576', label: '1,048,576 (2²⁰ — full bin sweep)' },
  { value: '262144', label: '262,144 (2¹⁸ — 256 bins only)' },
  { value: '4194304', label: '4,194,304 (2²² — 256 bins only)' },
];

const BIN_COUNTS = [256, 4096, 8192, 12288];

const CROSSOVER_PAIR_OPTIONS = [
  { value: '1-0', label: 'Arm 1 (Shared) − Arm 0 (Global)' },
  { value: '2-0', label: 'Arm 2 (Privatized) − Arm 0 (Global)' },
  { value: '2-1', label: 'Arm 2 (Privatized) − Arm 1 (Shared)' },
];

const CROSSOVER_X_OPTIONS = [
  { value: 'collision_prob', label: 'Collision Probability' },
  { value: 'norm_entropy', label: 'Normalized Entropy' },
  { value: 'max_bin_share', label: 'Max Bin Share' },
];

const SETTING_OPTIONS = [
  { value: 'bins_12288_at_2p20', label: '12,288 bins (2²⁰)' },
  { value: 'bins_256_at_2p20', label: '256 bins (2²⁰)' },
  { value: 'pooled_all_bins_at_2p20', label: 'Pooled all bins (2²⁰)' },
];

const TIMING_MODE_OPTIONS = [
  { value: 'repeat_sampled', label: 'Repeat-sampled (primary)' },
  { value: 'median_only', label: 'Median-only' },
];

const ARM_SHORT_NAMES: Record<number, string> = {
  0: 'Arm 0: Global Atomic',
  1: 'Arm 1: Shared Hist',
  2: 'Arm 2: Privatized',
};

const COMPARE_CONTROLLERS: Array<{ id: string; label: string }> = [
  { id: 'oracle_hindsight', label: 'Oracle' },
  { id: 'rule_based', label: 'Rule-Based' },
  { id: 'driftaware_full_curr', label: 'DriftAware' },
  { id: 'static_0', label: 'Static 0' },
  { id: 'static_1', label: 'Static 1' },
  { id: 'static_2', label: 'Static 2' },
];

export function PerformanceLabPage({ manifest }: PerformanceLabPageProps) {
  const [workload, setWorkload] = useState('uniform');
  const [seed, setSeed] = useState('2');
  const [nElements, setNElements] = useState('1048576');
  const [numBins, setNumBins] = useState('12288');
  const [logScale, setLogScale] = useState(true);

  const [crossPair, setCrossPair] = useState('1-0');
  const [crossX, setCrossX] = useState<'collision_prob' | 'norm_entropy' | 'max_bin_share'>('collision_prob');
  const [crossWorkloadsScope, setCrossWorkloadsScope] = useState<'all_at_bins' | 'selected_only'>('all_at_bins');

  const [setting, setSetting] = useState('bins_12288_at_2p20');
  const [timingMode, setTimingMode] = useState('repeat_sampled');

  const rawState = useJsonBundle<RawTimingsBundle>('raw_timings_summary.json');
  const replayState = useJsonBundle<ReplayResultsBundle>('replay_results.json');

  const handleNElementsChange = (val: string) => {
    setNElements(val);
    if (val !== '1048576') setNumBins('256');
  };
  const handleNumBinsChange = (val: string) => {
    setNumBins(val);
    if (val !== '256' && nElements !== '1048576') setNElements('1048576');
  };

  const validBinsOptions = useMemo(() => {
    const allowed = nElements === '1048576' ? BIN_COUNTS : [256];
    return allowed.map((b) => ({ value: String(b), label: `${formatCount(b)} bins` }));
  }, [nElements]);

  // 3.1 Bin sweep (kernel median + repeat IQR, and separate E2E mean of medians)
  const { kernelBinSweep, e2eBinSweep } = useMemo(() => {
    if (rawState.status !== 'ready' || !rawState.data) {
      return { kernelBinSweep: [] as BinSweepPoint[], e2eBinSweep: [] as BinSweepPoint[] };
    }
    const nEl = Number(nElements);
    const sd = Number(seed);
    const binsList = nEl === 1048576 ? BIN_COUNTS : [256];

    const kPoints: BinSweepPoint[] = [];
    const ePoints: BinSweepPoint[] = [];
    for (const nb of binsList) {
      const repRows = rawState.data.repeat_distribution_summary.records.filter(
        (r) => r.workload === workload && r.seed === sd && r.n_elements === nEl && r.num_bins === nb,
      );
      const condRows = rawState.data.summary_by_condition.records.filter(
        (r) => r.workload === workload && r.seed === sd && r.n_elements === nEl && r.num_bins === nb,
      );
      const repByArm = new Map(repRows.map((r) => [r.arm, r]));
      const condByArm = new Map(condRows.map((r) => [r.arm, r]));

      kPoints.push({
        num_bins: nb,
        label: formatCount(nb),
        arm0_ms: repByArm.get(0)?.median_ms ?? null,
        arm1_ms: repByArm.get(1)?.median_ms ?? null,
        arm2_ms: repByArm.get(2)?.median_ms ?? null,
        arm0_iqr: repByArm.get(0)?.iqr_ms ?? null,
        arm1_iqr: repByArm.get(1)?.iqr_ms ?? null,
        arm2_iqr: repByArm.get(2)?.iqr_ms ?? null,
      });

      ePoints.push({
        num_bins: nb,
        label: formatCount(nb),
        arm0_ms: condByArm.get(0)?.e2e_ms_mean_of_medians ?? null,
        arm1_ms: condByArm.get(1)?.e2e_ms_mean_of_medians ?? null,
        arm2_ms: condByArm.get(2)?.e2e_ms_mean_of_medians ?? null,
      });
    }
    return { kernelBinSweep: kPoints, e2eBinSweep: ePoints };
  }, [rawState, workload, seed, nElements]);

  // 3.2 Crossover scatter across chunks
  const { crossoverPoints, positiveCount } = useMemo(() => {
    if (rawState.status !== 'ready' || !rawState.data) {
      return { crossoverPoints: [] as CrossoverPoint[], positiveCount: 0 };
    }
    const [leftArm, rightArm] = crossPair.split('-').map(Number);
    const sd = Number(seed);
    const nEl = Number(nElements);
    const nb = Number(numBins);

    const recs = rawState.data.per_chunk_records.records.filter(
      (r) =>
        r.seed === sd &&
        r.n_elements === nEl &&
        r.num_bins === nb &&
        (crossWorkloadsScope === 'all_at_bins' || r.workload === workload),
    );

    const grouped = new Map<string, Map<number, PerChunkTiming>>();
    for (const r of recs) {
      const k = `${r.workload}::${r.chunk_id}`;
      let m = grouped.get(k);
      if (!m) {
        m = new Map<number, PerChunkTiming>();
        grouped.set(k, m);
      }
      m.set(r.arm, r);
    }

    const pts: CrossoverPoint[] = [];
    for (const armMap of grouped.values()) {
      const aL = armMap.get(leftArm);
      const aR = armMap.get(rightArm);
      if (!aL || !aR) continue;
      pts.push({
        chunk_id: aL.chunk_id,
        workload: aL.workload,
        num_bins: aL.num_bins,
        x_val: aL[crossX],
        diff_ms: aL.kernel_ms_median - aR.kernel_ms_median,
        arm_left_ms: aL.kernel_ms_median,
        arm_right_ms: aR.kernel_ms_median,
      });
    }
    return {
      crossoverPoints: pts,
      positiveCount: pts.filter((p) => p.diff_ms > 0).length,
    };
  }, [rawState, crossPair, crossX, crossWorkloadsScope, workload, seed, nElements, numBins]);

  // 3.3 Derived Throughput: M elem/s = n_elements / (time_ms * 1000)
  const { kernelThroughput, e2eThroughput } = useMemo(() => {
    if (rawState.status !== 'ready' || !rawState.data) {
      return { kernelThroughput: [] as ThroughputArmRow[], e2eThroughput: [] as ThroughputArmRow[] };
    }
    const sd = Number(seed);
    const nEl = Number(nElements);
    const nb = Number(numBins);

    const conds = rawState.data.summary_by_condition.records.filter(
      (r) => r.workload === workload && r.seed === sd && r.n_elements === nEl && r.num_bins === nb,
    );
    const condMap = new Map(conds.map((c) => [c.arm, c]));

    const kRows: ThroughputArmRow[] = [];
    const eRows: ThroughputArmRow[] = [];
    for (const arm of [0, 1, 2]) {
      const c = condMap.get(arm);
      if (!c) continue;
      kRows.push({
        arm,
        label: ARM_SHORT_NAMES[arm],
        median_ms: c.kernel_ms_mean_of_medians,
        throughput_melem_s: nEl / (c.kernel_ms_mean_of_medians * 1000),
      });
      eRows.push({
        arm,
        label: ARM_SHORT_NAMES[arm],
        median_ms: c.e2e_ms_mean_of_medians,
        throughput_melem_s: nEl / (c.e2e_ms_mean_of_medians * 1000),
      });
    }
    return { kernelThroughput: kRows, e2eThroughput: eRows };
  }, [rawState, workload, seed, nElements, numBins]);

  // 3.4 & 3.5 Replay Comparison & Amortization (strictly separated scopes)
  const replayData = useMemo(() => {
    if (replayState.status !== 'ready' || !replayState.data) {
      return {
        kernelRows: [] as ReplayMainRow[],
        e2eRows: [] as ReplayMainRow[],
        kernelChart: [] as ScopeComparisonRow[],
        e2eChart: [] as ScopeComparisonRow[],
        amortKernel: [] as ReplayMainRow[],
        amortE2e: [] as ReplayMainRow[],
        bestFixedKernelMs: 0,
        bestFixedE2eMs: 0,
        bestFixedArm: 1,
      };
    }
    const allMain = replayState.data.main_results as unknown as ReplayMainRow[];
    const filterScope = (scope: string) =>
      allMain.filter(
        (r) => r.setting === setting && r.timing_mode === timingMode && r.eval_scope === scope,
      );

    const kAll = filterScope('kernel_only');
    const eAll = filterScope('e2e_with_colab_cpu');

    const toChart = (rows: ReplayMainRow[]): ScopeComparisonRow[] => {
      const out: ScopeComparisonRow[] = [];
      for (const c of COMPARE_CONTROLLERS) {
        const m = rows.find((r) => r.controller === c.id);
        if (m) {
          out.push({
            controller: m.controller,
            label: c.label,
            cum_time_ms_mean: m.cum_time_ms_mean,
            cum_time_ms_ci95_low: m.cum_time_ms_ci95_low,
            cum_time_ms_ci95_high: m.cum_time_ms_ci95_high,
            regret_vs_best_fixed_ms_mean: m.regret_vs_best_fixed_ms_mean,
            accuracy_pct_mean: m.accuracy_pct_mean,
            beats_best_fixed: m.beats_best_fixed,
          });
        }
      }
      return out;
    };

    const pickAmort = (rows: ReplayMainRow[]) => {
      const order = [
        'static_1',
        'static_0',
        'rule_based',
        'driftaware_full_curr',
        'driftaware_amort_N5',
        'driftaware_amort_N10',
      ];
      const bfArm = rows[0]?.best_fixed_arm ?? 1;
      const keep = order.filter((id) => !id.startsWith('static_') || id === `static_${bfArm}`);
      return keep
        .map((id) => rows.find((r) => r.controller === id))
        .filter((r): r is ReplayMainRow => r !== undefined);
    };

    return {
      kernelRows: kAll,
      e2eRows: eAll,
      kernelChart: toChart(kAll),
      e2eChart: toChart(eAll),
      amortKernel: pickAmort(kAll),
      amortE2e: pickAmort(eAll),
      bestFixedKernelMs: kAll[0]?.best_fixed_total_ms ?? 0,
      bestFixedE2eMs: eAll[0]?.best_fixed_total_ms ?? 0,
      bestFixedArm: kAll[0]?.best_fixed_arm ?? 1,
    };
  }, [replayState, setting, timingMode]);

  const [leftArmIdx, rightArmIdx] = crossPair.split('-').map(Number);

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-8"
    >
      {/* Shared Tesla T4 measurement filters */}
      <section>
        <SectionHeader
          title="Strategy Performance vs. Bin Count & Element Size"
          description="Measured Tesla T4 timings across Arm 0 (global_atomic), Arm 1 (shared_histogram), and Arm 2 (privatized_histogram) with 20 repeats/chunk."
          provenance="measured_gpu"
          methodologyNote="Kernel panel uses exact repeat medians and IQR across 800 repeats/condition (40 chunks × 20 repeats); E2E panel uses summary_by_condition mean of e2e_ms_median."
        />

        <div className="mt-4">
          <FilterBar
            controls={[
              {
                id: 'lab-workload',
                label: 'Workload',
                value: workload,
                options: WORKLOAD_OPTIONS,
                onChange: setWorkload,
              },
              {
                id: 'lab-seed',
                label: 'Seed',
                value: seed,
                options: SEED_OPTIONS,
                onChange: setSeed,
              },
              {
                id: 'lab-elements',
                label: 'Elements',
                value: nElements,
                options: N_ELEMENTS_OPTIONS,
                onChange: handleNElementsChange,
              },
              {
                id: 'lab-bins',
                label: 'Focus Bins',
                value: numBins,
                options: validBinsOptions,
                onChange: handleNumBinsChange,
              },
            ]}
            rightSlot={
              <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={logScale}
                  onChange={(e) => setLogScale(e.target.checked)}
                  className="accent-cyan-400"
                />
                Log Y-axis
              </label>
            }
          />
        </div>

        {/* 3.1 Strictly separate Kernel vs GPU E2E charts */}
        <div className="mt-4 grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Kernel-Only Scope: Kernel Median vs. Bins
                </h3>
                <p className="text-[11px] text-slate-400">
                  MEASURED TESLA T4 GPU · Repeat median (ms) &amp; IQR in tooltip ({workload}, seed {seed}, N={formatCount(Number(nElements))})
                </p>
              </div>
              <ProvenanceBadge kind="measured_gpu" />
            </div>
            {rawState.status === 'ready' && kernelBinSweep.length > 0 ? (
              <TimeVsBinsChart
                data={kernelBinSweep}
                yLabel="Kernel ms"
                logScale={logScale}
                hasIqr
              />
            ) : (
              <EmptyState
                title="Loading kernel bin sweep"
                description="Reading measured repeat distributions…"
                badgeText={rawState.status === 'loading' ? 'Loading…' : 'Empty'}
              />
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  GPU End-to-End Scope: E2E Time vs. Bins
                </h3>
                <p className="text-[11px] text-slate-400">
                  MEASURED TESLA T4 GPU · Separate axis (includes H2D + memset + kernel + D2H; excludes Colab CPU)
                </p>
              </div>
              <ProvenanceBadge kind="measured_gpu" />
            </div>
            {rawState.status === 'ready' && e2eBinSweep.length > 0 ? (
              <TimeVsBinsChart
                data={e2eBinSweep}
                yLabel="GPU E2E ms"
                logScale={logScale}
                hasIqr={false}
              />
            ) : (
              <EmptyState
                title="Loading GPU E2E bin sweep"
                description="Reading measured E2E condition summaries…"
                badgeText={rawState.status === 'loading' ? 'Loading…' : 'Empty'}
              />
            )}
          </div>
        </div>
      </section>

      {/* 3.2 Strategy Crossover Analysis */}
      <section>
        <SectionHeader
          title="Strategy Crossover Analysis"
          description="Per-chunk kernel timing differences across workload distributional features. Positive diff favors the right strategy; negative favors the left."
          provenance="measured_gpu"
          methodologyNote="Exact kernel_ms_median differences per chunk from gpu_timings_*.csv. At 12,288 bins (2²⁰, seed 2), Arm 0 beats Arm 1 on all 40 uniform chunks and chunks 0–9 of scheduled_dynamic (50 chunks total)."
        />

        <div className="mt-3">
          <CaveatBanner
            severity="info"
            title="Hardware- and Configuration-Specific Crossover"
            message={`The 12,288-bin uniform crossover (where Arm 0 global_atomic outperforms Arm 1 shared_histogram by ~0.067–0.076 ms/chunk due to low bin collision and high shared-memory zeroing/merge overhead) is specific to the tested NVIDIA Tesla T4 GPU, block_size=${manifest.hardware_metadata.block_size}, and int32 workloads. It should not be generalized into a universal GPU rule without broader hardware testing.`}
          />
        </div>

        <div className="mt-4">
          <FilterBar
            controls={[
              {
                id: 'cross-pair',
                label: 'Pair Difference',
                value: crossPair,
                options: CROSSOVER_PAIR_OPTIONS,
                onChange: setCrossPair,
              },
              {
                id: 'cross-x',
                label: 'X-Axis Feature',
                value: crossX,
                options: CROSSOVER_X_OPTIONS,
                onChange: (v) => setCrossX(v as 'collision_prob' | 'norm_entropy' | 'max_bin_share'),
              },
              {
                id: 'cross-scope',
                label: 'Chunks Shown',
                value: crossWorkloadsScope,
                options: [
                  { value: 'all_at_bins', label: `All 5 workloads @ ${formatCount(Number(numBins))} bins` },
                  { value: 'selected_only', label: `${workload} only @ ${formatCount(Number(numBins))} bins` },
                ],
                onChange: (v) => setCrossWorkloadsScope(v as 'all_at_bins' | 'selected_only'),
              },
            ]}
            rightSlot={
              <span className="font-mono-metric text-xs text-slate-300">
                Positive points: <span className="text-amber-300">{positiveCount}</span> / {crossoverPoints.length}
              </span>
            }
          />
        </div>

        <div className="mt-4 rounded-xl border border-slate-800 bg-[#111827] p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs text-slate-300">
              <GitCompare className="h-4 w-4 text-cyan-400" />
              <span>
                <strong className="text-emerald-300">&lt; 0</strong>: {ARM_SHORT_NAMES[leftArmIdx]} faster ·{' '}
                <strong className="text-amber-300">&gt; 0</strong>: {ARM_SHORT_NAMES[rightArmIdx]} faster ·{' '}
                Seed {seed}, N={formatCount(Number(nElements))}, {formatCount(Number(numBins))} bins
              </span>
            </div>
            <ProvenanceBadge kind="measured_gpu" />
          </div>
          {rawState.status === 'ready' && crossoverPoints.length > 0 ? (
            <CrossoverScatterChart
              data={crossoverPoints}
              xLabel={CROSSOVER_X_OPTIONS.find((o) => o.value === crossX)?.label ?? crossX}
              pairLabel={`Arm ${leftArmIdx} − Arm ${rightArmIdx}`}
              leftName={ARM_SHORT_NAMES[leftArmIdx]}
              rightName={ARM_SHORT_NAMES[rightArmIdx]}
            />
          ) : (
            <EmptyState
              title="Loading crossover scatter"
              description="Computing per-chunk strategy differences…"
              badgeText={rawState.status === 'loading' ? 'Loading…' : 'Empty'}
            />
          )}
        </div>
      </section>

      {/* 3.3 Derived Effective Throughput Analysis */}
      <section>
        <SectionHeader
          title="Effective Throughput Analysis (Derived Metric)"
          description="Computed from measured Tesla T4 times using Throughput (M elem/s) = n_elements / (time_ms × 1000). Not a hardware performance counter."
          provenance="derived_metric"
          methodologyNote="Formula: Throughput (million elements/s) = n_elements / (time_ms × 1000). Kernel throughput uses kernel_ms_mean_of_medians; E2E throughput uses e2e_ms_mean_of_medians."
        />

        <div className="mt-4 grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Kernel-Only Throughput (M elem/s)
                </h3>
                <p className="text-[11px] text-slate-400">
                  Formula: n_elements / (kernel_ms × 1000) · {workload}, {formatCount(Number(numBins))} bins
                </p>
              </div>
              <ProvenanceBadge kind="derived_metric" />
            </div>
            {kernelThroughput.length > 0 ? (
              <ThroughputBarChart data={kernelThroughput} yLabel="Kernel M elem/s" />
            ) : (
              <EmptyState title="Loading throughput" description="Deriving kernel throughput…" badgeText="Loading…" />
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  GPU End-to-End Throughput (M elem/s)
                </h3>
                <p className="text-[11px] text-slate-400">
                  Separate scale: n_elements / (e2e_ms × 1000) · Includes H2D/memset/D2H
                </p>
              </div>
              <ProvenanceBadge kind="derived_metric" />
            </div>
            {e2eThroughput.length > 0 ? (
              <ThroughputBarChart data={e2eThroughput} yLabel="GPU E2E M elem/s" />
            ) : (
              <EmptyState title="Loading E2E throughput" description="Deriving GPU E2E throughput…" badgeText="Loading…" />
            )}
          </div>
        </div>
      </section>

      {/* 3.4 & 3.5 Replay Performance Comparison & Amortization Analysis */}
      <section className="space-y-4">
        <SectionHeader
          title="Controller Performance Comparison & Decision Amortization (N = 1, 5, 10)"
          description="F2 seed-2 evaluation comparing best_fixed, rule_based, driftaware_full_curr (N=1), and amortized decision intervals (N=5, N=10)."
          provenance="replay_derived"
          methodologyNote="Supported directly in replay_main_results.csv via decision_interval ∈ {1, 5, 10} in src/adaptive_controller.py. Kernel-only and E2E scopes remain strictly separated."
        />

        <CaveatBanner
          severity="warning"
          title="No Adaptive Controller Beats Best-Fixed End-to-End"
          message="Rule-based control outperforms DriftAware Full and beats best_fixed in kernel_only (-3.734 ms at 12,288 bins; -3.685 ms pooled). However, in e2e_with_colab_cpu, host CPU overhead erases kernel savings; even amortizing decisions by N=5 or N=10 still trails best_fixed end-to-end while sacrificing selection accuracy."
        />

        <FilterBar
          controls={[
            {
              id: 'lab-replay-setting',
              label: 'Replay Setting',
              value: setting,
              options: SETTING_OPTIONS,
              onChange: setSetting,
            },
            {
              id: 'lab-replay-timing',
              label: 'Timing Mode',
              value: timingMode,
              options: TIMING_MODE_OPTIONS,
              onChange: setTimingMode,
            },
          ]}
        />

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  kernel_only Controller Cumulative Time (ms)
                </h3>
                <p className="text-[11px] text-slate-400">
                  95% CIs in tooltip &amp; table · Lower is better
                </p>
              </div>
              <ProvenanceBadge kind="replay_derived" />
            </div>
            {replayData.kernelChart.length > 0 ? (
              <ScopeComparisonChart
                data={replayData.kernelChart}
                bestFixedMs={replayData.bestFixedKernelMs}
                bestFixedLabel={`static_${replayData.bestFixedArm}`}
              />
            ) : (
              <EmptyState title="Loading kernel_only results" description="Reading replay results…" badgeText="Loading…" />
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  e2e_with_colab_cpu Cumulative Time (ms)
                </h3>
                <p className="text-[11px] text-slate-400">
                  Separate scope · Includes measured Xeon host decision overhead
                </p>
              </div>
              <ProvenanceBadge kind="replay_derived" />
            </div>
            {replayData.e2eChart.length > 0 ? (
              <ScopeComparisonChart
                data={replayData.e2eChart}
                bestFixedMs={replayData.bestFixedE2eMs}
                bestFixedLabel={`static_${replayData.bestFixedArm}`}
              />
            ) : (
              <EmptyState title="Loading E2E results" description="Reading replay results…" badgeText="Loading…" />
            )}
          </div>
        </div>

        {/* Amortization N=1, 5, 10 Side-by-Side Comparison Tables */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {[
            {
              title: 'kernel_only Amortization & Baseline Summary',
              icon: <Gauge className="h-4 w-4 text-emerald-400" />,
              rows: replayData.amortKernel,
            },
            {
              title: 'e2e_with_colab_cpu Amortization & Baseline Summary',
              icon: <Cpu className="h-4 w-4 text-cyan-400" />,
              rows: replayData.amortE2e,
            },
          ].map((panel) => (
            <div
              key={panel.title}
              className="overflow-x-auto rounded-xl border border-slate-800 bg-[#111827]"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
                <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                  {panel.icon}
                  <span>{panel.title}</span>
                </div>
                <ProvenanceBadge kind="replay_derived" />
              </div>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="px-4 py-2 font-medium">Controller</th>
                    <th className="px-4 py-2 font-medium">Cum. Time (95% CI)</th>
                    <th className="px-4 py-2 font-medium">Δ Best Fixed</th>
                    <th className="px-4 py-2 font-medium">Accuracy</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {panel.rows.map((r) => (
                    <tr key={`${panel.title}-${r.controller}`} className="hover:bg-slate-800/30">
                      <td className="px-4 py-2 font-mono-metric text-slate-100">
                        {r.controller}
                      </td>
                      <td className="px-4 py-2 font-mono-metric text-slate-200">
                        <div>{formatMs(r.cum_time_ms_mean)}</div>
                        <div className="text-[10px] text-slate-500">
                          {formatConfidenceInterval(r.cum_time_ms_ci95_low, r.cum_time_ms_ci95_high, 'ms', 2)}
                        </div>
                      </td>
                      <td
                        className={`px-4 py-2 font-mono-metric ${
                          r.regret_vs_best_fixed_ms_mean < -0.001
                            ? 'font-semibold text-emerald-300'
                            : r.regret_vs_best_fixed_ms_mean > 0.001
                              ? 'text-amber-300'
                              : 'text-slate-300'
                        }`}
                      >
                        {r.regret_vs_best_fixed_ms_mean > 0 ? '+' : ''}
                        {formatMs(r.regret_vs_best_fixed_ms_mean)}
                      </td>
                      <td className="px-4 py-2 font-mono-metric text-slate-200">
                        {formatPct(r.accuracy_pct_mean, 1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <MetricCard
            label="Kernel-Only Best Fixed"
            value={formatMs(replayData.bestFixedKernelMs)}
            sublabel={`static_${replayData.bestFixedArm} (${setting})`}
            provenance="replay_derived"
            accent="blue"
            icon={<Layers className="h-4 w-4" />}
          />
          <MetricCard
            label="E2E Best Fixed"
            value={formatMs(replayData.bestFixedE2eMs)}
            sublabel={`Zero host CPU decision cost (${setting})`}
            provenance="replay_derived"
            accent="cyan"
            icon={<Activity className="h-4 w-4" />}
          />
          <MetricCard
            label="Amortization Insight"
            value="N=5, N=10 Supported"
            sublabel="Cuts CPU cost 5×–10×; still trails best fixed E2E"
            provenance="replay_derived"
            accent="amber"
          />
        </div>
      </section>
    </motion.div>
  );
}
