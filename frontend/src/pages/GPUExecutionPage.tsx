import { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import {
  ArrowRight,
  Cpu,
  HardDrive,
  Server,
  Timer,
} from 'lucide-react';
import { useJsonBundle } from '../hooks/useJsonBundle';
import { ProvenanceBadge } from '../components/ProvenanceBadge';
import { SectionHeader } from '../components/SectionHeader';
import { FilterBar } from '../components/FilterBar';
import { MetricCard } from '../components/MetricCard';
import { CaveatBanner } from '../components/CaveatBanner';
import { EmptyState } from '../components/EmptyState';
import {
  KernelTimelineChart,
  type GpuArmChunkPoint,
} from '../charts/KernelTimelineChart';
import {
  HostOverheadStackedChart,
  HostOverheadTimelineChart,
} from '../charts/HostOverheadChart';
import type { DataManifest, HostOverheadBundle } from '../types/research';
import { formatCount, formatMs } from '../utils/formatters';

interface TimingRecord {
  workload: string;
  seed: number;
  chunk_id: number;
  arm: number;
  num_bins: number;
  n_elements: number;
  kernel_ms_median: number;
  kernel_ms_iqr: number;
  e2e_ms_median: number;
  block_size: number;
  grid_size: number;
  repeats: number;
  gpu_name: string;
  driver: string;
  cuda_version: number;
  dtype: string;
}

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

interface RawTimingsSummaryBundle {
  schema_version: string;
  provenance: string;
  hardware_metadata: {
    gpu_name: string[];
    driver: string[];
    cuda_version: number[];
    block_size: number[];
    dtype: string[];
    repeats_per_chunk_arm: number[];
  };
  repeat_distribution_summary: {
    provenance: string;
    records: RepeatDistSummary[];
  };
  per_chunk_records: {
    provenance: string;
    records: TimingRecord[];
  };
}

interface GPUExecutionPageProps {
  manifest: DataManifest;
}

const WORKLOAD_OPTIONS = [
  { value: 'scheduled_dynamic', label: 'scheduled dynamic' },
  { value: 'rotating_dynamic', label: 'rotating dynamic' },
  { value: 'uniform', label: 'uniform' },
  { value: 'moderate_skew', label: 'moderate skew' },
  { value: 'extreme_skew', label: 'extreme skew' },
];

const SEED_OPTIONS = [
  { value: '2', label: 'Seed 2 (held-out eval)' },
  { value: '1', label: 'Seed 1 (tuning)' },
];

const N_ELEMENTS_OPTIONS = [
  { value: '1048576', label: '1,048,576 (2²⁰ — all bin counts)' },
  { value: '262144', label: '262,144 (2¹⁸ — 256 bins only)' },
  { value: '4194304', label: '4,194,304 (2²² — 256 bins only)' },
];

const NUM_BINS_ALL = [256, 4096, 8192, 12288];

const CONCEPTUAL_PIPELINE_STAGES = [
  {
    title: '1. Host Input Prep',
    detail: 'int32 bin indices chunk',
    note: 'da_upload_chunk() measures H2D copy time',
  },
  {
    title: '2. Zero & Launch Setup',
    detail: 'cudaMemsetAsync(d_hist, 0)',
    note: 'Timed separately from kernel_ms',
  },
  {
    title: '3. Kernel Execution',
    detail: 'Arm 0 / Arm 1 / Arm 2',
    note: 'cudaEvent kernel_ms window',
  },
  {
    title: '4. GPU Aggregation',
    detail: 'Global / Shared / Privatized',
    note: 'grid=256, block=256',
  },
  {
    title: '5. Result Transfer & Check',
    detail: 'D2H cudaMemcpy + verify',
    note: '100% correct == True across 7,200 rows',
  },
];

export function GPUExecutionPage({ manifest }: GPUExecutionPageProps) {
  const [workload, setWorkload] = useState('scheduled_dynamic');
  const [seed, setSeed] = useState('2');
  const [nElements, setNElements] = useState('1048576');
  const [numBins, setNumBins] = useState('12288');
  const [includeWarmupChunk0, setIncludeWarmupChunk0] = useState(false);

  const rawState = useJsonBundle<RawTimingsSummaryBundle>('raw_timings_summary.json');
  const hostState = useJsonBundle<HostOverheadBundle>('host_overhead.json');

  // Keep (n_elements, num_bins) valid against measured experiment matrix
  const handleNElementsChange = (val: string) => {
    setNElements(val);
    if (val !== '1048576') {
      setNumBins('256');
    }
  };
  const handleNumBinsChange = (val: string) => {
    setNumBins(val);
    if (val !== '256' && nElements !== '1048576') {
      setNElements('1048576');
    }
  };

  const validBinsOptions = useMemo(() => {
    const allowed = nElements === '1048576' ? NUM_BINS_ALL : [256];
    return allowed.map((b) => ({
      value: String(b),
      label: `${formatCount(b)} bins`,
    }));
  }, [nElements]);

  const { kernelPoints, e2ePoints, derivedTransferStats, hardwareSample } = useMemo(() => {
    if (rawState.status !== 'ready' || !rawState.data) {
      return {
        kernelPoints: [] as GpuArmChunkPoint[],
        e2ePoints: [] as GpuArmChunkPoint[],
        derivedTransferStats: null as {
          meanTransferMemsetArm0: number;
          meanTransferMemsetArm1: number;
          meanTransferMemsetArm2: number;
        } | null,
        hardwareSample: null as TimingRecord | null,
      };
    }

    const recs = rawState.data.per_chunk_records.records.filter(
      (r) =>
        r.workload === workload &&
        r.seed === Number(seed) &&
        r.n_elements === Number(nElements) &&
        r.num_bins === Number(numBins),
    );

    const byChunk = new Map<number, Map<number, TimingRecord>>();
    for (const r of recs) {
      let m = byChunk.get(r.chunk_id);
      if (!m) {
        m = new Map<number, TimingRecord>();
        byChunk.set(r.chunk_id, m);
      }
      m.set(r.arm, r);
    }

    const sortedChunkIds = Array.from(byChunk.keys()).sort((a, b) => a - b);
    const kPts: GpuArmChunkPoint[] = [];
    const ePts: GpuArmChunkPoint[] = [];
    const diffs0: number[] = [];
    const diffs1: number[] = [];
    const diffs2: number[] = [];

    for (const cid of sortedChunkIds) {
      const m = byChunk.get(cid)!;
      const a0 = m.get(0);
      const a1 = m.get(1);
      const a2 = m.get(2);
      kPts.push({
        chunk_id: cid,
        arm0_ms: a0 ? a0.kernel_ms_median : null,
        arm1_ms: a1 ? a1.kernel_ms_median : null,
        arm2_ms: a2 ? a2.kernel_ms_median : null,
        arm0_iqr_ms: a0 ? a0.kernel_ms_iqr : null,
        arm1_iqr_ms: a1 ? a1.kernel_ms_iqr : null,
        arm2_iqr_ms: a2 ? a2.kernel_ms_iqr : null,
      });
      ePts.push({
        chunk_id: cid,
        arm0_ms: a0 ? a0.e2e_ms_median : null,
        arm1_ms: a1 ? a1.e2e_ms_median : null,
        arm2_ms: a2 ? a2.e2e_ms_median : null,
      });
      if (a0) diffs0.push(a0.e2e_ms_median - a0.kernel_ms_median);
      if (a1) diffs1.push(a1.e2e_ms_median - a1.kernel_ms_median);
      if (a2) diffs2.push(a2.e2e_ms_median - a2.kernel_ms_median);
    }

    const avg = (arr: number[]) => (arr.length ? arr.reduce((x, y) => x + y, 0) / arr.length : 0);

    return {
      kernelPoints: kPts,
      e2ePoints: ePts,
      derivedTransferStats: recs.length
        ? {
            meanTransferMemsetArm0: avg(diffs0),
            meanTransferMemsetArm1: avg(diffs1),
            meanTransferMemsetArm2: avg(diffs2),
          }
        : null,
      hardwareSample: recs[0] ?? null,
    };
  }, [rawState, workload, seed, nElements, numBins]);

  const repeatSummaryRows = useMemo(() => {
    if (rawState.status !== 'ready' || !rawState.data) return [];
    return rawState.data.repeat_distribution_summary.records
      .filter(
        (r) =>
          r.workload === workload &&
          r.seed === Number(seed) &&
          r.n_elements === Number(nElements) &&
          r.num_bins === Number(numBins),
      )
      .sort((a, b) => a.arm - b.arm);
  }, [rawState, workload, seed, nElements, numBins]);

  const steadyHost = hostState.status === 'ready' && hostState.data
    ? hostState.data.steady_state_medians_excl_chunk0_ms
    : null;

  const hostTimelineRows = useMemo(() => {
    if (hostState.status !== 'ready' || !hostState.data) return [];
    return includeWarmupChunk0
      ? hostState.data.per_chunk_records
      : hostState.data.per_chunk_records.filter((r) => r.chunk_id !== 0);
  }, [hostState, includeWarmupChunk0]);

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-8"
    >
      {/* Shared Filter Controls for Measured GPU Timings */}
      <section>
        <SectionHeader
          title="Measured Tesla T4 Kernel Execution Timeline"
          description="Actual per-chunk GPU kernel medians (20 repeats per chunk/arm) from experiments/results/raw/gpu_timings_*.csv."
          provenance="measured_gpu"
          methodologyNote="kernel_ms_median excludes cudaMemsetAsync and PCIe H2D/D2H transfers; tooltips include per-chunk kernel_ms_iqr."
        />

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-2.5">
          <span className="text-xs font-bold tracking-wide text-emerald-200">
            MEASURED TESLA T4 GPU DATA — DIRECT HARDWARE MEASUREMENTS (7,200 TIMING ROWS · 144,000 REPEATS)
          </span>
          <ProvenanceBadge kind="measured_gpu" />
        </div>

        <div className="mt-4">
          <FilterBar
            controls={[
              {
                id: 'gpu-workload',
                label: 'Workload',
                value: workload,
                options: WORKLOAD_OPTIONS,
                onChange: setWorkload,
              },
              {
                id: 'gpu-seed',
                label: 'Seed',
                value: seed,
                options: SEED_OPTIONS,
                onChange: setSeed,
              },
              {
                id: 'gpu-elements',
                label: 'Elements',
                value: nElements,
                options: N_ELEMENTS_OPTIONS,
                onChange: handleNElementsChange,
              },
              {
                id: 'gpu-bins',
                label: 'Num Bins',
                value: numBins,
                options: validBinsOptions,
                onChange: handleNumBinsChange,
              },
            ]}
          />
        </div>

        {/* Repeat variability summary table */}
        {repeatSummaryRows.length > 0 && (
          <div className="mt-4 overflow-x-auto rounded-xl border border-slate-800 bg-[#111827]">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-2.5">
              <span className="text-xs font-semibold text-slate-200">
                Repeat Variability Summary across 20 Repeats × 40 Chunks (n = 800 runs/arm)
              </span>
              <ProvenanceBadge kind="measured_gpu" />
            </div>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="px-4 py-2 font-medium">Strategy</th>
                  <th className="px-4 py-2 font-medium">Median (ms)</th>
                  <th className="px-4 py-2 font-medium">IQR (ms)</th>
                  <th className="px-4 py-2 font-medium">Mean ± Std (ms)</th>
                  <th className="px-4 py-2 font-medium">Min – Max (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {repeatSummaryRows.map((row) => (
                  <tr key={row.arm} className="hover:bg-slate-800/30">
                    <td className="px-4 py-2 font-mono-metric text-slate-200">
                      Arm {row.arm} ({manifest.experiments_metadata.arms[String(row.arm)]})
                    </td>
                    <td className="px-4 py-2 font-mono-metric font-semibold text-emerald-300">
                      {formatMs(row.median_ms, 4)}
                    </td>
                    <td className="px-4 py-2 font-mono-metric text-slate-300">
                      {formatMs(row.iqr_ms, 4)}
                    </td>
                    <td className="px-4 py-2 font-mono-metric text-slate-300">
                      {row.mean_ms.toFixed(4)} ± {row.std_ms.toFixed(4)} ms
                    </td>
                    <td className="px-4 py-2 font-mono-metric text-slate-400">
                      {row.min_ms.toFixed(4)} – {row.max_ms.toFixed(4)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* A & B: Strictly separated kernel_ms_median vs e2e_ms_median charts */}
        <div className="mt-4 grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Kernel Time Only (kernel_ms_median)
                </h3>
                <p className="text-[11px] text-slate-400">
                  MEASURED TESLA T4 GPU DATA · Pure kernel window (excludes H2D, D2H &amp; memset)
                </p>
              </div>
              <ProvenanceBadge kind="measured_gpu" />
            </div>
            {rawState.status === 'ready' && kernelPoints.length > 0 ? (
              <KernelTimelineChart
                data={kernelPoints}
                metricLabel="Kernel ms"
                showIqrInTooltip
              />
            ) : (
              <EmptyState
                title={rawState.status === 'loading' ? 'Loading GPU kernel timings' : 'No matching kernel records'}
                description="Reading per-chunk Tesla T4 CSV measurements…"
                badgeText={rawState.status === 'loading' ? 'Loading…' : 'Empty'}
              />
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  GPU End-to-End Time (e2e_ms_median)
                </h3>
                <p className="text-[11px] text-slate-400">
                  MEASURED TESLA T4 GPU DATA · Separate scope: h2d + memset + kernel + d2h
                </p>
              </div>
              <ProvenanceBadge kind="measured_gpu" />
            </div>
            {rawState.status === 'ready' && e2ePoints.length > 0 ? (
              <KernelTimelineChart
                data={e2ePoints}
                metricLabel="GPU E2E ms"
                showIqrInTooltip={false}
              />
            ) : (
              <EmptyState
                title={rawState.status === 'loading' ? 'Loading GPU E2E timings' : 'No matching E2E records'}
                description="Reading per-chunk Tesla T4 E2E measurements…"
                badgeText={rawState.status === 'loading' ? 'Loading…' : 'Empty'}
              />
            )}
          </div>
        </div>

        {derivedTransferStats && (
          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
            <MetricCard
              label="Arm 0 Mean H2D+Memset+D2H"
              value={formatMs(derivedTransferStats.meanTransferMemsetArm0, 4)}
              sublabel="mean(e2e_ms_median − kernel_ms_median)"
              provenance="derived_metric"
              accent="amber"
            />
            <MetricCard
              label="Arm 1 Mean H2D+Memset+D2H"
              value={formatMs(derivedTransferStats.meanTransferMemsetArm1, 4)}
              sublabel="mean(e2e_ms_median − kernel_ms_median)"
              provenance="derived_metric"
              accent="emerald"
            />
            <MetricCard
              label="Arm 2 Mean H2D+Memset+D2H"
              value={formatMs(derivedTransferStats.meanTransferMemsetArm2, 4)}
              sublabel="mean(e2e_ms_median − kernel_ms_median)"
              provenance="derived_metric"
              accent="cyan"
            />
          </div>
        )}
      </section>

      {/* C. Host Decision Overhead */}
      <section>
        <SectionHeader
          title="Host Decision Overhead (Colab Intel Xeon CPU)"
          description="Measured CPU time for 2¹⁴-subsample feature extraction, DisjointLinUCB.select_arm, and DisjointLinUCB.update from colab_host_overhead.csv."
          provenance="measured_cpu"
          methodologyNote="Steady-state medians exclude chunk_id=0 cold-start outlier (4.9872 ms total) per load_colab_host_overhead()."
        />

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-cyan-500/35 bg-cyan-500/10 px-4 py-2.5">
          <span className="text-xs font-bold tracking-wide text-cyan-200">
            MEASURED COLAB XEON HOST OVERHEAD — DOMINATES KERNEL-ONLY GAINS END-TO-END
          </span>
          <ProvenanceBadge kind="measured_cpu" />
        </div>

        {steadyHost && (
          <>
            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <MetricCard
                label="Feature Extraction"
                value={formatMs(steadyHost.feat_extract_ms_colab, 4)}
                sublabel="Steady-state median (excl. chunk 0)"
                provenance="measured_cpu"
                accent="cyan"
                icon={<Timer className="h-4 w-4" />}
              />
              <MetricCard
                label="LinUCB select_arm"
                value={formatMs(steadyHost.select_ms_colab, 4)}
                sublabel="Steady-state median (excl. chunk 0)"
                provenance="measured_cpu"
                accent="amber"
              />
              <MetricCard
                label="LinUCB update"
                value={formatMs(steadyHost.update_ms_colab, 4)}
                sublabel="Steady-state median (excl. chunk 0)"
                provenance="measured_cpu"
                accent="blue"
              />
              <MetricCard
                label="Total Decision Overhead"
                value={formatMs(steadyHost.total_decision_ms_colab, 4)}
                sublabel="vs. ~0.019 ms/chunk kernel margin"
                provenance="measured_cpu"
                accent="rose"
              />
            </div>

            <div className="mt-4 rounded-xl border border-slate-800 bg-[#111827] p-4">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-slate-200">
                  Steady-State Host Decision Breakdown (Excluding Warm-Up Chunk 0)
                </h3>
                <ProvenanceBadge kind="measured_cpu" />
              </div>
              <HostOverheadStackedChart
                row={{
                  stage: 'Steady-state median',
                  feat_extract_ms: steadyHost.feat_extract_ms_colab,
                  select_ms: steadyHost.select_ms_colab,
                  update_ms: steadyHost.update_ms_colab,
                  total_ms:
                    steadyHost.feat_extract_ms_colab +
                    steadyHost.select_ms_colab +
                    steadyHost.update_ms_colab,
                }}
              />
              <p className="mt-2 text-xs leading-relaxed text-slate-400">
                Why this matters: At 12,288 bins (2²⁰ elements), switching adaptively between Arm 0 and Arm 1 saves on average <span className="font-mono-metric text-slate-200">~0.019 ms/chunk</span> in pure kernel execution (<span className="font-mono-metric">3.73 ms / 200 chunks</span>), whereas Colab host-side CPU feature extraction + LinUCB selection costs <span className="font-mono-metric text-rose-300">{steadyHost.total_decision_ms_colab.toFixed(4)} ms/chunk</span> — explaining why all tested adaptive controllers are slower end-to-end than <span className="font-mono-metric">static_1</span>.
              </p>
            </div>

            <div className="mt-4 rounded-xl border border-slate-800 bg-[#111827] p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-200">
                  Per-Chunk Colab Xeon Decision Timings (40 Chunks)
                </span>
                <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={includeWarmupChunk0}
                    onChange={(e) => setIncludeWarmupChunk0(e.target.checked)}
                    className="accent-cyan-400"
                  />
                  Include Chunk 0 cold-start outlier (4.987 ms)
                </label>
              </div>
              <HostOverheadTimelineChart data={hostTimelineRows} />
            </div>
          </>
        )}
      </section>

      {/* D. Conceptual GPU Execution Pipeline */}
      <section>
        <SectionHeader
          title="Conceptual CUDA Execution Pipeline"
          description="Execution flow inside src/cuda/histogram_api.cu and strategy dispatch differences. Architectural illustration only — no profiler traces exist."
          provenance="conceptual_illustration"
        />

        <div className="mt-4 rounded-xl border border-rose-500/25 bg-[#111827] p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <span className="rounded-md border border-rose-500/35 bg-rose-500/10 px-2.5 py-1 text-[11px] font-semibold tracking-wide text-rose-200">
              CONCEPTUAL CUDA EXECUTION PIPELINE — NOT AN NSIGHT PROFILER CAPTURE
            </span>
            <ProvenanceBadge kind="conceptual_illustration" />
          </div>

          <div className="flex flex-col gap-2 lg:flex-row lg:items-stretch lg:justify-between">
            {CONCEPTUAL_PIPELINE_STAGES.map((st, i) => (
              <div key={st.title} className="flex flex-1 items-center gap-1.5">
                <div className="flex h-full w-full flex-col justify-between rounded-lg border border-slate-700/80 bg-slate-900/70 p-3">
                  <div className="font-mono-metric text-[11px] font-semibold text-emerald-300">
                    {st.title}
                  </div>
                  <div className="mt-1.5 text-xs font-medium text-slate-200">{st.detail}</div>
                  <div className="mt-1.5 text-[10px] text-slate-400">{st.note}</div>
                </div>
                {i < CONCEPTUAL_PIPELINE_STAGES.length - 1 && (
                  <ArrowRight className="hidden h-4 w-4 shrink-0 text-emerald-500/70 lg:block" />
                )}
              </div>
            ))}
          </div>

          <div className="mt-4">
            <CaveatBanner
              severity="limitation"
              title="No Nsight or Hardware Counter Telemetry"
              message="The research dataset records CUDA event timings (kernel_ms, e2e_ms), repeats, and correctness flags only. SM occupancy, memory bandwidth (GB/s), GPU utilization %, warp stall percentages, and multi-stream timelines were never measured and are never fabricated here."
            />
          </div>
        </div>
      </section>

      {/* E. Verified GPU Hardware Information */}
      <section className="rounded-xl border border-slate-800 bg-[#111827]/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Server className="h-4 w-4 text-emerald-400" />
            Verified GPU &amp; Launch Configuration Metadata
          </div>
          <ProvenanceBadge kind="measured_gpu" />
        </div>
        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 text-xs">
          <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3">
            <div className="flex items-center gap-1.5 text-slate-400">
              <Cpu className="h-3.5 w-3.5 text-emerald-400" />
              GPU Device
            </div>
            <div className="mt-1 font-mono-metric text-sm font-semibold text-slate-100">
              NVIDIA {hardwareSample?.gpu_name ?? manifest.hardware_metadata.gpu_name}
            </div>
            <div className="mt-0.5 text-[11px] text-slate-400">
              CUDA {(hardwareSample?.cuda_version ?? manifest.hardware_metadata.cuda_version).toFixed(1)} · Driver {hardwareSample?.driver ?? manifest.hardware_metadata.driver}
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3">
            <div className="flex items-center gap-1.5 text-slate-400">
              <HardDrive className="h-3.5 w-3.5 text-cyan-400" />
              CUDA Launch Grid &amp; Dtype
            </div>
            <div className="mt-1 font-mono-metric text-sm font-semibold text-slate-100">
              grid = {hardwareSample?.grid_size ?? 256} × block = {hardwareSample?.block_size ?? manifest.hardware_metadata.block_size}
            </div>
            <div className="mt-0.5 text-[11px] text-slate-400">
              dtype = {hardwareSample?.dtype ?? manifest.hardware_metadata.dtype} · {hardwareSample?.repeats ?? 20} repeats / chunk / arm
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3">
            <div className="text-slate-400">Evaluated Elements &amp; Host CPU</div>
            <div className="mt-1 font-mono-metric text-sm font-semibold text-slate-100">
              N = {formatCount(Number(nElements))} (active filter)
            </div>
            <div className="mt-0.5 text-[11px] text-slate-400">
              Host: {manifest.hardware_metadata.host_cpu_note}
            </div>
          </div>
        </div>
      </section>
    </motion.div>
  );
}
