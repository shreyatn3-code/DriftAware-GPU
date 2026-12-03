import { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import { useJsonBundle } from '../hooks/useJsonBundle';
import { SectionHeader } from '../components/SectionHeader';
import { FilterBar } from '../components/FilterBar';
import { MetricCard } from '../components/MetricCard';
import { CaveatBanner } from '../components/CaveatBanner';
import { EmptyState } from '../components/EmptyState';
import { HistogramCompareChart } from '../charts/HistogramCompareChart';
import { FeatureTrajectoryChart } from '../charts/FeatureTrajectoryChart';

interface ChunkHistogram {
  chunk_id: number;
  counts_256: number[];
  counts_64: number[];
  n_rows: number;
}

interface WorkloadHistograms {
  chunks: ChunkHistogram[];
  num_bins_native: number;
  total_rows: number;
}

interface HistogramsBundle {
  schema_version: string;
  provenance: string;
  histograms: Record<string, WorkloadHistograms>;
  dataset_validation: unknown[];
  chunk_validation: unknown[];
  row_counts: Record<string, number>;
  source_files: string[];
}

interface TimingRecord {
  workload: string;
  seed: number;
  chunk_id: number;
  arm: number;
  num_bins: number;
  n_elements: number;
  collision_prob: number;
  norm_entropy: number;
  max_bin_share: number;
  jsd_prev: number;
  kernel_ms_median: number;
  e2e_ms_median: number;
  feat_extract_ms_colab: number;
}

interface RawTimingsBundle {
  schema_version: string;
  provenance: string;
  per_chunk_records: { records: TimingRecord[] };
}

const HIST_WORKLOADS = ['uniform', 'moderate_skew', 'extreme_skew', 'dynamic_skew'] as const;
type HistWorkload = (typeof HIST_WORKLOADS)[number];

const TRAJ_WORKLOADS = [
  'scheduled_dynamic',
  'rotating_dynamic',
  'uniform',
  'moderate_skew',
  'extreme_skew',
] as const;
type TrajWorkload = (typeof TRAJ_WORKLOADS)[number];

const NUM_BINS_OPTIONS = [256, 4096, 8192, 12288];
const PRIMARY_N_ELEMENTS = 1048576; // 2^20 (covers all 4 bin counts)

export function WorkloadMonitorPage() {
  // Phase-2 histogram controls (10 chunks: 0..9)
  const [histWorkload, setHistWorkload] = useState<HistWorkload>('dynamic_skew');
  const [histChunk, setHistChunk] = useState(5);

  // GPU benchmark feature trajectory controls (40 chunks: 0..39 at 2^20 elements)
  const [trajWorkload, setTrajWorkload] = useState<TrajWorkload>('scheduled_dynamic');
  const [trajSeed, setTrajSeed] = useState('2');
  const [trajNumBins, setTrajNumBins] = useState('12288');
  const [trajChunk, setTrajChunk] = useState(10);

  const histState = useJsonBundle<HistogramsBundle>('histograms_phase2.json');
  const rawState = useJsonBundle<RawTimingsBundle>('raw_timings_summary.json');

  const { baselineCounts, currentCounts, histChunkCount } = useMemo(() => {
    if (histState.status !== 'ready' || !histState.data) {
      return { baselineCounts: [], currentCounts: [], histChunkCount: 10 };
    }
    const wl = histState.data.histograms[histWorkload];
    if (!wl) return { baselineCounts: [], currentCounts: [], histChunkCount: 10 };
    const baseline = wl.chunks.find((c) => c.chunk_id === 0);
    const clampedIdx = Math.min(histChunk, Math.max(wl.chunks.length - 1, 0));
    const current = wl.chunks.find((c) => c.chunk_id === clampedIdx) ?? wl.chunks[wl.chunks.length - 1];
    return {
      baselineCounts: baseline?.counts_64 ?? [],
      currentCounts: current?.counts_64 ?? [],
      histChunkCount: wl.chunks.length,
    };
  }, [histState, histWorkload, histChunk]);

  const featurePoints = useMemo(() => {
    if (rawState.status !== 'ready' || !rawState.data) return [];
    // Filter explicitly by n_elements = 2^20 so 256-bin records don't mix 2^18, 2^20, and 2^22
    return rawState.data.per_chunk_records.records
      .filter(
        (r) =>
          r.workload === trajWorkload &&
          r.seed === Number(trajSeed) &&
          r.num_bins === Number(trajNumBins) &&
          r.n_elements === PRIMARY_N_ELEMENTS &&
          r.arm === 0,
      )
      .sort((a, b) => a.chunk_id - b.chunk_id)
      .map((r) => ({
        chunk_id: r.chunk_id,
        collision_prob: r.collision_prob,
        norm_entropy: r.norm_entropy,
        max_bin_share: r.max_bin_share,
      }));
  }, [rawState, trajWorkload, trajSeed, trajNumBins]);

  const selectedTrajChunk = Math.min(trajChunk, Math.max(featurePoints.length - 1, 0));
  const currentMetrics = useMemo(() => {
    if (!featurePoints.length) return null;
    return featurePoints.find((p) => p.chunk_id === selectedTrajChunk) ?? featurePoints[0];
  }, [featurePoints, selectedTrajChunk]);

  const activeHistChunk = Math.min(histChunk, Math.max(histChunkCount - 1, 1));

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-8"
    >
      <section>
        <SectionHeader
          title="Workload Histogram Monitor"
          description="Baseline (chunk 0) vs. selected chunk across Phase-2 exploratory CSV datasets (10 chunks × 10,000 rows)"
          provenance="derived_metric"
          methodologyNote="256-bin Phase-2 CSV histograms downsampled into 64 display buckets from datasets/{pattern}/{pattern}.csv."
        />

        <div className="mt-3">
          <CaveatBanner
            title="Phase-2 datasets are separate from GPU benchmark workloads"
            message={`Phase-2 datasets (${HIST_WORKLOADS.join(', ')}) are input-distribution CSVs used for exploratory histogram visualization. GPU benchmark workloads (scheduled_dynamic, rotating_dynamic, etc.) were executed on Tesla T4 and are shown in Feature Trajectories below.`}
            severity="info"
          />
        </div>

        <div className="mt-4">
          <FilterBar
            controls={[
              {
                id: 'hist-workload',
                label: 'Dataset Pattern',
                value: histWorkload,
                options: HIST_WORKLOADS.map((w) => ({ value: w, label: w.replace(/_/g, ' ') })),
                onChange: (v) => setHistWorkload(v as HistWorkload),
              },
            ]}
            rightSlot={
              <div className="flex items-center gap-2">
                <span className="text-xs text-slate-400">Compare Chunk:</span>
                <input
                  type="range"
                  aria-label="Phase-2 histogram chunk"
                  min={1}
                  max={Math.max(histChunkCount - 1, 1)}
                  value={activeHistChunk}
                  onChange={(e) => setHistChunk(Number(e.target.value))}
                  className="w-32 accent-cyan-400"
                />
                <span className="w-5 text-right font-mono-metric text-xs text-cyan-300">
                  {activeHistChunk}
                </span>
              </div>
            }
          />
        </div>

        <div className="mt-4 rounded-xl border border-slate-800 bg-[#111827] p-4">
          {histState.status === 'loading' && (
            <EmptyState
              title="Loading histogram data"
              description="Fetching Phase-2 dataset histograms…"
              badgeText="Loading…"
            />
          )}
          {histState.status === 'error' && (
            <EmptyState
              title="Failed to load histograms"
              description={histState.error ?? 'Unknown error.'}
              badgeText="Error"
            />
          )}
          {histState.status === 'ready' && baselineCounts.length > 0 && (
            <HistogramCompareChart
              baselineCounts={baselineCounts}
              currentCounts={currentCounts}
              workload={histWorkload}
              baselineChunk={0}
              currentChunk={activeHistChunk}
            />
          )}
          {histState.status === 'ready' && baselineCounts.length === 0 && (
            <EmptyState
              title={`No histogram data for "${histWorkload}"`}
              description="This workload is not present in the Phase-2 dataset."
              badgeText="No data"
            />
          )}
        </div>
      </section>

      <section>
        <SectionHeader
          title="GPU Benchmark Feature Trajectories"
          description="Per-chunk distributional features recorded during Tesla T4 runs (40 chunks, n_elements = 1,048,576)"
          provenance="measured_gpu"
          methodologyNote="Norm. Entropy, Collision Prob., and Max Bin Share from gpu_timings_*.csv (n_elements = 2^20; arm 0 representative as context features are identical across arms)."
        />

        <div className="mt-4">
          <FilterBar
            controls={[
              {
                id: 'traj-workload',
                label: 'Workload',
                value: trajWorkload,
                options: TRAJ_WORKLOADS.map((w) => ({ value: w, label: w.replace(/_/g, ' ') })),
                onChange: (v) => setTrajWorkload(v as TrajWorkload),
              },
              {
                id: 'traj-seed',
                label: 'Seed',
                value: trajSeed,
                options: [
                  { value: '1', label: 'Seed 1 (tuning)' },
                  { value: '2', label: 'Seed 2 (eval)' },
                ],
                onChange: setTrajSeed,
              },
              {
                id: 'traj-bins',
                label: 'Num Bins',
                value: trajNumBins,
                options: NUM_BINS_OPTIONS.map((b) => ({
                  value: String(b),
                  label: `${b.toLocaleString()} bins`,
                })),
                onChange: setTrajNumBins,
              },
            ]}
            rightSlot={
              <div className="flex items-center gap-2">
                <span className="text-xs text-slate-400">Inspect Chunk:</span>
                <input
                  type="range"
                  aria-label="Inspect GPU chunk metrics"
                  min={0}
                  max={Math.max(featurePoints.length - 1, 0)}
                  value={selectedTrajChunk}
                  onChange={(e) => setTrajChunk(Number(e.target.value))}
                  className="w-28 accent-cyan-400"
                />
                <span className="w-6 text-right font-mono-metric text-xs text-cyan-300">
                  {selectedTrajChunk}
                </span>
              </div>
            }
          />
        </div>

        {currentMetrics && (
          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
            <MetricCard
              label={`Norm. Entropy (Chunk ${currentMetrics.chunk_id})`}
              value={currentMetrics.norm_entropy.toFixed(4)}
              sublabel="Shannon entropy / log₂(bins)"
              provenance="measured_gpu"
              accent="cyan"
            />
            <MetricCard
              label={`Collision Prob. (Chunk ${currentMetrics.chunk_id})`}
              value={currentMetrics.collision_prob.toFixed(4)}
              sublabel="Σ pᵢ² (expected bin collision)"
              provenance="measured_gpu"
              accent="amber"
            />
            <MetricCard
              label={`Max Bin Share (Chunk ${currentMetrics.chunk_id})`}
              value={currentMetrics.max_bin_share.toFixed(4)}
              sublabel="Fraction in heaviest bin"
              provenance="measured_gpu"
              accent="blue"
            />
          </div>
        )}

        <div className="mt-4 rounded-xl border border-slate-800 bg-[#111827] p-4">
          {rawState.status === 'loading' && (
            <EmptyState
              title="Loading timing records"
              description="Fetching GPU benchmark data…"
              badgeText="Loading…"
            />
          )}
          {rawState.status === 'error' && (
            <EmptyState
              title="Failed to load timing records"
              description={rawState.error ?? 'Unknown error.'}
              badgeText="Error"
            />
          )}
          {rawState.status === 'ready' && featurePoints.length > 0 && (
            <FeatureTrajectoryChart
              data={featurePoints}
              title={`${trajWorkload.replace(/_/g, ' ')} · seed ${trajSeed} · ${Number(trajNumBins).toLocaleString()} bins · 2²⁰ elements`}
            />
          )}
          {rawState.status === 'ready' && featurePoints.length === 0 && (
            <EmptyState
              title="No data for this combination"
              description="Try a different workload, seed, or bin count."
              badgeText="No data"
            />
          )}
        </div>
      </section>
    </motion.div>
  );
}
