import { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import { useJsonBundle } from '../hooks/useJsonBundle';
import { SectionHeader } from '../components/SectionHeader';
import { FilterBar } from '../components/FilterBar';
import { MetricCard } from '../components/MetricCard';
import { CaveatBanner } from '../components/CaveatBanner';
import { EmptyState } from '../components/EmptyState';
import { JsdTimelineChart } from '../charts/JsdTimelineChart';

interface TimingRecord {
  workload: string;
  seed: number;
  chunk_id: number;
  arm: number;
  num_bins: number;
  n_elements: number;
  jsd_prev: number;
  collision_prob: number;
  norm_entropy: number;
  max_bin_share: number;
  kernel_ms_median: number;
  e2e_ms_median: number;
  feat_extract_ms_colab: number;
}

interface RawTimingsBundle {
  schema_version: string;
  provenance: string;
  per_chunk_records: { records: TimingRecord[] };
}

interface TuningParam {
  setting: string;
  jsd_threshold: number;
  jsd_thresholds_by_bins_parsed: Record<string, number>;
  linucb_alpha: number;
  decay_gamma: number;
  rule_bins_cutoff: number;
  rule_coll_cutoff: number;
}

interface ReplayResultsBundle {
  schema_version: string;
  provenance: string;
  seed1_tuning_params: TuningParam[];
  main_results: unknown[];
  preliminary_ablations: unknown[];
  sensitivity: unknown[];
}

const DRIFT_WORKLOADS = [
  'scheduled_dynamic',
  'rotating_dynamic',
  'uniform',
  'moderate_skew',
  'extreme_skew',
] as const;
type DriftWorkload = (typeof DRIFT_WORKLOADS)[number];

const NUM_BINS_OPTIONS = [256, 4096, 8192, 12288];
const PRIMARY_N_ELEMENTS = 1048576; // 2^20 (covers all 4 bin counts)

const PHASE_BREAKS: Record<string, number[]> = {
  scheduled_dynamic: [10, 20, 30],
  rotating_dynamic: [],
  uniform: [],
  moderate_skew: [],
  extreme_skew: [],
};

function getThreshold(tuningParams: TuningParam[], numBins: number): number | null {
  const pooled = tuningParams.find((p) => p.setting === 'pooled_all_bins_at_2p20');
  if (pooled) {
    const val = pooled.jsd_thresholds_by_bins_parsed[String(numBins)];
    if (val !== undefined) return val;
  }
  for (const p of tuningParams) {
    const val = p.jsd_thresholds_by_bins_parsed[String(numBins)];
    if (val !== undefined) return val;
  }
  return null;
}

export function DriftDetectionPage() {
  const [workload, setWorkload] = useState<DriftWorkload>('scheduled_dynamic');
  const [numBins, setNumBins] = useState('12288');
  const [seed, setSeed] = useState('2');

  const rawState = useJsonBundle<RawTimingsBundle>('raw_timings_summary.json');
  const replayState = useJsonBundle<ReplayResultsBundle>('replay_results.json');

  const { jsdPoints, threshold } = useMemo(() => {
    if (rawState.status !== 'ready' || !rawState.data) {
      return { jsdPoints: [], threshold: null };
    }

    const tuningParams =
      replayState.status === 'ready' && replayState.data
        ? replayState.data.seed1_tuning_params
        : [];

    const thr = getThreshold(tuningParams, Number(numBins));

    // Filter explicitly by n_elements = 2^20 so 256-bin records don't combine 2^18, 2^20, and 2^22
    const records = rawState.data.per_chunk_records.records
      .filter(
        (r) =>
          r.workload === workload &&
          r.seed === Number(seed) &&
          r.num_bins === Number(numBins) &&
          r.n_elements === PRIMARY_N_ELEMENTS &&
          r.arm === 0,
      )
      .sort((a, b) => a.chunk_id - b.chunk_id);

    const points = records.map((r) => ({
      chunk_id: r.chunk_id,
      jsd_prev: r.jsd_prev,
      exceeded: thr !== null && r.jsd_prev > thr,
    }));

    return { jsdPoints: points, threshold: thr };
  }, [rawState, replayState, workload, numBins, seed]);

  const { exceededCount, totalChunks, maxJsd, meanJsd } = useMemo(() => {
    if (!jsdPoints.length) return { exceededCount: 0, totalChunks: 0, maxJsd: 0, meanJsd: 0 };
    return {
      exceededCount: jsdPoints.filter((p) => p.exceeded).length,
      totalChunks: jsdPoints.length,
      maxJsd: Math.max(...jsdPoints.map((p) => p.jsd_prev)),
      meanJsd: jsdPoints.reduce((a, b) => a + b.jsd_prev, 0) / jsdPoints.length,
    };
  }, [jsdPoints]);

  const driftEvents = useMemo(() => jsdPoints.filter((p) => p.exceeded), [jsdPoints]);

  const driftCaveat = useMemo(() => {
    if (workload === 'scheduled_dynamic') {
      return {
        severity: 'info' as const,
        title: 'Detection delay = 0 is by construction',
        message:
          'scheduled_dynamic triggers drift at phase transitions [10, 20, 30] across all bin counts. Because JSD is computed between consecutive chunks (chunk t vs. chunk t-1), an abrupt phase transition at chunk N yields detection delay = 0 by construction.',
      };
    }
    if (workload === 'rotating_dynamic') {
      return {
        severity: 'warning' as const,
        title: 'Expected over-triggering on rotating_dynamic (39/40 chunks)',
        message:
          'rotating_dynamic alternates distribution parameters every chunk, causing consecutive-chunk JSD to exceed the seed-1 stationary threshold on 39 of 40 chunks (chunks 1–39). This triggers repeated LinUCB decay/boost resets.',
      };
    }
    return {
      severity: 'info' as const,
      title: 'Stationary workload control check',
      message:
        'Stationary workloads (uniform, moderate_skew, extreme_skew) maintain low consecutive-chunk JSD and produce 0 false-positive drift events against the seed-1 threshold.',
    };
  }, [workload]);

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
          title="Jensen–Shannon Divergence Timeline"
          description="Consecutive-chunk JSD (n_elements = 1,048,576) vs. seed-1 calibrated threshold. Amber markers show chunks exceeding threshold."
          provenance="measured_gpu"
          methodologyNote="jsd_prev from gpu_timings_*.csv (arm 0 representative); bin-specific thresholds from replay_seed1_tuning_params.csv."
        />

        <div className="mt-3">
          <CaveatBanner
            title={driftCaveat.title}
            message={driftCaveat.message}
            severity={driftCaveat.severity}
          />
        </div>

        <div className="mt-4">
          <FilterBar
            controls={[
              {
                id: 'drift-workload',
                label: 'Workload',
                value: workload,
                options: DRIFT_WORKLOADS.map((w) => ({
                  value: w,
                  label: w.replace(/_/g, ' '),
                })),
                onChange: (v) => setWorkload(v as DriftWorkload),
              },
              {
                id: 'drift-bins',
                label: 'Num Bins',
                value: numBins,
                options: NUM_BINS_OPTIONS.map((b) => ({
                  value: String(b),
                  label: `${b.toLocaleString()} bins`,
                })),
                onChange: setNumBins,
              },
              {
                id: 'drift-seed',
                label: 'Seed',
                value: seed,
                options: [
                  { value: '1', label: 'Seed 1 (tuning)' },
                  { value: '2', label: 'Seed 2 (eval)' },
                ],
                onChange: setSeed,
              },
            ]}
          />
        </div>

        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <MetricCard
            label="Drift Events"
            value={`${exceededCount} / ${totalChunks}`}
            sublabel="Chunks with JSD > threshold"
            provenance="measured_gpu"
            accent={exceededCount > 0 ? 'amber' : 'emerald'}
          />
          <MetricCard
            label="Max JSD"
            value={jsdPoints.length > 0 ? maxJsd.toFixed(5) : '—'}
            sublabel="Peak divergence observed"
            provenance="measured_gpu"
          />
          <MetricCard
            label="Mean JSD"
            value={jsdPoints.length > 0 ? meanJsd.toFixed(5) : '—'}
            sublabel="Average per-chunk JSD"
            provenance="measured_gpu"
          />
          <MetricCard
            label="Seed-1 Threshold"
            value={threshold !== null ? threshold.toFixed(5) : '—'}
            sublabel={`Calibrated for ${Number(numBins).toLocaleString()} bins`}
            provenance="replay_derived"
            accent="blue"
          />
        </div>

        <div className="mt-4 rounded-xl border border-slate-800 bg-[#111827] p-4">
          {rawState.status === 'loading' && (
            <EmptyState
              title="Loading JSD data"
              description="Fetching GPU benchmark records…"
              badgeText="Loading…"
            />
          )}
          {rawState.status === 'error' && (
            <EmptyState
              title="Failed to load timing data"
              description={rawState.error ?? 'Unknown error.'}
              badgeText="Error"
            />
          )}
          {rawState.status === 'ready' && jsdPoints.length > 0 && (
            <JsdTimelineChart
              data={jsdPoints}
              threshold={threshold}
              thresholdLabel={
                threshold !== null
                  ? `Seed-1 threshold (${threshold.toFixed(4)})`
                  : undefined
              }
              phaseBreaks={PHASE_BREAKS[workload] ?? []}
              workload={workload}
            />
          )}
          {rawState.status === 'ready' && jsdPoints.length === 0 && (
            <EmptyState
              title="No data for this filter combination"
              description="Try a different workload, seed, or bin count."
              badgeText="No data"
            />
          )}
        </div>

        <div className="mt-2 flex flex-wrap gap-5 text-[11px] text-slate-500">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-cyan-400" />
            JSD below threshold
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-400" />
            Drift event (JSD &gt; threshold)
          </span>
          {(PHASE_BREAKS[workload]?.length ?? 0) > 0 && (
            <span className="flex items-center gap-1.5">
              <svg width="16" height="8" className="inline">
                <line x1="0" y1="4" x2="16" y2="4" stroke="#6366f1" strokeDasharray="4 2" strokeWidth="1.5" />
              </svg>
              Phase boundary (indigo dashed)
            </span>
          )}
          <span className="flex items-center gap-1.5">
            <svg width="16" height="8" className="inline">
              <line x1="0" y1="4" x2="16" y2="4" stroke="#f43f5e" strokeDasharray="6 2" strokeWidth="1.5" />
            </svg>
            Detection threshold (seed-1)
          </span>
        </div>
      </section>

      {jsdPoints.length > 0 && (
        <section>
          <SectionHeader
            title="Drift Events Table"
            description={
              driftEvents.length > 0
                ? `${driftEvents.length} chunk(s) exceeded the seed-1 detection threshold.`
                : 'No drift events detected for the selected filters.'
            }
            provenance="measured_gpu"
          />

          {driftEvents.length > 0 ? (
            <div className="mt-3 overflow-x-auto rounded-xl border border-slate-800 bg-[#111827]">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="px-4 py-2.5 font-medium">Chunk ID</th>
                    <th className="px-4 py-2.5 font-medium">JSD (measured)</th>
                    <th className="px-4 py-2.5 font-medium">Threshold (seed-1)</th>
                    <th className="px-4 py-2.5 font-medium">Excess</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {driftEvents.map((evt) => (
                    <tr key={evt.chunk_id} className="transition-colors hover:bg-slate-800/30">
                      <td className="px-4 py-2 font-mono-metric text-slate-200">{evt.chunk_id}</td>
                      <td className="px-4 py-2 font-mono-metric text-amber-300">
                        {evt.jsd_prev.toFixed(6)}
                      </td>
                      <td className="px-4 py-2 font-mono-metric text-slate-400">
                        {threshold !== null ? threshold.toFixed(6) : '—'}
                      </td>
                      <td className="px-4 py-2 font-mono-metric text-rose-400">
                        {threshold !== null
                          ? `+${(evt.jsd_prev - threshold).toFixed(6)}`
                          : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="mt-3 rounded-xl border border-slate-800 bg-[#111827] px-6 py-8 text-center text-xs text-slate-400">
              No chunks exceeded the threshold for{' '}
              <span className="font-mono-metric text-slate-300">{workload}</span> ·{' '}
              <span className="font-mono-metric text-slate-300">
                {Number(numBins).toLocaleString()} bins
              </span>{' '}
              · seed {seed}.
            </div>
          )}
        </section>
      )}
    </motion.div>
  );
}
