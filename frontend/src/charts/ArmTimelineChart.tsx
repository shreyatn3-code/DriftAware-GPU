import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export interface ReconstructedChunkPoint {
  chunk_id: number;
  phase: string;
  phase_boundary: boolean;
  collision_prob: number;
  norm_entropy: number;
  max_bin_share: number;
  jsd_prev: number;
  jsd_threshold: number;
  drift_detected: boolean;
  oracle_arm: number;
  oracle_strategy: string;
  rule_based_arm: number;
  rule_based_strategy: string;
  rule_based_switched: boolean;
  driftaware_arm: number;
  driftaware_strategy: string;
  driftaware_switched: boolean;
  driftaware_effective_alpha: number;
  driftaware_decay_applied: boolean;
  driftaware_reward: number;
  kernel_ms_arm0: number;
  kernel_ms_arm1: number;
  kernel_ms_arm2: number;
}

interface ArmTimelineChartProps {
  data: ReconstructedChunkPoint[];
  phaseBoundaries: number[];
  showOracle: boolean;
  showRuleBased: boolean;
  showDriftAware: boolean;
}

const ARM_LABELS: Record<number, string> = {
  0: 'Arm 0: Global Atomic',
  1: 'Arm 1: Shared Hist',
  2: 'Arm 2: Privatized',
};

function DriftAwareDot(props: {
  cx?: number;
  cy?: number;
  payload?: ReconstructedChunkPoint;
}) {
  const { cx, cy, payload } = props;
  if (cx === undefined || cy === undefined || !payload) return null;
  if (payload.drift_detected) {
    return (
      <circle
        cx={cx}
        cy={cy}
        r={5}
        fill="#f43f5e"
        stroke="#0b1120"
        strokeWidth={1.5}
      />
    );
  }
  if (payload.driftaware_switched) {
    return (
      <circle
        cx={cx}
        cy={cy}
        r={3.5}
        fill="#f59e0b"
        stroke="#0b1120"
        strokeWidth={1}
      />
    );
  }
  return <circle cx={cx} cy={cy} r={2} fill="#f59e0b" />;
}

export function ArmTimelineChart({
  data,
  phaseBoundaries,
  showOracle,
  showRuleBased,
  showDriftAware,
}: ArmTimelineChartProps) {
  return (
    <ResponsiveContainer width="100%" height={290}>
      <LineChart
        data={data}
        margin={{ top: 18, right: 16, left: 14, bottom: 8 }}
      >
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis
          dataKey="chunk_id"
          tick={{ fontSize: 10, fill: '#64748b' }}
          label={{
            value: 'Chunk ID (0–39)',
            position: 'insideBottomRight',
            offset: -4,
            fontSize: 10,
            fill: '#64748b',
          }}
        />
        <YAxis
          domain={[-0.25, 2.25]}
          ticks={[0, 1, 2]}
          tickFormatter={(v: number) => ARM_LABELS[v] ?? String(v)}
          tick={{ fontSize: 10, fill: '#94a3b8' }}
          width={120}
        />
        <Tooltip
          contentStyle={{
            background: '#111827',
            border: '1px solid #1e293b',
            borderRadius: 8,
            fontSize: 11,
          }}
          itemStyle={{ color: '#e2e8f0' }}
          labelStyle={{ color: '#38bdf8', fontWeight: 600, fontSize: 11 }}
          labelFormatter={(label: number) => {
            const pt = data.find((d) => d.chunk_id === label);
            return pt
              ? `Chunk ${label} · ${pt.phase}${pt.drift_detected ? ' · DRIFT TRIGGERED' : ''}`
              : `Chunk ${label}`;
          }}
          formatter={(value: number, name: string, item: { payload?: ReconstructedChunkPoint }) => {
            const pt = item?.payload;
            const strat = ARM_LABELS[value] ?? `Arm ${value}`;
            if (name === 'DriftAware Full' && pt) {
              return [
                `${strat} (α=${pt.driftaware_effective_alpha.toFixed(2)}, decay=${pt.driftaware_decay_applied ? 'yes' : 'no'}, ${pt.kernel_ms_arm0 !== undefined ? `chosen k=${[pt.kernel_ms_arm0, pt.kernel_ms_arm1, pt.kernel_ms_arm2][value].toFixed(3)} ms` : ''})`,
                name,
              ];
            }
            return [strat, name];
          }}
        />
        <Legend wrapperStyle={{ fontSize: 11, color: '#94a3b8', paddingTop: 6 }} />

        {phaseBoundaries.map((cid) => (
          <ReferenceLine
            key={`phase-${cid}`}
            x={cid}
            stroke="#6366f1"
            strokeDasharray="4 4"
            strokeWidth={1.25}
            label={{
              value: `Phase @ ${cid}`,
              position: 'top',
              fontSize: 9,
              fill: '#818cf8',
            }}
          />
        ))}

        {showOracle && (
          <Line
            type="stepAfter"
            dataKey="oracle_arm"
            name="Oracle (hindsight)"
            stroke="#38bdf8"
            strokeWidth={2}
            strokeDasharray="6 3"
            dot={false}
          />
        )}
        {showRuleBased && (
          <Line
            type="stepAfter"
            dataKey="rule_based_arm"
            name="Rule-Based (seed-1)"
            stroke="#10b981"
            strokeWidth={2}
            dot={false}
          />
        )}
        {showDriftAware && (
          <Line
            type="stepAfter"
            dataKey="driftaware_arm"
            name="DriftAware Full"
            stroke="#f59e0b"
            strokeWidth={2}
            dot={(dotProps) => <DriftAwareDot {...dotProps} />}
            activeDot={{ r: 5 }}
          />
        )}
      </LineChart>
    </ResponsiveContainer>
  );
}
