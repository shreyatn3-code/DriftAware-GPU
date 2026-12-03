import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Legend,
} from 'recharts';

interface JsdPoint {
  chunk_id: number;
  jsd_prev: number;
  exceeded: boolean;
}

interface JsdTimelineChartProps {
  data: JsdPoint[];
  threshold: number | null;
  thresholdLabel?: string;
  phaseBreaks?: number[];   // chunk IDs at which a phase boundary occurs
  workload: string;
}

// Custom dot to colour exceeded points amber
function JsdDot(props: { cx?: number; cy?: number; payload?: JsdPoint }) {
  const { cx = 0, cy = 0, payload } = props;
  if (!payload) return null;
  const color = payload.exceeded ? '#f59e0b' : '#38bdf8';
  return <circle cx={cx} cy={cy} r={3} fill={color} stroke="none" />;
}

export function JsdTimelineChart({
  data,
  threshold,
  thresholdLabel,
  phaseBreaks = [],
  workload,
}: JsdTimelineChartProps) {
  const maxY = Math.max(
    threshold ?? 0,
    ...data.map((d) => d.jsd_prev),
    0.01,
  );

  return (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart
        data={data}
        margin={{ top: 8, right: 16, left: 0, bottom: 4 }}
      >
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis
          dataKey="chunk_id"
          tick={{ fontSize: 10, fill: '#64748b' }}
          label={{
            value: 'Chunk ID',
            position: 'insideBottomRight',
            offset: -4,
            fontSize: 10,
            fill: '#64748b',
          }}
        />
        <YAxis
          domain={[0, Math.ceil(maxY * 1.15 * 1000) / 1000]}
          tick={{ fontSize: 10, fill: '#64748b' }}
          tickFormatter={(v: number) => v.toFixed(3)}
          width={48}
          label={{
            value: 'JSD',
            angle: -90,
            position: 'insideLeft',
            fontSize: 10,
            fill: '#64748b',
            offset: 8,
          }}
        />
        <Tooltip
          contentStyle={{ background: '#111827', border: '1px solid #1e293b', borderRadius: 6, fontSize: 11 }}
          itemStyle={{ color: '#e2e8f0' }}
          labelStyle={{ color: '#94a3b8', fontSize: 10 }}
          labelFormatter={(label: number) => `Chunk ${label}`}
          formatter={(value: number) => [value.toFixed(5), 'JSD (prev chunk)']}
        />
        <Legend wrapperStyle={{ fontSize: 11, color: '#94a3b8', paddingTop: 4 }} />

        {/* Phase boundary lines */}
        {phaseBreaks.map((chunkId) => (
          <ReferenceLine
            key={`phase-${chunkId}`}
            x={chunkId}
            stroke="#6366f1"
            strokeDasharray="4 4"
            strokeWidth={1}
            label={{ value: `Ph. ${chunkId}`, position: 'top', fontSize: 9, fill: '#6366f1' }}
          />
        ))}

        {/* Seed-1 tuned threshold */}
        {threshold !== null && (
          <ReferenceLine
            y={threshold}
            stroke="#f43f5e"
            strokeDasharray="6 3"
            strokeWidth={1.5}
            label={{
              value: thresholdLabel ?? `Threshold ${threshold.toFixed(3)}`,
              position: 'insideTopRight',
              fontSize: 9,
              fill: '#f43f5e',
            }}
          />
        )}

        <Line
          type="monotone"
          dataKey="jsd_prev"
          name={`JSD — ${workload}`}
          stroke="#38bdf8"
          strokeWidth={1.5}
          dot={(dotProps) => <JsdDot {...dotProps} />}
          activeDot={{ r: 5 }}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
