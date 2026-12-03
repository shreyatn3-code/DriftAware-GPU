import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Legend,
} from 'recharts';

interface FeaturePoint {
  chunk_id: number;
  collision_prob: number;
  norm_entropy: number;
  max_bin_share: number;
}

interface FeatureTrajectoryChartProps {
  data: FeaturePoint[];
  title?: string;
}

export function FeatureTrajectoryChart({ data, title }: FeatureTrajectoryChartProps) {
  return (
    <div>
      {title && (
        <p className="mb-2 text-xs font-medium text-slate-400">{title}</p>
      )}
      <ResponsiveContainer width="100%" height={220}>
        <LineChart
          data={data}
          margin={{ top: 4, right: 8, left: 0, bottom: 4 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
          <XAxis
            dataKey="chunk_id"
            tick={{ fontSize: 10, fill: '#64748b' }}
            label={{ value: 'Chunk', position: 'insideBottomRight', offset: -4, fontSize: 10, fill: '#64748b' }}
          />
          <YAxis
            domain={[0, 1]}
            tick={{ fontSize: 10, fill: '#64748b' }}
            tickFormatter={(v: number) => v.toFixed(2)}
            width={42}
          />
          <Tooltip
            contentStyle={{ background: '#111827', border: '1px solid #1e293b', borderRadius: 6, fontSize: 11 }}
            itemStyle={{ color: '#e2e8f0' }}
            labelStyle={{ color: '#94a3b8', fontSize: 10 }}
            labelFormatter={(label: number) => `Chunk ${label}`}
            formatter={(value: number, name: string) => [value.toFixed(4), name]}
          />
          <Legend wrapperStyle={{ fontSize: 11, color: '#94a3b8', paddingTop: 4 }} />
          <Line
            type="monotone"
            dataKey="norm_entropy"
            name="Norm. Entropy"
            stroke="#38bdf8"
            dot={false}
            strokeWidth={1.5}
          />
          <Line
            type="monotone"
            dataKey="collision_prob"
            name="Collision Prob."
            stroke="#f59e0b"
            dot={false}
            strokeWidth={1.5}
          />
          <Line
            type="monotone"
            dataKey="max_bin_share"
            name="Max Bin Share"
            stroke="#a78bfa"
            dot={false}
            strokeWidth={1.5}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
