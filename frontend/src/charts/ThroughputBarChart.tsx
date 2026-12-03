import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export interface ThroughputArmRow {
  arm: number;
  label: string;
  throughput_melem_s: number;
  median_ms: number;
}

const ARM_COLORS: Record<number, string> = {
  0: '#f59e0b',
  1: '#10b981',
  2: '#38bdf8',
};

export function ThroughputBarChart({
  data,
  yLabel,
}: {
  data: ThroughputArmRow[];
  yLabel: string;
}) {
  return (
    <ResponsiveContainer width="100%" height={235}>
      <BarChart data={data} margin={{ top: 10, right: 16, left: 8, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis dataKey="label" tick={{ fontSize: 10, fill: '#94a3b8' }} interval={0} />
        <YAxis
          tick={{ fontSize: 10, fill: '#64748b' }}
          width={62}
          label={{
            value: yLabel,
            angle: -90,
            position: 'insideLeft',
            fontSize: 10,
            fill: '#64748b',
            offset: 4,
          }}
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
          formatter={(value: number, _name: string, item: { payload?: ThroughputArmRow }) => {
            const p = item?.payload;
            return [
              `${value.toFixed(1)} M elem/s (from ${p ? p.median_ms.toFixed(4) : '—'} ms)`,
              'Effective Throughput',
            ];
          }}
        />
        <Bar dataKey="throughput_melem_s" name="Throughput (M elem/s)" radius={[4, 4, 0, 0]}>
          {data.map((row) => (
            <Cell
              key={row.arm}
              fill={ARM_COLORS[row.arm] ?? '#38bdf8'}
              fillOpacity={0.85}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
