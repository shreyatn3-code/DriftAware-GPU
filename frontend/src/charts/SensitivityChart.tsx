import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export interface OrderSensitivityRow {
  ordering: string;
  label: string;
  sample_once_regret: number;
  rule_based_regret: number;
  driftaware_regret: number;
  sample_once_time: number;
  rule_based_time: number;
  driftaware_time: number;
}

export function SensitivityChart({
  data,
  metricMode,
}: {
  data: OrderSensitivityRow[];
  metricMode: 'regret' | 'time';
}) {
  const isRegret = metricMode === 'regret';
  return (
    <ResponsiveContainer width="100%" height={295}>
      <BarChart data={data} margin={{ top: 12, right: 16, left: 6, bottom: 26 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis
          dataKey="label"
          tick={{ fontSize: 10, fill: '#94a3b8' }}
          interval={0}
          angle={-15}
          textAnchor="end"
          height={54}
        />
        <YAxis
          tick={{ fontSize: 10, fill: '#64748b' }}
          width={58}
          label={{
            value: isRegret ? 'Regret vs Best Fixed (ms)' : 'Cumulative Time (ms)',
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
          formatter={(value: number, name: string) => [
            `${isRegret && value > 0 ? '+' : ''}${value.toFixed(3)} ms`,
            name,
          ]}
        />
        <Legend wrapperStyle={{ fontSize: 11, color: '#94a3b8', paddingTop: 4 }} />
        {isRegret && <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="4 3" />}
        <Bar
          dataKey={isRegret ? 'sample_once_regret' : 'sample_once_time'}
          name="sample_once (k=3)"
          fill="#f43f5e"
          fillOpacity={0.85}
          radius={[3, 3, 0, 0]}
        />
        <Bar
          dataKey={isRegret ? 'driftaware_regret' : 'driftaware_time'}
          name="driftaware_full_curr"
          fill="#f59e0b"
          fillOpacity={0.85}
          radius={[3, 3, 0, 0]}
        />
        <Bar
          dataKey={isRegret ? 'rule_based_regret' : 'rule_based_time'}
          name="rule_based"
          fill="#10b981"
          fillOpacity={0.85}
          radius={[3, 3, 0, 0]}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}
