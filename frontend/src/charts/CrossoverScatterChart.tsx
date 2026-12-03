import {
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export interface CrossoverPoint {
  chunk_id: number;
  workload: string;
  num_bins: number;
  x_val: number;
  diff_ms: number;
  arm_left_ms: number;
  arm_right_ms: number;
}

interface CrossoverScatterChartProps {
  data: CrossoverPoint[];
  xLabel: string;
  pairLabel: string;
  leftName: string;
  rightName: string;
}

export function CrossoverScatterChart({
  data,
  xLabel,
  pairLabel,
  leftName,
  rightName,
}: CrossoverScatterChartProps) {
  return (
    <ResponsiveContainer width="100%" height={280}>
      <ScatterChart margin={{ top: 12, right: 20, left: 10, bottom: 16 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis
          type="number"
          dataKey="x_val"
          name={xLabel}
          tick={{ fontSize: 10, fill: '#64748b' }}
          tickFormatter={(v: number) => (v < 0.01 ? v.toExponential(1) : v.toFixed(3))}
          label={{
            value: xLabel,
            position: 'insideBottom',
            offset: -6,
            fontSize: 10,
            fill: '#64748b',
          }}
        />
        <YAxis
          type="number"
          dataKey="diff_ms"
          name={pairLabel}
          tick={{ fontSize: 10, fill: '#64748b' }}
          tickFormatter={(v: number) => v.toFixed(3)}
          width={58}
          label={{
            value: `${pairLabel} (ms)`,
            angle: -90,
            position: 'insideLeft',
            fontSize: 10,
            fill: '#64748b',
            offset: 4,
          }}
        />
        <Tooltip
          cursor={{ strokeDasharray: '3 3', stroke: '#475569' }}
          contentStyle={{
            background: '#111827',
            border: '1px solid #1e293b',
            borderRadius: 8,
            fontSize: 11,
          }}
          itemStyle={{ color: '#e2e8f0' }}
          labelStyle={{ color: '#38bdf8', fontWeight: 600, fontSize: 11 }}
          formatter={(_val: number, _name: string, item: { payload?: CrossoverPoint }) => {
            const p = item?.payload;
            if (!p) return ['', ''];
            const winner =
              p.diff_ms > 0 ? `${rightName} faster` : p.diff_ms < 0 ? `${leftName} faster` : 'Tied';
            return [
              `${p.diff_ms >= 0 ? '+' : ''}${p.diff_ms.toFixed(4)} ms (${winner}) · ${p.workload} ch.${p.chunk_id} @ ${p.num_bins.toLocaleString()} bins · x=${p.x_val.toFixed(5)}`,
              pairLabel,
            ];
          }}
        />
        <ReferenceLine
          y={0}
          stroke="#94a3b8"
          strokeDasharray="5 3"
          label={{
            value: 'Equal time (0 ms)',
            position: 'insideTopRight',
            fontSize: 9,
            fill: '#94a3b8',
          }}
        />
        <Scatter name={pairLabel} data={data}>
          {data.map((entry, idx) => (
            <Cell
              key={`${entry.workload}-${entry.num_bins}-${entry.chunk_id}-${idx}`}
              fill={entry.diff_ms > 0 ? '#f59e0b' : '#10b981'}
              fillOpacity={0.82}
            />
          ))}
        </Scatter>
      </ScatterChart>
    </ResponsiveContainer>
  );
}
