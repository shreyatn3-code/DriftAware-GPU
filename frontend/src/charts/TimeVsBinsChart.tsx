import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export interface BinSweepPoint {
  num_bins: number;
  label: string;
  arm0_ms: number | null;
  arm1_ms: number | null;
  arm2_ms: number | null;
  arm0_iqr?: number | null;
  arm1_iqr?: number | null;
  arm2_iqr?: number | null;
}

interface TimeVsBinsChartProps {
  data: BinSweepPoint[];
  yLabel: string;
  logScale?: boolean;
  hasIqr?: boolean;
}

export function TimeVsBinsChart({
  data,
  yLabel,
  logScale = false,
  hasIqr = true,
}: TimeVsBinsChartProps) {
  return (
    <ResponsiveContainer width="100%" height={265}>
      <LineChart data={data} margin={{ top: 10, right: 16, left: 6, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis
          dataKey="label"
          tick={{ fontSize: 10, fill: '#94a3b8' }}
          label={{
            value: 'Histogram Bins (num_bins)',
            position: 'insideBottom',
            offset: -2,
            fontSize: 10,
            fill: '#64748b',
          }}
          height={38}
        />
        <YAxis
          scale={logScale ? 'log' : 'auto'}
          domain={logScale ? ['auto', 'auto'] : [0, 'auto']}
          tick={{ fontSize: 10, fill: '#64748b' }}
          tickFormatter={(v: number) => v.toFixed(v < 0.1 ? 3 : 2)}
          width={56}
          label={{
            value: yLabel,
            angle: -90,
            position: 'insideLeft',
            fontSize: 10,
            fill: '#64748b',
            offset: 6,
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
          labelStyle={{ color: '#34d399', fontWeight: 600, fontSize: 11 }}
          labelFormatter={(label: string) => `${label} bins · Measured Tesla T4`}
          formatter={(value: number, name: string, item: { payload?: BinSweepPoint }) => {
            const p = item?.payload;
            let iqrStr = '';
            if (hasIqr && p) {
              const iqr =
                name.startsWith('Arm 0')
                  ? p.arm0_iqr
                  : name.startsWith('Arm 1')
                    ? p.arm1_iqr
                    : p.arm2_iqr;
              if (typeof iqr === 'number' && Number.isFinite(iqr)) {
                iqrStr = ` (repeat IQR ${iqr.toFixed(4)} ms)`;
              }
            }
            return [`${value.toFixed(4)} ms${iqrStr}`, name];
          }}
        />
        <Legend wrapperStyle={{ fontSize: 11, color: '#94a3b8', paddingTop: 4 }} />
        <Line
          type="monotone"
          dataKey="arm0_ms"
          name="Arm 0: global_atomic"
          stroke="#f59e0b"
          strokeWidth={2}
          dot={{ r: 3.5 }}
        />
        <Line
          type="monotone"
          dataKey="arm1_ms"
          name="Arm 1: shared_histogram"
          stroke="#10b981"
          strokeWidth={2}
          dot={{ r: 3.5 }}
        />
        <Line
          type="monotone"
          dataKey="arm2_ms"
          name="Arm 2: privatized_histogram"
          stroke="#38bdf8"
          strokeWidth={2}
          dot={{ r: 3.5 }}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
