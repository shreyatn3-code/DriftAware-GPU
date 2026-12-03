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

export interface GpuArmChunkPoint {
  chunk_id: number;
  arm0_ms: number | null;
  arm1_ms: number | null;
  arm2_ms: number | null;
  arm0_iqr_ms?: number | null;
  arm1_iqr_ms?: number | null;
  arm2_iqr_ms?: number | null;
}

interface KernelTimelineChartProps {
  data: GpuArmChunkPoint[];
  metricLabel: string;
  showIqrInTooltip?: boolean;
}

export function KernelTimelineChart({
  data,
  metricLabel,
  showIqrInTooltip = true,
}: KernelTimelineChartProps) {
  return (
    <ResponsiveContainer width="100%" height={265}>
      <LineChart
        data={data}
        margin={{ top: 8, right: 16, left: 4, bottom: 8 }}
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
          tick={{ fontSize: 10, fill: '#64748b' }}
          tickFormatter={(v: number) => v.toFixed(2)}
          width={52}
          label={{
            value: metricLabel,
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
          labelFormatter={(label: number) => `Chunk ${label} · Measured Tesla T4`}
          formatter={(value: number, name: string, item: { payload?: GpuArmChunkPoint }) => {
            const pt = item?.payload;
            let iqrText = '';
            if (showIqrInTooltip && pt) {
              const iqr =
                name.startsWith('Arm 0')
                  ? pt.arm0_iqr_ms
                  : name.startsWith('Arm 1')
                    ? pt.arm1_iqr_ms
                    : pt.arm2_iqr_ms;
              if (typeof iqr === 'number' && Number.isFinite(iqr)) {
                iqrText = ` (IQR ${iqr.toFixed(4)} ms)`;
              }
            }
            return [`${value.toFixed(4)} ms${iqrText}`, name];
          }}
        />
        <Legend wrapperStyle={{ fontSize: 11, color: '#94a3b8', paddingTop: 4 }} />
        <Line
          type="monotone"
          dataKey="arm0_ms"
          name="Arm 0: global_atomic"
          stroke="#f59e0b"
          strokeWidth={1.75}
          dot={false}
          connectNulls={false}
        />
        <Line
          type="monotone"
          dataKey="arm1_ms"
          name="Arm 1: shared_histogram"
          stroke="#10b981"
          strokeWidth={1.75}
          dot={false}
          connectNulls={false}
        />
        <Line
          type="monotone"
          dataKey="arm2_ms"
          name="Arm 2: privatized_histogram"
          stroke="#38bdf8"
          strokeWidth={1.75}
          dot={false}
          connectNulls={false}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
