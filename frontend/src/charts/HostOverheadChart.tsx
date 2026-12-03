import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export interface HostOverheadSummaryBar {
  stage: string;
  feat_extract_ms: number;
  select_ms: number;
  update_ms: number;
  total_ms: number;
}

export interface HostOverheadChunkRecord {
  chunk_id: number;
  feat_extract_ms_colab: number;
  select_ms_colab: number;
  update_ms_colab: number;
  total_decision_ms_colab: number;
}

export function HostOverheadStackedChart({
  row,
}: {
  row: HostOverheadSummaryBar;
}) {
  return (
    <ResponsiveContainer width="100%" height={140}>
      <BarChart
        data={[row]}
        layout="vertical"
        margin={{ top: 8, right: 24, left: 16, bottom: 8 }}
      >
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
        <XAxis
          type="number"
          tick={{ fontSize: 10, fill: '#64748b' }}
          tickFormatter={(v: number) => `${v.toFixed(2)} ms`}
        />
        <YAxis
          type="category"
          dataKey="stage"
          tick={{ fontSize: 10, fill: '#94a3b8' }}
          width={145}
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
            `${value.toFixed(4)} ms (${((value / row.total_ms) * 100).toFixed(1)}%)`,
            name,
          ]}
        />
        <Legend wrapperStyle={{ fontSize: 11, color: '#94a3b8', paddingTop: 4 }} />
        <Bar
          dataKey="feat_extract_ms"
          name="Feature Extraction"
          stackId="cpu"
          fill="#38bdf8"
          radius={[4, 0, 0, 4]}
        />
        <Bar
          dataKey="select_ms"
          name="LinUCB select_arm"
          stackId="cpu"
          fill="#f59e0b"
        />
        <Bar
          dataKey="update_ms"
          name="LinUCB update"
          stackId="cpu"
          fill="#a78bfa"
          radius={[0, 4, 4, 0]}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function HostOverheadTimelineChart({
  data,
}: {
  data: HostOverheadChunkRecord[];
}) {
  return (
    <ResponsiveContainer width="100%" height={235}>
      <LineChart
        data={data}
        margin={{ top: 8, right: 16, left: 4, bottom: 8 }}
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
          tick={{ fontSize: 10, fill: '#64748b' }}
          tickFormatter={(v: number) => v.toFixed(2)}
          width={48}
          label={{
            value: 'CPU ms',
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
          labelStyle={{ color: '#38bdf8', fontWeight: 600, fontSize: 11 }}
          labelFormatter={(label: number) => `Chunk ${label} · Measured Colab Xeon CPU`}
          formatter={(value: number, name: string) => [`${value.toFixed(4)} ms`, name]}
        />
        <Legend wrapperStyle={{ fontSize: 11, color: '#94a3b8', paddingTop: 4 }} />
        <Line
          type="monotone"
          dataKey="total_decision_ms_colab"
          name="Total Decision"
          stroke="#f43f5e"
          strokeWidth={1.75}
          dot={false}
        />
        <Line
          type="monotone"
          dataKey="feat_extract_ms_colab"
          name="Feature Extraction"
          stroke="#38bdf8"
          strokeWidth={1.5}
          dot={false}
        />
        <Line
          type="monotone"
          dataKey="select_ms_colab"
          name="LinUCB select_arm"
          stroke="#f59e0b"
          strokeWidth={1.5}
          dot={false}
        />
        <Line
          type="monotone"
          dataKey="update_ms_colab"
          name="LinUCB update"
          stroke="#a78bfa"
          strokeWidth={1.5}
          dot={false}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
