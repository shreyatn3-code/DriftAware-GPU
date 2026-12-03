import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

interface BinEntry {
  bin: number;
  baseline: number;
  current: number;
}

interface HistogramCompareChartProps {
  baselineCounts: number[];
  currentCounts: number[];
  workload: string;
  baselineChunk: number;
  currentChunk: number;
}

function downsample(counts: number[], targetBins: number): number[] {
  const factor = Math.ceil(counts.length / targetBins);
  const result: number[] = [];
  for (let i = 0; i < counts.length; i += factor) {
    const slice = counts.slice(i, i + factor);
    result.push(slice.reduce((a, b) => a + b, 0));
  }
  return result;
}

export function HistogramCompareChart({
  baselineCounts,
  currentCounts,
  baselineChunk,
  currentChunk,
}: HistogramCompareChartProps) {
  const TARGET_BINS = 64;
  const baseSampled = downsample(baselineCounts, TARGET_BINS);
  const curSampled = downsample(currentCounts, TARGET_BINS);

  const data: BinEntry[] = baseSampled.map((val, i) => ({
    bin: i,
    baseline: val,
    current: curSampled[i] ?? 0,
  }));

  const maxY = Math.max(...data.map((d) => Math.max(d.baseline, d.current)));

  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart
        data={data}
        barCategoryGap="0%"
        margin={{ top: 4, right: 8, left: 0, bottom: 4 }}
      >
        <CartesianGrid
          strokeDasharray="3 3"
          stroke="#1e293b"
          vertical={false}
        />
        <XAxis
          dataKey="bin"
          tick={{ fontSize: 10, fill: '#64748b' }}
          label={{ value: 'Bin index (64-bucket view)', position: 'insideBottom', offset: -2, fontSize: 10, fill: '#64748b' }}
          height={36}
          interval={15}
        />
        <YAxis
          tick={{ fontSize: 10, fill: '#64748b' }}
          domain={[0, Math.ceil(maxY * 1.1)]}
          width={50}
          tickFormatter={(v: number) => v.toLocaleString()}
        />
        <Tooltip
          contentStyle={{ background: '#111827', border: '1px solid #1e293b', borderRadius: 6, fontSize: 11 }}
          itemStyle={{ color: '#e2e8f0' }}
          labelStyle={{ color: '#94a3b8', fontSize: 10 }}
          labelFormatter={(label: number) => `Bucket group ${label}`}
          formatter={(value: number, name: string) => [value.toLocaleString(), name]}
        />
        <Legend
          wrapperStyle={{ fontSize: 11, color: '#94a3b8', paddingTop: 4 }}
        />
        <Bar
          dataKey="baseline"
          name={`Baseline (chunk ${baselineChunk})`}
          fill="#3b82f6"
          fillOpacity={0.75}
        />
        <Bar
          dataKey="current"
          name={`Current (chunk ${currentChunk})`}
          fill="#38bdf8"
          fillOpacity={0.75}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}
