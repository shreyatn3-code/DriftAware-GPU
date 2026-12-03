import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export interface ScopeComparisonRow {
  controller: string;
  label: string;
  cum_time_ms_mean: number;
  cum_time_ms_ci95_low: number;
  cum_time_ms_ci95_high: number;
  regret_vs_best_fixed_ms_mean: number;
  accuracy_pct_mean: number;
  beats_best_fixed: boolean;
}

interface ScopeComparisonChartProps {
  data: ScopeComparisonRow[];
  bestFixedMs: number;
  bestFixedLabel: string;
  accentColor?: string;
}

const CONTROLLER_COLORS: Record<string, string> = {
  oracle_hindsight: '#38bdf8',
  rule_based: '#10b981',
  driftaware_full_curr: '#f59e0b',
  static_0: '#64748b',
  static_1: '#3b82f6',
  static_2: '#8b5cf6',
};

export function ScopeComparisonChart({
  data,
  bestFixedMs,
  bestFixedLabel,
}: ScopeComparisonChartProps) {
  return (
    <ResponsiveContainer width="100%" height={250}>
      <BarChart
        data={data}
        margin={{ top: 12, right: 16, left: 4, bottom: 8 }}
      >
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis
          dataKey="label"
          tick={{ fontSize: 10, fill: '#94a3b8' }}
          interval={0}
          height={36}
        />
        <YAxis
          tick={{ fontSize: 10, fill: '#64748b' }}
          tickFormatter={(v: number) => `${v.toFixed(0)}`}
          width={48}
          label={{
            value: 'Cumulative ms',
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
            borderRadius: 6,
            fontSize: 11,
          }}
          itemStyle={{ color: '#e2e8f0' }}
          labelStyle={{ color: '#94a3b8', fontSize: 10 }}
          formatter={(_val: number, _name: string, item: { payload?: ScopeComparisonRow }) => {
            const p = item?.payload;
            if (!p) return ['', ''];
            const sign = p.regret_vs_best_fixed_ms_mean > 0 ? '+' : '';
            return [
              `${p.cum_time_ms_mean.toFixed(3)} ms (95% CI [${p.cum_time_ms_ci95_low.toFixed(2)}, ${p.cum_time_ms_ci95_high.toFixed(2)}]) · Δ best-fixed: ${sign}${p.regret_vs_best_fixed_ms_mean.toFixed(3)} ms · Acc: ${p.accuracy_pct_mean.toFixed(1)}%`,
              p.label,
            ];
          }}
        />
        <ReferenceLine
          y={bestFixedMs}
          stroke="#94a3b8"
          strokeDasharray="4 3"
          label={{
            value: `Best fixed (${bestFixedLabel}): ${bestFixedMs.toFixed(2)} ms`,
            position: 'insideTopRight',
            fontSize: 9,
            fill: '#94a3b8',
          }}
        />
        <Bar dataKey="cum_time_ms_mean" name="Cumulative Time (ms)" radius={[4, 4, 0, 0]}>
          {data.map((entry) => (
            <Cell
              key={entry.controller}
              fill={CONTROLLER_COLORS[entry.controller] ?? '#38bdf8'}
              fillOpacity={0.85}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
