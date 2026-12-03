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

export interface ControllerComparisonItem {
  controller: string;
  label: string;
  cum_time_ms_mean: number;
  cum_time_ms_ci95_low: number;
  cum_time_ms_ci95_high: number;
  regret_vs_best_fixed_ms_mean: number;
  regret_vs_best_fixed_ci95_low: number;
  regret_vs_best_fixed_ci95_high: number;
  regret_vs_oracle_ms_mean: number;
  regret_vs_oracle_ci95_low: number;
  regret_vs_oracle_ci95_high: number;
  accuracy_pct_mean: number;
  accuracy_pct_ci95_low: number;
  accuracy_pct_ci95_high: number;
  beats_best_fixed: boolean;
  strategy_switches_mean: number | null;
  strategy_switches_note: string;
  n_runs: number;
}

export type ControllerChartMetric =
  | 'cum_time_ms_mean'
  | 'regret_vs_best_fixed_ms_mean'
  | 'accuracy_pct_mean';

interface ControllerComparisonChartProps {
  data: ControllerComparisonItem[];
  metric: ControllerChartMetric;
  bestFixedMs: number;
  bestFixedArm: number;
}

const BAR_COLORS: Record<string, string> = {
  oracle_hindsight: '#38bdf8',
  rule_based: '#10b981',
  sample_once: '#a78bfa',
  driftaware_full_curr: '#f59e0b',
  driftaware_full_lagged: '#fb923c',
  driftaware_no_hook_curr: '#fbbf24',
  driftaware_amort_N5: '#60a5fa',
  driftaware_amort_N10: '#818cf8',
  static_0: '#64748b',
  static_1: '#3b82f6',
  static_2: '#94a3b8',
};

const METRIC_AXIS_LABEL: Record<ControllerChartMetric, string> = {
  cum_time_ms_mean: 'Cumulative Time (ms)',
  regret_vs_best_fixed_ms_mean: 'Regret vs Best Fixed (ms)',
  accuracy_pct_mean: 'Accuracy (%)',
};

export function ControllerComparisonChart({
  data,
  metric,
  bestFixedMs,
  bestFixedArm,
}: ControllerComparisonChartProps) {
  const unit = metric === 'accuracy_pct_mean' ? '%' : 'ms';
  return (
    <ResponsiveContainer width="100%" height={290}>
      <BarChart
        data={data}
        margin={{ top: 12, right: 16, left: 6, bottom: 28 }}
      >
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis
          dataKey="label"
          tick={{ fontSize: 10, fill: '#94a3b8' }}
          interval={0}
          angle={-22}
          textAnchor="end"
          height={56}
        />
        <YAxis
          tick={{ fontSize: 10, fill: '#64748b' }}
          domain={metric === 'accuracy_pct_mean' ? [0, 100] : ['auto', 'auto']}
          width={56}
          label={{
            value: METRIC_AXIS_LABEL[metric],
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
          formatter={(value: number, _name: string, item: { payload?: ControllerComparisonItem }) => {
            const p = item?.payload;
            if (!p) return [value.toFixed(3), metric];
            return [
              `${value.toFixed(metric === 'accuracy_pct_mean' ? 1 : 3)} ${unit} · Acc ${p.accuracy_pct_mean.toFixed(1)}% · Δ best-fixed ${p.regret_vs_best_fixed_ms_mean >= 0 ? '+' : ''}${p.regret_vs_best_fixed_ms_mean.toFixed(3)} ms`,
              p.controller,
            ];
          }}
        />
        {metric === 'cum_time_ms_mean' && (
          <ReferenceLine
            y={bestFixedMs}
            stroke="#94a3b8"
            strokeDasharray="4 3"
            label={{
              value: `Best fixed (Arm ${bestFixedArm}): ${bestFixedMs.toFixed(2)} ms`,
              position: 'insideTopRight',
              fontSize: 9,
              fill: '#94a3b8',
            }}
          />
        )}
        {metric === 'regret_vs_best_fixed_ms_mean' && (
          <ReferenceLine y={0} stroke="#10b981" strokeDasharray="4 3" />
        )}
        <Bar dataKey={metric} name={METRIC_AXIS_LABEL[metric]} radius={[4, 4, 0, 0]}>
          {data.map((entry) => (
            <Cell
              key={entry.controller}
              fill={BAR_COLORS[entry.controller] ?? '#38bdf8'}
              fillOpacity={0.85}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
