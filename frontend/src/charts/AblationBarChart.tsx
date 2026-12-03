import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export interface AblationChartItem {
  variant: string;
  label: string;
  cum_time_ms_mean: number;
  cum_time_ms_ci95_low: number;
  cum_time_ms_ci95_high: number;
  errorY: [number, number];
  regret_vs_best_fixed_ms_mean: number;
  accuracy_pct_mean: number;
  strategy_switches_mean: number;
  drift_events_mean: number;
  n_runs: number;
}

const VARIANT_COLORS: Record<string, string> = {
  full_driftaware: '#f59e0b',
  no_jsd: '#fb923c',
  no_linucb: '#10b981',
  no_runtime_feedback: '#f43f5e',
  no_alpha_boost: '#38bdf8',
  no_decay: '#818cf8',
  no_hooks: '#64748b',
};

export function AblationBarChart({
  data,
  bestFixedMs,
  bestFixedArm,
}: {
  data: AblationChartItem[];
  bestFixedMs: number;
  bestFixedArm: number;
}) {
  return (
    <ResponsiveContainer width="100%" height={275}>
      <BarChart data={data} margin={{ top: 14, right: 16, left: 6, bottom: 20 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis
          dataKey="label"
          tick={{ fontSize: 10, fill: '#94a3b8' }}
          interval={0}
          height={42}
        />
        <YAxis
          tick={{ fontSize: 10, fill: '#64748b' }}
          width={56}
          label={{
            value: 'Mean Time (ms)',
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
          formatter={(value: number, _name: string, item: { payload?: AblationChartItem }) => {
            const p = item?.payload;
            if (!p) return [value.toFixed(3), 'Mean Time'];
            return [
              `${value.toFixed(3)} ms (95% CI [${p.cum_time_ms_ci95_low.toFixed(2)}, ${p.cum_time_ms_ci95_high.toFixed(2)}]) · Acc ${p.accuracy_pct_mean.toFixed(1)}% · Switches ${p.strategy_switches_mean.toFixed(1)} (n=${p.n_runs})`,
              p.variant,
            ];
          }}
        />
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
        <Bar dataKey="cum_time_ms_mean" name="Cum. Time (ms)" radius={[4, 4, 0, 0]}>
          {data.map((entry) => (
            <Cell
              key={entry.variant}
              fill={VARIANT_COLORS[entry.variant] ?? '#38bdf8'}
              fillOpacity={0.85}
            />
          ))}
          <ErrorBar
            dataKey="errorY"
            width={6}
            strokeWidth={1.75}
            stroke="#e2e8f0"
            direction="y"
          />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
