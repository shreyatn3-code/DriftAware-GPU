import { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import { AlertTriangle, GitBranch, Layers, Shuffle, Table2 } from 'lucide-react';
import { useJsonBundle } from '../hooks/useJsonBundle';
import { ProvenanceBadge } from '../components/ProvenanceBadge';
import { SectionHeader } from '../components/SectionHeader';
import { FilterBar } from '../components/FilterBar';
import { CaveatBanner } from '../components/CaveatBanner';
import { EmptyState } from '../components/EmptyState';
import { AblationBarChart, type AblationChartItem } from '../charts/AblationBarChart';
import { SensitivityChart, type OrderSensitivityRow } from '../charts/SensitivityChart';
import type {
  F3AblationsBundle,
  F3PairedComparison,
  ReplayResultsBundle,
} from '../types/research';
import { formatConfidenceInterval, formatMs, formatPct } from '../utils/formatters';

interface F3SummaryRow {
  setting: string;
  eval_scope: string;
  variant: string;
  n_runs: number;
  cum_time_ms_mean: number;
  cum_time_ms_ci95_low: number;
  cum_time_ms_ci95_high: number;
  regret_vs_best_fixed_ms_mean: number;
  regret_vs_best_fixed_ci95_low: number;
  regret_vs_best_fixed_ci95_high: number;
  accuracy_pct_mean: number;
  accuracy_pct_ci95_low: number;
  accuracy_pct_ci95_high: number;
  strategy_switches_mean: number;
  drift_events_mean: number;
  best_fixed_arm: number;
  best_fixed_ms: number;
}

interface SensitivityRow {
  analysis: string;
  setting: string;
  workload: string;
  controller: string;
  cum_time_ms_mean: number;
  regret_vs_best_fixed_ms_mean: number;
  best_fixed_total_ms: number;
  accuracy_pct_mean: number;
}

interface ReplayMainRow {
  setting: string;
  eval_scope: string;
  timing_mode: string;
  controller: string;
  cum_time_ms_mean: number;
  regret_vs_best_fixed_ms_mean: number;
}

const SETTING_OPTIONS = [
  { value: 'bins_12288_at_2p20', label: '12,288 bins (2²⁰)' },
  { value: 'bins_256_at_2p20', label: '256 bins (2²⁰)' },
  { value: 'pooled_all_bins_at_2p20', label: 'Pooled all bins (2²⁰)' },
];

const SCOPE_OPTIONS = [
  { value: 'kernel_only', label: 'kernel_only (GPU kernel time)' },
  { value: 'e2e_with_colab_cpu', label: 'e2e_with_colab_cpu (with Xeon CPU)' },
];

const CONTROLLER_ABLATION_LABELS: Record<string, string> = {
  full_driftaware: 'full_driftaware',
  no_jsd: 'no_jsd',
  no_linucb: 'no_linucb (rule)',
  no_runtime_feedback: 'no_feedback',
};

const HOOK_SPLIT_LABELS: Record<string, string> = {
  full_driftaware: 'full_driftaware',
  no_alpha_boost: 'no_alpha_boost (decay only)',
  no_decay: 'no_decay (boost only)',
  no_hooks: 'no_hooks',
};

const ORDERING_META: Array<{ id: string; label: string }> = [
  { id: 'pooled_default_256_first', label: 'Default (256 first)' },
  { id: 'pooled_reversed_bins', label: 'Reversed (12288 first)' },
  { id: 'pooled_random_blocks_seed10', label: 'Random seed10' },
  { id: 'pooled_random_blocks_seed20', label: 'Random seed20' },
  { id: 'pooled_random_blocks_seed30', label: 'Random seed30' },
];

function buildErrorY(mean: number, low: number, high: number): [number, number] {
  return [Math.max(0, mean - low), Math.max(0, high - mean)];
}

function interpretPairedComparison(row: F3PairedComparison): string {
  const [lhs, rhs] = row.comparison.split(' - ');
  if (!row.excludes_zero) {
    return `95% paired CI includes 0 — no clear difference between ${lhs} and ${rhs} in ${row.setting} (${row.eval_scope}).`;
  }
  if (row.mean_diff_ms < 0) {
    return `${lhs} faster than ${rhs} by ${Math.abs(row.mean_diff_ms).toFixed(4)} ms (95% paired CI < 0).`;
  }
  return `${rhs} faster than ${lhs} by ${row.mean_diff_ms.toFixed(4)} ms (95% paired CI > 0).`;
}

export function ExperimentComparisonPage() {
  const [setting, setSetting] = useState('bins_12288_at_2p20');
  const [evalScope, setEvalScope] = useState('kernel_only');
  const [sensMetric, setSensMetric] = useState<'regret' | 'time'>('regret');
  const [pairedFilterScope, setPairedFilterScope] = useState('all');

  const f3State = useJsonBundle<F3AblationsBundle>('f3_ablations.json');
  const replayState = useJsonBundle<ReplayResultsBundle>('replay_results.json');

  // 4.1 Controller ablation items
  const { ablationItems, bestFixedMs, bestFixedArm } = useMemo(() => {
    if (f3State.status !== 'ready' || !f3State.data) {
      return { ablationItems: [] as AblationChartItem[], bestFixedMs: 0, bestFixedArm: 1 };
    }
    const order = ['full_driftaware', 'no_jsd', 'no_linucb', 'no_runtime_feedback'];
    const rows = (f3State.data.summary as unknown as F3SummaryRow[]).filter(
      (r) => r.setting === setting && r.eval_scope === evalScope,
    );
    const items: AblationChartItem[] = [];
    for (const v of order) {
      const m = rows.find((r) => r.variant === v);
      if (!m) continue;
      items.push({
        variant: m.variant,
        label: CONTROLLER_ABLATION_LABELS[m.variant] ?? m.variant,
        cum_time_ms_mean: m.cum_time_ms_mean,
        cum_time_ms_ci95_low: m.cum_time_ms_ci95_low,
        cum_time_ms_ci95_high: m.cum_time_ms_ci95_high,
        errorY: buildErrorY(m.cum_time_ms_mean, m.cum_time_ms_ci95_low, m.cum_time_ms_ci95_high),
        regret_vs_best_fixed_ms_mean: m.regret_vs_best_fixed_ms_mean,
        accuracy_pct_mean: m.accuracy_pct_mean,
        strategy_switches_mean: m.strategy_switches_mean,
        drift_events_mean: m.drift_events_mean,
        n_runs: m.n_runs,
      });
    }
    return {
      ablationItems: items,
      bestFixedMs: rows[0]?.best_fixed_ms ?? 0,
      bestFixedArm: rows[0]?.best_fixed_arm ?? 1,
    };
  }, [f3State, setting, evalScope]);

  // 4.2 Drift hook-split items
  const hookSplitItems = useMemo(() => {
    if (f3State.status !== 'ready' || !f3State.data) return [] as AblationChartItem[];
    const order = ['full_driftaware', 'no_alpha_boost', 'no_decay', 'no_hooks'];
    const rows = (f3State.data.hooks_split as unknown as F3SummaryRow[]).filter(
      (r) => r.setting === setting && r.eval_scope === evalScope,
    );
    const items: AblationChartItem[] = [];
    for (const v of order) {
      const m = rows.find((r) => r.variant === v);
      if (!m) continue;
      items.push({
        variant: m.variant,
        label: HOOK_SPLIT_LABELS[m.variant] ?? m.variant,
        cum_time_ms_mean: m.cum_time_ms_mean,
        cum_time_ms_ci95_low: m.cum_time_ms_ci95_low,
        cum_time_ms_ci95_high: m.cum_time_ms_ci95_high,
        errorY: buildErrorY(m.cum_time_ms_mean, m.cum_time_ms_ci95_low, m.cum_time_ms_ci95_high),
        regret_vs_best_fixed_ms_mean: m.regret_vs_best_fixed_ms_mean,
        accuracy_pct_mean: m.accuracy_pct_mean,
        strategy_switches_mean: m.strategy_switches_mean,
        drift_events_mean: m.drift_events_mean,
        n_runs: m.n_runs,
      });
    }
    return items;
  }, [f3State, setting, evalScope]);

  // 4.4 F2 workload-order sensitivity
  const orderSensitivityRows = useMemo(() => {
    if (replayState.status !== 'ready' || !replayState.data) return [] as OrderSensitivityRow[];
    const sens = (replayState.data.sensitivity as unknown as SensitivityRow[]).filter(
      (r) => r.analysis === 'sensitivity_pooled_ordering',
    );
    const mainPooled = (replayState.data.main_results as unknown as ReplayMainRow[]).filter(
      (r) =>
        r.setting === 'pooled_all_bins_at_2p20' &&
        r.eval_scope === 'kernel_only' &&
        r.timing_mode === 'repeat_sampled',
    );

    const out: OrderSensitivityRow[] = [];
    for (const ord of ORDERING_META) {
      if (ord.id === 'pooled_default_256_first') {
        const sOnce = mainPooled.find((r) => r.controller === 'sample_once');
        const rb = mainPooled.find((r) => r.controller === 'rule_based');
        const da = mainPooled.find((r) => r.controller === 'driftaware_full_curr');
        if (sOnce && rb && da) {
          out.push({
            ordering: ord.id,
            label: ord.label,
            sample_once_regret: sOnce.regret_vs_best_fixed_ms_mean,
            rule_based_regret: rb.regret_vs_best_fixed_ms_mean,
            driftaware_regret: da.regret_vs_best_fixed_ms_mean,
            sample_once_time: sOnce.cum_time_ms_mean,
            rule_based_time: rb.cum_time_ms_mean,
            driftaware_time: da.cum_time_ms_mean,
          });
        }
        continue;
      }

      const sub = sens.filter((r) => r.setting === ord.id);
      const sOnce = sub.find((r) => r.controller === 'sample_once');
      const rb = sub.find((r) => r.controller === 'rule_based');
      const da = sub.find((r) => r.controller === 'driftaware_full_curr');
      if (sOnce && rb && da) {
        out.push({
          ordering: ord.id,
          label: ord.label,
          sample_once_regret: sOnce.regret_vs_best_fixed_ms_mean,
          rule_based_regret: rb.regret_vs_best_fixed_ms_mean,
          driftaware_regret: da.regret_vs_best_fixed_ms_mean,
          sample_once_time: sOnce.cum_time_ms_mean,
          rule_based_time: rb.cum_time_ms_mean,
          driftaware_time: da.cum_time_ms_mean,
        });
      }
    }
    return out;
  }, [replayState]);

  // 4.5 Paired comparison table
  const pairedRows = useMemo(() => {
    if (f3State.status !== 'ready' || !f3State.data?.paired_ci_comparisons) {
      return [] as F3PairedComparison[];
    }
    if (pairedFilterScope === 'active') {
      return f3State.data.paired_ci_comparisons.filter(
        (r) => r.setting === setting && r.eval_scope === evalScope,
      );
    }
    if (pairedFilterScope === 'kernel_only' || pairedFilterScope === 'e2e_with_colab_cpu') {
      return f3State.data.paired_ci_comparisons.filter(
        (r) => r.eval_scope === pairedFilterScope,
      );
    }
    return f3State.data.paired_ci_comparisons;
  }, [f3State, pairedFilterScope, setting, evalScope]);

  const activePairedRows = useMemo(() => {
    if (f3State.status !== 'ready' || !f3State.data?.paired_ci_comparisons) {
      return [] as F3PairedComparison[];
    }
    return f3State.data.paired_ci_comparisons.filter(
      (r) => r.setting === setting && r.eval_scope === evalScope,
    );
  }, [f3State, setting, evalScope]);

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-8"
    >
      {/* 4.3 Prominent Statistical Interpretation & Caveats */}
      <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-bold tracking-wide text-amber-200">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
            STATISTICAL CAVEAT: 30 REPLAY RUNS ARE NOT 30 INDEPENDENT WORKLOAD SEEDS
          </div>
          <ProvenanceBadge kind="replay_derived" />
        </div>
        <p className="mt-2 text-xs leading-relaxed text-amber-100/90">
          All 30 LinUCB runs evaluate on the <strong>single held-out seed-2 workload stream</strong>{' '}
          (5 repeat-sampling seeds × 6 tie-break permutations of <span className="font-mono-metric">(0,1,2)</span>), while{' '}
          <span className="font-mono-metric">no_linucb</span> (<span className="font-mono-metric">rule_based</span>) uses 5 repeat-sampling runs.
          Marginal 95% bootstrap confidence intervals characterize repeat-sampling and tie-breaking variance on that seed-2 stream — not broad generalization across independent seeds. Overlapping marginal CIs are never treated as a formal hypothesis test, and no p-values are invented.
        </p>
      </div>

      {/* Filter Bar for F3 Sections */}
      <FilterBar
        controls={[
          {
            id: 'f3-setting',
            label: 'F3 Setting',
            value: setting,
            options: SETTING_OPTIONS,
            onChange: setSetting,
          },
          {
            id: 'f3-scope',
            label: 'Evaluation Scope',
            value: evalScope,
            options: SCOPE_OPTIONS,
            onChange: setEvalScope,
          },
        ]}
        rightSlot={
          <span className="font-mono-metric text-[11px] text-slate-400">
            Scopes strictly separated · Repeat-sampled seed 2
          </span>
        }
      />

      {/* 4.1 F3 Controller Ablation */}
      <section className="space-y-4">
        <SectionHeader
          title="F3 Controller Ablation (Seed 2)"
          description="Isolating full_driftaware, no_jsd, no_linucb (rule_based), and no_runtime_feedback under strictly separated kernel_only vs. e2e_with_colab_cpu scopes."
          provenance="replay_derived"
          methodologyNote="Sourced from ablation_summary.csv. Error bars show 95% percentile bootstrap CIs (n=30 shared seed-2 runs for LinUCB variants; n=5 for no_linucb)."
        />

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4 lg:col-span-2">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                <GitBranch className="h-4 w-4 text-cyan-400" />
                <span>
                  {setting} · {evalScope} (95% Bootstrap CIs)
                </span>
              </div>
              <ProvenanceBadge kind="replay_derived" />
            </div>
            {f3State.status === 'ready' && ablationItems.length > 0 ? (
              <AblationBarChart
                data={ablationItems}
                bestFixedMs={bestFixedMs}
                bestFixedArm={bestFixedArm}
              />
            ) : (
              <EmptyState title="Loading F3 ablation chart" description="Reading ablation_summary.csv…" badgeText="Loading…" />
            )}
          </div>

          <div className="space-y-3 rounded-xl border border-slate-800 bg-[#111827] p-4 text-xs">
            <div className="font-semibold text-slate-100">Exact Implementation Definitions</div>
            <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2.5">
              <span className="font-mono-metric font-semibold text-amber-300">no_jsd</span>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                Disables BOTH the JSD drift trigger (<span className="font-mono-metric">drift_flag = False</span>) AND both associated hooks (<span className="font-mono-metric">enable_alpha_boost=False, enable_decay=False</span>). It is <strong>not</strong> a detector-only ablation.
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2.5">
              <span className="font-mono-metric font-semibold text-rose-300">no_runtime_feedback</span>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                Runs <span className="font-mono-metric">DisjointLinUCB.select_arm</span> with JSD hooks active, but disables <span className="font-mono-metric">bandit.update()</span> (<span className="font-mono-metric">b_a = 0, A_a = λI</span>), so it locks onto <span className="font-mono-metric">tie_break_order[0]</span> (33.3% acc, 0 switches).
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2.5">
              <span className="font-mono-metric font-semibold text-emerald-300">no_linucb</span>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                Uses the frozen seed-1 fitted two-threshold <span className="font-mono-metric">rule_based</span> selector (no LinUCB, no JSD hooks, 5 runs).
              </p>
            </div>
          </div>
        </div>

        {ablationItems.length > 0 && (
          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-[#111827]">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="px-4 py-2.5 font-medium">Variant</th>
                  <th className="px-4 py-2.5 font-medium">Runs (n)</th>
                  <th className="px-4 py-2.5 font-medium">Mean Time (95% CI)</th>
                  <th className="px-4 py-2.5 font-medium">Regret vs Best Fixed</th>
                  <th className="px-4 py-2.5 font-medium">Accuracy</th>
                  <th className="px-4 py-2.5 font-medium">Switches (mean)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {ablationItems.map((item) => (
                  <tr key={item.variant} className="hover:bg-slate-800/30">
                    <td className="px-4 py-2.5 font-mono-metric font-semibold text-slate-100">
                      {item.variant}
                    </td>
                    <td className="px-4 py-2.5 font-mono-metric text-slate-300">{item.n_runs}</td>
                    <td className="px-4 py-2.5 font-mono-metric text-slate-200">
                      <div>{formatMs(item.cum_time_ms_mean)}</div>
                      <div className="text-[10px] text-slate-500">
                        {formatConfidenceInterval(item.cum_time_ms_ci95_low, item.cum_time_ms_ci95_high, 'ms', 2)}
                      </div>
                    </td>
                    <td
                      className={`px-4 py-2.5 font-mono-metric ${
                        item.regret_vs_best_fixed_ms_mean < -0.001
                          ? 'font-semibold text-emerald-300'
                          : 'text-amber-300'
                      }`}
                    >
                      {item.regret_vs_best_fixed_ms_mean > 0 ? '+' : ''}
                      {formatMs(item.regret_vs_best_fixed_ms_mean)}
                    </td>
                    <td className="px-4 py-2.5 font-mono-metric text-slate-200">
                      {formatPct(item.accuracy_pct_mean, 1)}
                    </td>
                    <td className="px-4 py-2.5 font-mono-metric text-slate-300">
                      {item.strategy_switches_mean.toFixed(1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 4.2 Drift Hook Split Ablation */}
      <section className="space-y-4">
        <SectionHeader
          title="Drift Hook-Split Ablation (Alpha Boost vs. Posterior Decay)"
          description="Isolating enable_alpha_boost vs. enable_decay in ablation_hooks_split.csv (setting- and scope-specific)."
          provenance="replay_derived"
          methodologyNote="Sourced from ablation_hooks_split.csv and F3_FINAL_VALIDATION_REPORT.md. Only shows paired differences belonging to the active setting & scope."
        />

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                <Layers className="h-4 w-4 text-cyan-400" />
                <span>
                  Hook Split: {setting} · {evalScope}
                </span>
              </div>
              <ProvenanceBadge kind="replay_derived" />
            </div>
            {hookSplitItems.length > 0 ? (
              <AblationBarChart
                data={hookSplitItems}
                bestFixedMs={bestFixedMs}
                bestFixedArm={bestFixedArm}
              />
            ) : (
              <EmptyState title="Loading hook split" description="Reading ablation_hooks_split.csv…" badgeText="Loading…" />
            )}
          </div>

          <div className="space-y-3 rounded-xl border border-slate-800 bg-[#111827] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-semibold text-slate-100">
                Hook Metrics &amp; Paired Differences for {setting} ({evalScope})
              </h3>
              <ProvenanceBadge kind="replay_derived" />
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3 font-medium">Variant</th>
                    <th className="py-2 pr-3 font-medium">Time (ms)</th>
                    <th className="py-2 pr-3 font-medium">Switches</th>
                    <th className="py-2 font-medium">Drift Events</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {hookSplitItems.map((h) => (
                    <tr key={`hook-${h.variant}`}>
                      <td className="py-2 pr-3 font-mono-metric text-slate-100">{h.variant}</td>
                      <td className="py-2 pr-3 font-mono-metric text-slate-200">
                        {h.cum_time_ms_mean.toFixed(3)}
                      </td>
                      <td className="py-2 pr-3 font-mono-metric text-slate-300">
                        {h.strategy_switches_mean.toFixed(1)}
                      </td>
                      <td className="py-2 font-mono-metric text-slate-300">
                        {h.drift_events_mean.toFixed(0)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="border-t border-slate-800 pt-3">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Paired Differences (Active Setting &amp; Scope)
              </div>
              <div className="mt-2 space-y-1.5 text-xs">
                {activePairedRows.map((p) => (
                  <div
                    key={`active-pair-${p.comparison}`}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800/80 bg-slate-900/60 px-3 py-1.5"
                  >
                    <span className="font-mono-metric text-slate-200">{p.comparison}</span>
                    <span
                      className={`font-mono-metric ${
                        !p.excludes_zero
                          ? 'text-slate-400'
                          : p.mean_diff_ms < 0
                            ? 'text-emerald-300'
                            : 'text-amber-300'
                      }`}
                    >
                      {p.mean_diff_ms > 0 ? '+' : ''}
                      {p.mean_diff_ms.toFixed(4)} ms [{p.ci95_low_ms >= 0 ? '+' : ''}
                      {p.ci95_low_ms.toFixed(4)}, {p.ci95_high_ms >= 0 ? '+' : ''}
                      {p.ci95_high_ms.toFixed(4)}]
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 4.4 F2 Workload-Order Sensitivity */}
      <section className="space-y-4">
        <SectionHeader
          title="F2 Workload-Order Sensitivity (Pooled Stream, Kernel-Only)"
          description="Impact of concatenated block order on sample_once (k=3) vs. rule_based and driftaware_full_curr from replay_sensitivity.csv."
          provenance="replay_derived"
          methodologyNote="Unclipped y-axis preserving negative regret (-3.73 ms for rule_based) and the +364.23 to +364.48 ms sample_once outlier."
        />

        <CaveatBanner
          severity="warning"
          title="Why Block Ordering Breaks sample_once"
          message="sample_once explores only the first 3 chunks (k=3) of the concatenated stream and freezes one arm forever. In default order (256 bins first, +0.596 ms regret), it freezes on Arm 1. When 12,288-bin uniform lands first (reversed or random_blocks_seed30), it freezes on Arm 0 and collapses to +364.23 ms and +364.48 ms regret (6% accuracy)."
        />

        <FilterBar
          controls={[
            {
              id: 'sens-metric',
              label: 'Sensitivity Metric',
              value: sensMetric,
              options: [
                { value: 'regret', label: 'Regret vs Best Fixed (ms)' },
                { value: 'time', label: 'Cumulative Time (ms)' },
              ],
              onChange: (v) => setSensMetric(v as 'regret' | 'time'),
            },
          ]}
        />

        <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
              <Shuffle className="h-4 w-4 text-cyan-400" />
              <span>Pooled Block Ordering Sensitivity (kernel_only, repeat_sampled)</span>
            </div>
            <ProvenanceBadge kind="replay_derived" />
          </div>
          {orderSensitivityRows.length > 0 ? (
            <SensitivityChart data={orderSensitivityRows} metricMode={sensMetric} />
          ) : (
            <EmptyState title="Loading order sensitivity" description="Reading replay_sensitivity.csv…" badgeText="Loading…" />
          )}
        </div>
      </section>

      {/* 4.5 Complete Paired Comparison Table */}
      <section className="space-y-4">
        <SectionHeader
          title="Paired 95% Bootstrap Confidence Interval Table (All 24 Comparisons)"
          description="Direct paired differences A − B over 30 shared (replay_seed, tie_break_order) keys on seed 2, sourced from F3_FINAL_VALIDATION_REPORT.md."
          provenance="replay_derived"
        />

        <FilterBar
          controls={[
            {
              id: 'paired-filter',
              label: 'Show Rows',
              value: pairedFilterScope,
              options: [
                { value: 'all', label: 'All 24 paired comparisons' },
                { value: 'active', label: `Active filter (${setting} · ${evalScope})` },
                { value: 'kernel_only', label: 'kernel_only only (12 rows)' },
                { value: 'e2e_with_colab_cpu', label: 'e2e_with_colab_cpu only (12 rows)' },
              ],
              onChange: setPairedFilterScope,
            },
          ]}
        />

        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-[#111827]">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
              <Table2 className="h-4 w-4 text-cyan-400" />
              <span>F3 Paired Differences (Subtraction Order: A − B)</span>
            </div>
            <ProvenanceBadge kind="replay_derived" />
          </div>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="px-4 py-2.5 font-medium">Setting</th>
                <th className="px-4 py-2.5 font-medium">Eval Scope</th>
                <th className="px-4 py-2.5 font-medium">Comparison (A − B)</th>
                <th className="px-4 py-2.5 font-medium">Mean Diff (ms)</th>
                <th className="px-4 py-2.5 font-medium">Lower 95% CI</th>
                <th className="px-4 py-2.5 font-medium">Upper 95% CI</th>
                <th className="px-4 py-2.5 font-medium">Interpretation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {pairedRows.map((row, idx) => (
                <tr key={`${row.setting}-${row.eval_scope}-${row.comparison}-${idx}`} className="hover:bg-slate-800/30">
                  <td className="px-4 py-2 font-mono-metric text-slate-300">{row.setting}</td>
                  <td className="px-4 py-2 font-mono-metric text-slate-300">{row.eval_scope}</td>
                  <td className="px-4 py-2 font-mono-metric font-semibold text-slate-100">
                    {row.comparison}
                  </td>
                  <td
                    className={`px-4 py-2 font-mono-metric font-semibold ${
                      !row.excludes_zero
                        ? 'text-slate-400'
                        : row.mean_diff_ms < 0
                          ? 'text-emerald-300'
                          : 'text-amber-300'
                    }`}
                  >
                    {row.mean_diff_ms > 0 ? '+' : ''}
                    {row.mean_diff_ms.toFixed(4)}
                  </td>
                  <td className="px-4 py-2 font-mono-metric text-slate-300">
                    {row.ci95_low_ms >= 0 ? '+' : ''}
                    {row.ci95_low_ms.toFixed(4)}
                  </td>
                  <td className="px-4 py-2 font-mono-metric text-slate-300">
                    {row.ci95_high_ms >= 0 ? '+' : ''}
                    {row.ci95_high_ms.toFixed(4)}
                  </td>
                  <td className="px-4 py-2 text-slate-300">
                    {interpretPairedComparison(row)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </motion.div>
  );
}
