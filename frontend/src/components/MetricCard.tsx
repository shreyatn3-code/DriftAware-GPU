import type { ReactNode } from 'react';
import type { ProvenanceKind } from '../types/research';
import { ProvenanceBadge } from './ProvenanceBadge';

interface MetricCardProps {
  label: string;
  value: string;
  sublabel?: string;
  provenance?: ProvenanceKind;
  accent?: 'cyan' | 'blue' | 'emerald' | 'amber' | 'rose' | 'slate';
  icon?: ReactNode;
}

const ACCENT_BORDER: Record<NonNullable<MetricCardProps['accent']>, string> = {
  cyan: 'border-cyan-500/25',
  blue: 'border-blue-500/25',
  emerald: 'border-emerald-500/25',
  amber: 'border-amber-500/25',
  rose: 'border-rose-500/25',
  slate: 'border-slate-700/80',
};

export function MetricCard({
  label,
  value,
  sublabel,
  provenance,
  accent = 'slate',
  icon,
}: MetricCardProps) {
  return (
    <div
      className={`rounded-xl border bg-[#111827]/90 p-4 shadow-sm transition-colors hover:border-slate-600 ${ACCENT_BORDER[accent]}`}
    >
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {label}
        </span>
        {icon && <span className="text-slate-400">{icon}</span>}
      </div>
      <div className="mt-2 font-mono-metric text-2xl font-semibold tracking-tight text-slate-100">
        {value}
      </div>
      {(sublabel || provenance) && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          {sublabel ? (
            <span className="text-xs text-slate-400">{sublabel}</span>
          ) : (
            <span />
          )}
          {provenance && <ProvenanceBadge kind={provenance} />}
        </div>
      )}
    </div>
  );
}
