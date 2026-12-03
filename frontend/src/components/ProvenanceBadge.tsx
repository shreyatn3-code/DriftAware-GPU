import type { ProvenanceKind } from '../types/research';

interface ProvenanceBadgeProps {
  kind: ProvenanceKind;
  note?: string;
}

const BADGE_STYLES: Record<
  ProvenanceKind,
  { label: string; className: string; dotColor: string }
> = {
  measured_gpu: {
    label: 'Measured Tesla T4',
    className: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
    dotColor: 'bg-emerald-400',
  },
  measured_cpu: {
    label: 'Measured Colab CPU',
    className: 'bg-cyan-500/10 text-cyan-300 border-cyan-500/30',
    dotColor: 'bg-cyan-400',
  },
  replay_derived: {
    label: 'Replay-derived',
    className: 'bg-blue-500/10 text-blue-300 border-blue-500/30',
    dotColor: 'bg-blue-400',
  },
  derived_metric: {
    label: 'Derived metric',
    className: 'bg-slate-500/15 text-slate-300 border-slate-500/30',
    dotColor: 'bg-slate-400',
  },
  reconstructed_replay: {
    label: 'Reconstructed replay',
    className: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
    dotColor: 'bg-amber-400',
  },
  conceptual_illustration: {
    label: 'Conceptual illustration',
    className: 'bg-rose-500/10 text-rose-300 border-rose-500/30',
    dotColor: 'bg-rose-400',
  },
};

export function ProvenanceBadge({ kind, note }: ProvenanceBadgeProps) {
  const cfg = BADGE_STYLES[kind];
  return (
    <span
      title={note ?? cfg.label}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium tracking-wide ${cfg.className}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${cfg.dotColor}`} />
      {cfg.label}
    </span>
  );
}
