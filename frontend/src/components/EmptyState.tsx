import type { ReactNode } from 'react';
import { Layers } from 'lucide-react';

interface EmptyStateProps {
  title: string;
  description: string;
  badgeText?: string;
  icon?: ReactNode;
}

export function EmptyState({
  title,
  description,
  badgeText = 'Coming in a later phase',
  icon,
}: EmptyStateProps) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-[#111827]/60 px-6 py-14 text-center">
      <div className="flex h-11 w-11 items-center justify-center rounded-lg border border-slate-700 bg-slate-800/80 text-cyan-400">
        {icon ?? <Layers className="h-5 w-5" />}
      </div>
      <span className="mt-4 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-0.5 text-[11px] font-medium text-cyan-300">
        {badgeText}
      </span>
      <h3 className="mt-3 text-base font-semibold text-slate-100">{title}</h3>
      <p className="mt-1.5 max-w-lg text-xs leading-relaxed text-slate-400">
        {description}
      </p>
    </div>
  );
}
