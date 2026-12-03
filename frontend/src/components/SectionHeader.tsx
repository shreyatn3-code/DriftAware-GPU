import type { ReactNode } from 'react';
import type { ProvenanceKind } from '../types/research';
import { ProvenanceBadge } from './ProvenanceBadge';

interface SectionHeaderProps {
  title: string;
  description?: string;
  provenance?: ProvenanceKind;
  methodologyNote?: string;
  actions?: ReactNode;
}

export function SectionHeader({
  title,
  description,
  provenance,
  methodologyNote,
  actions,
}: SectionHeaderProps) {
  return (
    <div className="flex flex-col gap-2 border-b border-slate-800 pb-3 sm:flex-row sm:items-end sm:justify-between">
      <div>
        <div className="flex flex-wrap items-center gap-2.5">
          <h2 className="text-base font-semibold tracking-tight text-slate-100">
            {title}
          </h2>
          {provenance && (
            <ProvenanceBadge kind={provenance} note={methodologyNote} />
          )}
        </div>
        {description && (
          <p className="mt-1 text-xs text-slate-400">{description}</p>
        )}
        {methodologyNote && (
          <p className="mt-0.5 text-[11px] text-slate-500">
            Methodology: {methodologyNote}
          </p>
        )}
      </div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  );
}
