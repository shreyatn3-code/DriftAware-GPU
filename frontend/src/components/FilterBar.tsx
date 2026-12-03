import type { ReactNode } from 'react';
import { SlidersHorizontal } from 'lucide-react';

interface FilterOption {
  label: string;
  value: string;
}

export interface FilterControl {
  id: string;
  label: string;
  value: string;
  options: FilterOption[];
  onChange: (value: string) => void;
}

interface FilterBarProps {
  controls: FilterControl[];
  rightSlot?: ReactNode;
}

export function FilterBar({ controls, rightSlot }: FilterBarProps) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#111827]/80 px-4 py-2.5">
      <div className="flex flex-wrap items-center gap-4">
        <span className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400">
          <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
          Filters
        </span>
        {controls.map((ctrl) => (
          <label key={ctrl.id} className="flex items-center gap-2 text-xs text-slate-300">
            <span className="text-slate-400">{ctrl.label}</span>
            <select
              value={ctrl.value}
              onChange={(e) => ctrl.onChange(e.target.value)}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
            >
              {ctrl.options.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      {rightSlot && <div className="flex items-center gap-2">{rightSlot}</div>}
    </div>
  );
}
