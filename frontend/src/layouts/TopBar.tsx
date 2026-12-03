import { Menu, ShieldCheck } from 'lucide-react';
import type { DataManifest, PageId } from '../types/research';
import { NAV_DESTINATIONS } from './Sidebar';

interface TopBarProps {
  activePage: PageId;
  manifest: DataManifest | null;
  onOpenMobileMenu: () => void;
}

export function TopBar({ activePage, manifest, onOpenMobileMenu }: TopBarProps) {
  const currentNav = NAV_DESTINATIONS.find((d) => d.id === activePage);

  return (
    <header className="flex min-h-16 items-center justify-between gap-4 border-b border-slate-800/90 bg-[#0E1526]/85 px-4 py-2.5 backdrop-blur-sm sm:px-6">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="rounded-md border border-slate-700 p-1.5 text-slate-300 hover:bg-slate-800 md:hidden"
        >
          <Menu className="h-4 w-4" />
        </button>
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="truncate text-sm font-semibold tracking-tight text-slate-100 sm:text-base">
              DriftAware GPU
            </h1>
            <span className="hidden text-slate-600 sm:inline">/</span>
            <span className="hidden text-xs font-medium text-cyan-400 sm:inline">
              {currentNav?.label ?? 'Overview'}
            </span>
          </div>
          <p className="truncate text-[11px] text-slate-400">
            Runtime Feedback-Driven Adaptive Parallel Aggregation under Dynamic Data Skew
          </p>
        </div>
      </div>

      <div className="hidden shrink-0 items-center gap-2 sm:flex">
        {manifest ? (
          <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-[11px] font-medium text-emerald-300">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
            <span className="font-mono-metric">
              {manifest.total_source_files} verified sources
            </span>
          </span>
        ) : (
          <span className="inline-flex items-center rounded-full border border-rose-500/30 bg-rose-500/10 px-3 py-1 text-[11px] text-rose-300">
            Manifest unavailable
          </span>
        )}
      </div>
    </header>
  );
}
