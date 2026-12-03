import type { ComponentType } from 'react';
import {
  Activity,
  BarChart3,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Cpu,
  GitBranch,
  LayoutDashboard,
  Radar,
  Sliders,
  X,
} from 'lucide-react';
import type { NavDestination, PageId } from '../types/research';

export const NAV_DESTINATIONS: NavDestination[] = [
  {
    id: 'overview',
    label: 'Overview',
    shortLabel: 'Overview',
    description: 'Verified repository & manifest metadata',
    implemented: true,
  },
  {
    id: 'workload-monitor',
    label: 'Workload Monitor',
    shortLabel: 'Workloads',
    description: 'Baseline vs. current histogram skew',
    implemented: true,
  },
  {
    id: 'drift-detection',
    label: 'Drift Detection',
    shortLabel: 'Drift JSD',
    description: 'Consecutive-chunk JSD & thresholds',
    implemented: true,
  },
  {
    id: 'adaptive-controller',
    label: 'Adaptive Controller',
    shortLabel: 'Controller',
    description: 'LinUCB, rule-based & strategy switches',
    implemented: true,
  },
  {
    id: 'gpu-execution',
    label: 'GPU Execution',
    shortLabel: 'GPU Exec',
    description: 'Kernel timings & host CPU overhead',
    implemented: true,
  },
  {
    id: 'performance-lab',
    label: 'Performance Lab',
    shortLabel: 'Perf Lab',
    description: 'Bin sweeps, regret & strategy crossover',
    implemented: true,
  },
  {
    id: 'experiment-comparison',
    label: 'Experiment Comparison',
    shortLabel: 'Ablations',
    description: 'F3 ablations, paired CIs & order sensitivity',
    implemented: true,
  },
  {
    id: 'research-insights',
    label: 'Research Insights',
    shortLabel: 'Insights',
    description: 'Supported claims, caveats & validity',
    implemented: true,
  },
];

const NAV_ICONS: Record<PageId, ComponentType<{ className?: string }>> = {
  overview: LayoutDashboard,
  'workload-monitor': BarChart3,
  'drift-detection': Radar,
  'adaptive-controller': Sliders,
  'gpu-execution': Cpu,
  'performance-lab': Activity,
  'experiment-comparison': GitBranch,
  'research-insights': BookOpen,
};

interface SidebarProps {
  activePage: PageId;
  onSelectPage: (page: PageId) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function Sidebar({
  activePage,
  onSelectPage,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const navContent = (isMobile: boolean) => (
    <div className="flex h-full flex-col justify-between bg-[#0E1526] border-r border-slate-800/90">
      <div>
        <div className="flex h-16 items-center justify-between border-b border-slate-800/90 px-4">
          {(!collapsed || isMobile) && (
            <div className="flex items-center gap-2.5 overflow-hidden">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/10 text-cyan-400 font-mono-metric text-xs font-bold">
                DA
              </div>
              <div className="truncate">
                <div className="text-sm font-semibold tracking-tight text-slate-100">
                  DriftAware GPU
                </div>
                <div className="text-[10px] uppercase tracking-wider text-cyan-400/80">
                  Research Console
                </div>
              </div>
            </div>
          )}

          {isMobile ? (
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close navigation menu"
              className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
            >
              <X className="h-4 w-4" />
            </button>
          ) : (
            <button
              type="button"
              onClick={onToggleCollapse}
              aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
            >
              {collapsed ? (
                <ChevronRight className="h-4 w-4" />
              ) : (
                <ChevronLeft className="h-4 w-4" />
              )}
            </button>
          )}
        </div>

        <nav className="space-y-1 p-2.5" aria-label="Primary navigation">
          {NAV_DESTINATIONS.map((item) => {
            const Icon = NAV_ICONS[item.id];
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectPage(item.id);
                  if (isMobile) onCloseMobile();
                }}
                title={collapsed && !isMobile ? item.label : item.description}
                className={`group flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left text-xs transition-colors ${isActive
                  ? 'border border-cyan-500/35 bg-cyan-500/10 text-cyan-200'
                  : 'border border-transparent text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
                  }`}
              >
                <Icon
                  className={`h-4 w-4 shrink-0 ${isActive ? 'text-cyan-400' : 'text-slate-400 group-hover:text-slate-200'
                    }`}
                />
                {(!collapsed || isMobile) && (
                  <span className="flex flex-1 items-center justify-between truncate">
                    <span className="truncate font-medium">{item.label}</span>
                    {!item.implemented && (
                      <span className="ml-2 rounded bg-slate-800 px-1.5 py-0.5 text-[9px] font-medium text-slate-400">
                        Soon
                      </span>
                    )}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </div>

      {(!collapsed || isMobile) && (
        <div className="border-t border-slate-800/90 p-3 text-[11px] text-slate-500">
          <div>Read-only JSON pipeline</div>
          <div className="mt-0.5 font-mono-metric text-slate-400">Phase 4 — All 8 Pages Live</div>
        </div>
      )}
    </div>
  );

  return (
    <>
      <aside
        className={`hidden shrink-0 transition-[width] duration-200 md:block ${collapsed ? 'w-16' : 'w-64'
          }`}
      >
        {navContent(false)}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex md:hidden">
          <div
            className="fixed inset-0 bg-black/60"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative z-50 w-64">{navContent(true)}</div>
        </div>
      )}
    </>
  );
}
