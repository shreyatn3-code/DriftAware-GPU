import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { CaveatBanner } from './components/CaveatBanner';
import { useManifest } from './hooks/useManifest';
import { DashboardLayout } from './layouts/DashboardLayout';
import { NAV_DESTINATIONS } from './layouts/Sidebar';
import { OverviewPage } from './pages/OverviewPage';
import { WorkloadMonitorPage } from './pages/WorkloadMonitorPage';
import { DriftDetectionPage } from './pages/DriftDetectionPage';
import { AdaptiveControllerPage } from './pages/AdaptiveControllerPage';
import { GPUExecutionPage } from './pages/GPUExecutionPage';
import { PerformanceLabPage } from './pages/PerformanceLabPage';
import { ExperimentComparisonPage } from './pages/ExperimentComparisonPage';
import { ResearchInsightsPage } from './pages/ResearchInsightsPage';
import { PlaceholderPage } from './pages/PlaceholderPage';
import type { PageId } from './types/research';

export function App() {
  const [activePage, setActivePage] = useState<PageId>('overview');
  const manifestState = useManifest();

  const currentDest =
    NAV_DESTINATIONS.find((d) => d.id === activePage) ?? NAV_DESTINATIONS[0];

  return (
    <DashboardLayout
      activePage={activePage}
      onSelectPage={setActivePage}
      manifest={manifestState.data}
    >
      {manifestState.status === 'error' || !manifestState.data ? (
        <CaveatBanner
          severity="limitation"
          title="Manifest Validation Error"
          message={
            manifestState.error ??
            'Could not validate frontend/src/data/manifest.json. Re-run scripts/export_frontend_data.py.'
          }
        />
      ) : (
        <AnimatePresence mode="wait">
          <motion.div
            key={activePage}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.16 }}
          >
            {activePage === 'overview' ? (
              <OverviewPage manifest={manifestState.data} />
            ) : activePage === 'workload-monitor' ? (
              <WorkloadMonitorPage />
            ) : activePage === 'drift-detection' ? (
              <DriftDetectionPage />
            ) : activePage === 'adaptive-controller' ? (
              <AdaptiveControllerPage />
            ) : activePage === 'gpu-execution' ? (
              <GPUExecutionPage manifest={manifestState.data} />
            ) : activePage === 'performance-lab' ? (
              <PerformanceLabPage manifest={manifestState.data} />
            ) : activePage === 'experiment-comparison' ? (
              <ExperimentComparisonPage />
            ) : activePage === 'research-insights' ? (
              <ResearchInsightsPage manifest={manifestState.data} />
            ) : (
              <PlaceholderPage destination={currentDest} />
            )}
          </motion.div>
        </AnimatePresence>
      )}
    </DashboardLayout>
  );
}

export default App;
