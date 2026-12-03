import { EmptyState } from '../components/EmptyState';
import { SectionHeader } from '../components/SectionHeader';
import type { NavDestination } from '../types/research';

interface PlaceholderPageProps {
  destination: NavDestination;
}

export function PlaceholderPage({ destination }: PlaceholderPageProps) {
  return (
    <div className="space-y-6">
      <SectionHeader
        title={destination.label}
        description={destination.description}
      />
      <EmptyState
        title={`${destination.label} — Coming in a later phase`}
        description="This page is scaffolded in the Phase 1 navigation shell. Charts and interactive views will be wired to the verified JSON bundles in frontend/src/data/ during Phases 2–4."
      />
    </div>
  );
}
