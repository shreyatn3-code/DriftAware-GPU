import manifestRaw from '../data/manifest.json';
import type { DataManifest } from '../types/research';

export function validateManifest(raw: unknown): DataManifest {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Manifest payload is missing or not an object.');
  }
  const m = raw as Partial<DataManifest>;
  if (!m.schema_version || !m.project || !m.exported_at_utc) {
    throw new Error('Manifest is missing required header metadata.');
  }
  if (!m.validated_counts || !m.hardware_metadata || !m.experiments_metadata) {
    throw new Error('Manifest is missing validated_counts, hardware_metadata, or experiments_metadata.');
  }
  if (!Array.isArray(m.sources) || m.sources.length === 0) {
    throw new Error('Manifest contains no verified source file entries.');
  }
  if (m.validated_counts.raw_timing_rows <= 0 || m.validated_counts.raw_repeat_rows <= 0) {
    throw new Error('Manifest reports invalid raw GPU row counts.');
  }
  return m as DataManifest;
}

export function loadValidatedManifest(): DataManifest {
  return validateManifest(manifestRaw);
}

export async function loadJsonBundle<T>(bundleName: string): Promise<T> {
  switch (bundleName) {
    case 'manifest.json':
      return (await import('../data/manifest.json')).default as T;
    case 'host_overhead.json':
      return (await import('../data/host_overhead.json')).default as T;
    case 'replay_results.json':
      return (await import('../data/replay_results.json')).default as T;
    case 'f3_ablations.json':
      return (await import('../data/f3_ablations.json')).default as T;
    case 'raw_timings_summary.json':
      return (await import('../data/raw_timings_summary.json')).default as T;
    case 'histograms_phase2.json':
      return (await import('../data/histograms_phase2.json')).default as T;
    case 'reconstructed_timelines.json':
      return (await import('../data/reconstructed_timelines.json')).default as T;
    default:
      throw new Error(`Unknown exported data bundle: ${bundleName}`);
  }
}
