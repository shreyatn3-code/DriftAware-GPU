import { useMemo } from 'react';
import { loadValidatedManifest } from '../services/dataService';
import type { DataLoadState, DataManifest } from '../types/research';

export function useManifest(): DataLoadState<DataManifest> {
  return useMemo(() => {
    try {
      const data = loadValidatedManifest();
      return { status: 'ready', data, error: null };
    } catch (err) {
      return {
        status: 'error',
        data: null,
        error: err instanceof Error ? err.message : 'Failed to validate data manifest.',
      };
    }
  }, []);
}
