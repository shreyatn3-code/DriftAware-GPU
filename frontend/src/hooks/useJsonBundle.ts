import { useEffect, useRef, useState } from 'react';
import { loadJsonBundle } from '../services/dataService';
import type { DataLoadState } from '../types/research';

/**
 * Lazy-loads one of the five exported JSON data bundles by filename.
 * Deduplicates concurrent requests: only one fetch per bundle name.
 */
const cache = new Map<string, unknown>();
const inflight = new Map<string, Promise<unknown>>();

export function useJsonBundle<T>(bundleName: string): DataLoadState<T> {
  const [state, setState] = useState<DataLoadState<T>>(() => {
    const cached = cache.get(bundleName);
    if (cached !== undefined) {
      return { status: 'ready', data: cached as T, error: null };
    }
    return { status: 'loading', data: null, error: null };
  });

  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => {
    if (cache.has(bundleName)) {
      const cached = cache.get(bundleName) as T;
      setState({ status: 'ready', data: cached, error: null });
      return;
    }

    let promise = inflight.get(bundleName);
    if (!promise) {
      promise = loadJsonBundle<T>(bundleName).then((data) => {
        cache.set(bundleName, data);
        inflight.delete(bundleName);
        return data;
      });
      inflight.set(bundleName, promise);
    }

    promise
      .then((data) => {
        if (mounted.current) {
          setState({ status: 'ready', data: data as T, error: null });
        }
      })
      .catch((err: unknown) => {
        if (mounted.current) {
          setState({
            status: 'error',
            data: null,
            error: err instanceof Error ? err.message : `Failed to load ${bundleName}`,
          });
        }
      });
  }, [bundleName]);

  return state;
}
