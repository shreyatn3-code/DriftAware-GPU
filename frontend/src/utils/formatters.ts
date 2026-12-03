export function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

export function formatMs(value: number | null | undefined, decimals = 3): string {
  if (!isFiniteNumber(value)) return '—';
  return `${value.toFixed(decimals)} ms`;
}

export function formatPct(value: number | null | undefined, decimals = 2): string {
  if (!isFiniteNumber(value)) return '—';
  return `${value.toFixed(decimals)}%`;
}

export function formatCount(value: number | null | undefined): string {
  if (!isFiniteNumber(value)) return '—';
  return Math.round(value).toLocaleString('en-US');
}

export function formatConfidenceInterval(
  low: number | null | undefined,
  high: number | null | undefined,
  unit = 'ms',
  decimals = 3,
): string {
  if (!isFiniteNumber(low) || !isFiniteNumber(high)) return '—';
  const suffix = unit ? ` ${unit}` : '';
  return `[${low.toFixed(decimals)}, ${high.toFixed(decimals)}]${suffix}`;
}

export function formatUtcTimestamp(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toISOString().replace('T', ' ').replace(/\.\d+Z$/, ' UTC');
}
