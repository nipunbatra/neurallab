export function fmt(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '–';
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞';
  if (v === 0) return '0';
  const a = Math.abs(v);
  const s = a >= 10000 || a < 0.001 ? v.toExponential(Math.max(0, digits - 2)).replace('e+', 'e') : a >= 100 ? v.toFixed(Math.max(0, digits - 2)) : a >= 10 ? v.toFixed(Math.max(0, digits - 1)) : v.toFixed(digits);
  return s.replace('-', '−');
}
export const pct = (v: number, d = 1): string => (Number.isFinite(v) ? `${(v * 100).toFixed(d)}%` : '–');
export const int = (v: number): string => Math.round(v).toLocaleString('en-US');
export function compact(v: number): string {
  if (v < 10000) return int(v);
  if (v < 1e6) return `${(v / 1e3).toFixed(v < 1e5 ? 1 : 0)}K`;
  if (v < 1e9) return `${(v / 1e6).toFixed(v < 1e8 ? 1 : 0)}M`;
  return `${(v / 1e9).toFixed(1)}B`;
}
export function duration(ms: number): string {
  if (ms < 1000) return `${ms.toFixed(0)} ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)} s`;
  return `${Math.floor(ms / 60000)} min ${Math.round((ms % 60000) / 1000)} s`;
}
export const plural = (n: number, one: string, many = `${one}s`): string => `${int(n)} ${n === 1 ? one : many}`;

/** Round tick positions covering [lo, hi]. */
export function ticks(lo: number, hi: number, count = 5): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / count;
  const p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => (hi - lo) / s <= count + 0.5) ?? 10 * p;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}
export function tickLabel(v: number): string {
  if (v === 0) return '0';
  const a = Math.abs(v);
  const s = a >= 10000 ? compact(a) : a < 0.001 ? a.toExponential(0) : String(+a.toPrecision(4));
  return v < 0 ? `−${s}` : s;
}

/** A number with n significant digits, so small values never collapse to 0.00. */
export function sig(v: number, n = 2): string {
  if (!Number.isFinite(v)) return '–';
  if (v === 0) return '0';
  const a = Math.abs(v);
  const s = a < 1e-4 || a >= 1e5 ? v.toExponential(n - 1) : String(+v.toPrecision(n));
  return s.replaceAll('-', '−').replace('e+', 'e');
}
