import { meanStd } from '../engine/metrics';

/** Mean curve and 95% confidence half-width across runs, over the x values every finished run shares. */
export function meanBand(runs: { x: ArrayLike<number>; y: ArrayLike<number> }[]): { x: number[]; y: number[]; band: number[] } {
  if (!runs.length) return { x: [], y: [], band: [] };
  const m = Math.min(...runs.map((r) => r.x.length));
  const ref = runs.find((r) => r.x.length === m)!;
  const x: number[] = [];
  const y: number[] = [];
  const band: number[] = [];
  for (let i = 0; i < m; i++) {
    const v = runs.map((r) => at(r.x, r.y, ref.x[i])).filter(Number.isFinite);
    if (!v.length) continue;
    const s = meanStd(v);
    x.push(ref.x[i]);
    y.push(s.mean);
    band.push(Number.isFinite(s.ci95) ? s.ci95 : 0);
  }
  return { x, y, band };
}

function at(x: ArrayLike<number>, y: ArrayLike<number>, v: number): number {
  let lo = 0;
  let hi = x.length - 1;
  if (v <= x[0]) return y[0];
  if (v >= x[hi]) return y[hi];
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (x[m] <= v) lo = m; else hi = m; }
  const t = (v - x[lo]) / (x[hi] - x[lo] || 1);
  return y[lo] + t * (y[hi] - y[lo]);
}

export const quantile = (v: ArrayLike<number>, q: number): number => {
  const s = Array.from(v).filter(Number.isFinite).sort((a, b) => a - b);
  if (!s.length) return NaN;
  const p = (s.length - 1) * q;
  const i = Math.floor(p);
  return s[i] + (p - i) * ((s[i + 1] ?? s[i]) - s[i]);
};
