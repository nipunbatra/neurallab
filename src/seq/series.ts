/** One-dimensional series for the forecasting lab, and the bookkeeping that keeps the future out of training. */
import { RNG } from '../engine/rng';

export type SeriesKind = 'sines' | 'trend' | 'ar2' | 'chirp' | 'echo' | 'power';

export interface Series {
  values: Float64Array;
  /** Steps in one season, used by the seasonal baseline and as a hint for the window. */
  season: number;
  unit: string;
  stepName: string;
}

export const SERIES: { value: SeriesKind; label: string; about: string }[] = [
  { value: 'sines', label: 'Two sine waves', about: 'Periods of 24 and 65 steps plus noise. No single season repeats exactly.' },
  { value: 'trend', label: 'Trend and season', about: 'A steady climb plus a 24-step season. The test part lies higher than the training part, so the network must predict values it rarely or never saw.' },
  { value: 'ar2', label: 'Damped random oscillation', about: 'Each value depends on the two before it plus fresh noise, an AR(2) process. Even a perfect model cannot see far ahead.' },
  { value: 'chirp', label: 'Rising frequency', about: 'A wave that oscillates faster and faster, so the test part moves differently from the training part.' },
  { value: 'echo', label: 'Echo after 20 steps', about: 'Random noise that returns 20 steps later. Only a model that remembers 20 steps can predict it.' },
  { value: 'power', label: 'Household electricity', about: 'Real hourly power use of one house in France during 2009.' },
];

export function makeSeries(kind: Exclude<SeriesKind, 'power'>, n: number, noise: number, seed: number): Series {
  const r = new RNG(seed).fork('series');
  const v = new Float64Array(n);
  const e = () => noise * r.normal();
  let season = 24;
  if (kind === 'sines') for (let t = 0; t < n; t++) v[t] = Math.sin((2 * Math.PI * t) / 24) + 0.6 * Math.sin((2 * Math.PI * t) / 65 + 1) + e();
  else if (kind === 'trend') for (let t = 0; t < n; t++) v[t] = (3 * t) / n + 0.7 * Math.sin((2 * Math.PI * t) / 24) + 0.25 * Math.sin((4 * Math.PI * t) / 24 + 0.8) + e();
  else if (kind === 'ar2') {
    // Complex roots of modulus 0.97 and angle 2π/18 give a wandering cycle of about 18 steps.
    const rho = 0.97;
    const a = 2 * rho * Math.cos((2 * Math.PI) / 18);
    const b = -rho * rho;
    const s = 0.08 + noise;
    let p = 0;
    let q = 0;
    for (let t = -200; t < n; t++) {
      const x = a * p + b * q + s * r.normal();
      q = p;
      p = x;
      if (t >= 0) v[t] = x;
    }
    season = 18;
  } else if (kind === 'chirp') {
    // Instantaneous period falls from 48 steps to 16.
    let phase = 0;
    for (let t = 0; t < n; t++) {
      v[t] = Math.sin(phase) + e();
      phase += 2 * Math.PI * (1 / 48 + (1 / 16 - 1 / 48) * (t / n));
    }
  } else {
    season = 20;
    for (let t = 0; t < n; t++) v[t] = (t >= 20 ? 0.9 * v[t - 20] : 0) + (t >= 20 ? Math.sqrt(1 - 0.81) : 1) * r.normal();
  }
  return { values: v, season, unit: '', stepName: 'step' };
}

export interface Split { train: number; val: number; n: number }

/** Oldest part for training, then validation, then test. `train` and `val` are the end indices. */
export function chronologicalSplit(n: number): Split {
  return { train: Math.floor(n * 0.7), val: Math.floor(n * 0.85), n };
}

/** Mean and standard deviation of the training part only. */
export function fitScaler(v: ArrayLike<number>, end: number): { mean: number; sd: number } {
  let m = 0;
  for (let i = 0; i < end; i++) m += v[i] / end;
  let s = 0;
  for (let i = 0; i < end; i++) s += (v[i] - m) ** 2 / end;
  return { mean: m, sd: Math.sqrt(s) || 1 };
}

/** First index a target may have in a part of the split: its whole window must exist, but may reach back into the part before. */
export const targetRange = (s: Split, part: 'train' | 'val' | 'test', L: number): [number, number] =>
  part === 'train' ? [L, s.train] : part === 'val' ? [Math.max(L, s.train), s.val] : [Math.max(L, s.val), s.n];

/** Evenly spaced integers in [a, b), at most `count`. */
export function spread(a: number, b: number, count: number): number[] {
  const n = Math.max(0, b - a);
  if (n <= count) return Array.from({ length: n }, (_, i) => a + i);
  return Array.from({ length: count }, (_, i) => a + Math.floor((i * (n - 1)) / Math.max(1, count - 1)));
}

/** Repeats the last value. */
export const persistence = (v: ArrayLike<number>, origin: number, H: number) => new Float64Array(H).fill(v[origin - 1]);
/** Repeats the last full season. */
export const seasonalNaive = (v: ArrayLike<number>, origin: number, H: number, season: number) =>
  Float64Array.from({ length: H }, (_, h) => v[origin - season + (h % season)] ?? v[origin - 1]);
