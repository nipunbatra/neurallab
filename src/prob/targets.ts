/** Two-dimensional target densities, all normalised, with exact samplers. log Z = 0, so every ELBO must stay at or below zero. */
import type { RNG } from '../engine/rng';

export type TargetKind = 'gaussian' | 'banana' | 'bimodal';
export interface TargetConfig {
  kind: TargetKind;
  /** gaussian: correlation. banana: curvature. bimodal: half-distance between the modes. */
  shape: number;
}
export const TARGETS: { value: TargetKind; label: string; shape: string; min: number; max: number; start: number; about: string }[] = [
  { value: 'gaussian', label: 'Correlated Gaussian', shape: 'Correlation', min: 0, max: 0.99, start: 0.9, about: 'One narrow ridge. Its axes do not line up with the coordinates.' },
  { value: 'banana', label: 'Banana', shape: 'Curvature', min: 0, max: 1, start: 0.5, about: 'A curved ridge: the second coordinate follows the square of the first.' },
  { value: 'bimodal', label: 'Two modes', shape: 'Half-distance between modes', min: 0, max: 3, start: 1.6, about: 'Two equal bumps with a low-probability gap between them.' },
];
export const TARGET_DOMAIN = { x0: -4, x1: 4, y0: -4, y1: 4 };

export interface Target {
  config: TargetConfig;
  logp(x: number, y: number): number;
  /** Writes the gradient of logp into `out`. */
  grad(x: number, y: number, out: Float64Array): void;
  sample(r: RNG): [number, number];
  mean: [number, number];
  /** Exact covariance: xx, xy, yy. */
  cov: [number, number, number];
}

const LOG2PI = Math.log(2 * Math.PI);
export const BANANA_SX = 1.3;
export const BANANA_SY = 0.45;
export const MODE_SD = 0.6;

export function makeTarget(config: TargetConfig): Target {
  const q = config.shape;
  if (config.kind === 'gaussian') {
    const v = 1.3 ** 2;
    const det = v * v * (1 - q * q);
    const a = v / det;
    const b = (-q * v) / det;
    const base = -LOG2PI - 0.5 * Math.log(det);
    return {
      config, mean: [0, 0], cov: [v, q * v, v],
      logp: (x, y) => base - 0.5 * (a * x * x + 2 * b * x * y + a * y * y),
      grad: (x, y, o) => { o[0] = -(a * x + b * y); o[1] = -(b * x + a * y); },
      sample: (r) => { const u = r.normal(); const w = r.normal(); return [1.3 * u, 1.3 * (q * u + Math.sqrt(1 - q * q) * w)]; },
    };
  }
  if (config.kind === 'banana') {
    const s2 = BANANA_SX ** 2;
    const t2 = BANANA_SY ** 2;
    // y | x ~ N(q (x² − s²), t²): the bend has unit Jacobian, so the density stays normalised.
    const m = (x: number) => q * (x * x - s2);
    const base = -LOG2PI - Math.log(BANANA_SX * BANANA_SY);
    return {
      config, mean: [0, 0], cov: [s2, 0, t2 + 2 * q * q * s2 * s2],
      logp: (x, y) => base - 0.5 * ((x * x) / s2 + (y - m(x)) ** 2 / t2),
      grad: (x, y, o) => { const e = (y - m(x)) / t2; o[0] = -x / s2 + e * 2 * q * x; o[1] = -e; },
      sample: (r) => { const x = BANANA_SX * r.normal(); return [x, m(x) + BANANA_SY * r.normal()]; },
    };
  }
  const s2 = MODE_SD ** 2;
  const base = -LOG2PI - Math.log(s2) - Math.LN2;
  const parts = (x: number, y: number) => {
    const u = -0.5 * ((x - q) ** 2 + (y - q) ** 2) / s2;
    const w = -0.5 * ((x + q) ** 2 + (y + q) ** 2) / s2;
    const mx = Math.max(u, w);
    const eu = Math.exp(u - mx);
    const ew = Math.exp(w - mx);
    return { lse: mx + Math.log(eu + ew), pu: eu / (eu + ew) };
  };
  return {
    config, mean: [0, 0], cov: [s2 + q * q, q * q, s2 + q * q],
    logp: (x, y) => base + parts(x, y).lse,
    grad: (x, y, o) => { const c = q * (2 * parts(x, y).pu - 1); o[0] = -(x - c) / s2; o[1] = -(y - c) / s2; },
    sample: (r) => { const c = r.next() < 0.5 ? q : -q; return [c + MODE_SD * r.normal(), c + MODE_SD * r.normal()]; },
  };
}

/** Density on a G×G grid, top row first. */
export function densityGrid(t: Target, G: number, D = TARGET_DOMAIN): Float64Array {
  const f = new Float64Array(G * G);
  for (let r = 0; r < G; r++)
    for (let c = 0; c < G; c++) f[r * G + c] = Math.exp(t.logp(D.x0 + ((c + 0.5) / G) * (D.x1 - D.x0), D.y1 - ((r + 0.5) / G) * (D.y1 - D.y0)));
  return f;
}
