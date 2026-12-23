/** Markov chain Monte Carlo on 2-D targets, with the diagnostics needed to judge a run. */
import { RNG } from '../engine/rng';
import type { Target } from './targets';

export type SamplerKind = 'mh' | 'hmc' | 'gibbs';
export interface SamplerConfig {
  kind: SamplerKind;
  /** Metropolis–Hastings: standard deviation of the proposal. */
  scale: number;
  /** HMC: leapfrog step size and number of steps. */
  eps: number;
  steps: number;
}

export interface Move {
  x: [number, number];
  accepted: boolean;
  proposal: [number, number];
  /** HMC: every leapfrog position, starting at the old state. Gibbs: the two axis moves. */
  path?: [number, number][];
  /** HMC: total energy at the end minus the start. Zero for a perfect integrator. */
  dH?: number;
}

/** One leapfrog trajectory with unit mass. H = −log p(q) + |p|²/2. */
export function leapfrog(t: Target, q0: [number, number], p0: [number, number], eps: number, L: number): { path: [number, number][]; p: [number, number]; dH: number } {
  const g = new Float64Array(2);
  let [x, y] = q0;
  let [px, py] = p0;
  const H0 = -t.logp(x, y) + 0.5 * (px * px + py * py);
  const path: [number, number][] = [[x, y]];
  t.grad(x, y, g);
  for (let i = 0; i < L; i++) {
    px += 0.5 * eps * g[0];
    py += 0.5 * eps * g[1];
    x += eps * px;
    y += eps * py;
    t.grad(x, y, g);
    px += 0.5 * eps * g[0];
    py += 0.5 * eps * g[1];
    path.push([x, y]);
  }
  return { path, p: [px, py], dH: -t.logp(x, y) + 0.5 * (px * px + py * py) - H0 };
}

export function move(t: Target, c: SamplerConfig, x: [number, number], r: RNG): Move {
  if (c.kind === 'mh') {
    const prop: [number, number] = [x[0] + c.scale * r.normal(), x[1] + c.scale * r.normal()];
    const ok = Math.log(r.next()) < t.logp(...prop) - t.logp(...x);
    return { x: ok ? prop : x, accepted: ok, proposal: prop };
  }
  if (c.kind === 'hmc') {
    const f = leapfrog(t, x, [r.normal(), r.normal()], c.eps, c.steps);
    const end = f.path[f.path.length - 1];
    const ok = Number.isFinite(f.dH) && Math.log(r.next()) < -f.dH;
    return { x: ok ? end : x, accepted: ok, proposal: end, path: f.path, dH: f.dH };
  }
  // Gibbs: each coordinate from its exact conditional. Closed form only for the Gaussian target.
  if (t.config.kind !== 'gaussian') throw new Error('Gibbs sampling here needs the Gaussian target, whose conditionals are known exactly.');
  const rho = t.config.shape;
  const sd = Math.sqrt(t.cov[0]);
  const cs = sd * Math.sqrt(1 - rho * rho);
  const nx = rho * x[1] + cs * r.normal();
  const ny = rho * nx + cs * r.normal();
  return { x: [nx, ny], accepted: true, proposal: [nx, ny], path: [x, [nx, x[1]], [nx, ny]] };
}

/** Sample autocorrelation at lags 0..maxLag (normalised by n, the standard biased estimator). */
export function autocorrelation(v: ArrayLike<number>, maxLag: number): Float64Array {
  const n = v.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += v[i] / n;
  const out = new Float64Array(Math.min(maxLag, n - 1) + 1);
  for (let k = 0; k < out.length; k++) {
    let s = 0;
    for (let i = 0; i + k < n; i++) s += (v[i] - m) * (v[i + k] - m);
    out[k] = s / n;
  }
  const v0 = out[0];
  if (v0 > 0) for (let k = 0; k < out.length; k++) out[k] /= v0;
  return out;
}

const variance = (v: ArrayLike<number>) => {
  const n = v.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += v[i] / n;
  let s = 0;
  for (let i = 0; i < n; i++) s += (v[i] - m) ** 2;
  return { mean: m, var: s / (n - 1) };
};

const halves = (chains: ArrayLike<number>[]) => chains.flatMap((c) => {
  const v = Float64Array.from(c);
  const h = v.length >> 1;
  return h > 1 ? [v.subarray(0, h), v.subarray(v.length - h)] : [];
});

/** Split R-hat (Gelman et al., BDA3): near 1 when every half-chain has seen the same distribution. */
export function splitRhat(chains: ArrayLike<number>[]): number {
  const cs = halves(chains);
  if (cs.length < 2) return NaN;
  const n = cs[0].length;
  const st = cs.map(variance);
  const W = st.reduce((a, s) => a + s.var, 0) / cs.length;
  const B = n * variance(st.map((s) => s.mean)).var;
  return Math.sqrt(((n - 1) / n) * 1 + B / (n * W));
}

/**
 * Effective sample size over split chains: combined autocorrelation, summed with
 * Geyer's initial monotone positive sequence, as in Stan (without rank normalisation).
 */
export function effectiveSampleSize(chains: ArrayLike<number>[]): number {
  const cs = halves(chains);
  if (cs.length === 0) return NaN;
  const m = cs.length;
  const n = cs[0].length;
  const st = cs.map(variance);
  const W = st.reduce((a, s) => a + s.var, 0) / m;
  if (!(W > 0)) return NaN;
  const B = m > 1 ? variance(st.map((s) => s.mean)).var : 0; // B / n in BDA3's notation
  const plus = ((n - 1) / n) * W + B;
  const maxLag = Math.min(n - 1, 2000);
  const acov = cs.map((c, i) => autocorrelation(c, maxLag).map((v) => (v * st[i].var * (n - 1)) / n));
  const rho = (k: number) => {
    let a = 0;
    for (const c of acov) a += c[k] / m;
    return 1 - (W - (a * n) / (n - 1)) / plus;
  };
  let sum = 0;
  let last = Infinity;
  for (let k = 0; 2 * k + 1 <= maxLag; k++) {
    const pair = (k === 0 ? 1 : rho(2 * k)) + rho(2 * k + 1);
    if (!(pair > 0)) break;
    last = Math.min(last, pair);
    sum += last;
  }
  const tau = Math.max(-1 + 2 * sum, 1 / Math.log10(m * n));
  return (m * n) / tau;
}

export interface McPoint { n: number; rmse: number; estimate: number }
/**
 * Plain Monte Carlo estimate of P(inside) at growing sample sizes. `rmse` is measured over
 * `reps` independent repeats, to be compared with the theoretical √(p(1 − p)/n).
 */
export function monteCarloError(draw: (r: RNG) => boolean, truth: number, sizes: number[], reps: number, seed: number): McPoint[] {
  const acc = sizes.map(() => 0);
  const first = sizes.map(() => 0);
  for (let j = 0; j < reps; j++) {
    const r = new RNG(seed * 1000 + j);
    let hit = 0;
    let i = 0;
    sizes.forEach((n, s) => {
      for (; i < n; i++) if (draw(r)) hit++;
      acc[s] += (hit / n - truth) ** 2 / reps;
      if (j === 0) first[s] = hit / n;
    });
  }
  return sizes.map((n, s) => ({ n, rmse: Math.sqrt(acc[s]), estimate: first[s] }));
}
