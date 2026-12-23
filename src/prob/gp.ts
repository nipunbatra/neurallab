/** Gaussian processes with composite kernels, analytic hyperparameter gradients, and greedy sensor placement. */
import { kernel, type KernelConfig } from '../classical';
import { cholLogDet, cholSolve, cholesky, dot, forwardSub, inverseSPD, matVec, type Vec } from '../engine/linalg';
import type { RNG } from '../engine/rng';

export type GpKind = 'rbf' | 'matern32' | 'matern52' | 'periodic' | 'rq' | 'linear';
export const GP_KERNELS: { value: GpKind; label: string }[] = [
  { value: 'rbf', label: 'Squared exponential (RBF)' },
  { value: 'matern32', label: 'Matérn 3/2' },
  { value: 'matern52', label: 'Matérn 5/2' },
  { value: 'periodic', label: 'Periodic' },
  { value: 'rq', label: 'Rational quadratic' },
  { value: 'linear', label: 'Linear' },
];
export interface Part { kind: GpKind; length: number; variance: number; period: number }
export interface GpSpec {
  a: Part;
  op: 'none' | 'add' | 'mul';
  b: Part;
  noise: number;
}

const cfg = (p: Part): KernelConfig => ({ kind: p.kind, length: p.length, variance: p.variance, period: p.period });
const part = (p: Part, A: ArrayLike<number>, i: number, B: ArrayLike<number>, j: number, d: number) => kernel(cfg(p), A, i, B, j, d);

export function gpKernel(s: GpSpec, A: ArrayLike<number>, i: number, B: ArrayLike<number>, j: number, d: number): number {
  const u = part(s.a, A, i, B, j, d);
  return s.op === 'none' ? u : s.op === 'add' ? u + part(s.b, A, i, B, j, d) : u * part(s.b, A, i, B, j, d);
}
export function gpMatrix(s: GpSpec, A: ArrayLike<number>, B: ArrayLike<number>, d: number): Vec {
  const n = A.length / d;
  const m = B.length / d;
  const K = new Float64Array(n * m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) K[i * m + j] = gpKernel(s, A, i, B, j, d);
  return K;
}

/** ∂k/∂log ℓ and ∂k/∂log p for one part. ∂k/∂log variance is k itself. */
function partGrad(p: Part, A: ArrayLike<number>, i: number, B: ArrayLike<number>, j: number, d: number): { dl: number; dp: number } {
  const { kind, length: l, variance: v } = p;
  let r2 = 0;
  let xy = 0;
  for (let k = 0; k < d; k++) {
    const a = A[i * d + k];
    const b = B[j * d + k];
    r2 += (a - b) ** 2;
    xy += a * b;
  }
  const r = Math.sqrt(r2);
  switch (kind) {
    case 'rbf': return { dl: (v * Math.exp(-r2 / (2 * l * l)) * r2) / (l * l), dp: 0 };
    case 'matern32': { const s = (Math.sqrt(3) * r) / l; return { dl: v * s * s * Math.exp(-s), dp: 0 }; }
    case 'matern52': { const s = (Math.sqrt(5) * r) / l; return { dl: (v * Math.exp(-s) * s * s * (1 + s)) / 3, dp: 0 }; }
    case 'rq': { const u = r2 / (2 * l * l); return { dl: (2 * v * u) / (1 + u) ** 2, dp: 0 }; }
    case 'linear': return { dl: (-2 * v * xy) / (l * l), dp: 0 };
    case 'periodic': {
      const q = (Math.PI * r) / p.period;
      const s = Math.sin(q);
      const k = v * Math.exp((-2 * s * s) / (l * l));
      return { dl: (4 * k * s * s) / (l * l), dp: (4 * k * s * Math.cos(q) * q) / (l * l) };
    }
  }
}

export interface Hyper { key: string; label: string }
/** Hyperparameters that this kernel actually uses, in a fixed order. */
export function hypers(s: GpSpec): Hyper[] {
  const one = (id: 'a' | 'b', p: Part, n: string): Hyper[] => [
    { key: `${id}.length`, label: `length scale${n}` },
    // In a product the two variances multiply, so only the first is free.
    ...(id === 'b' && s.op === 'mul' ? [] : [{ key: `${id}.variance`, label: `variance${n}` }]),
    ...(p.kind === 'periodic' ? [{ key: `${id}.period`, label: `period${n}` }] : []),
  ];
  return [...one('a', s.a, s.op === 'none' ? '' : ' 1'), ...(s.op === 'none' ? [] : one('b', s.b, ' 2')), { key: 'noise', label: 'noise' }];
}
export function getHyper(s: GpSpec, key: string): number {
  if (key === 'noise') return s.noise;
  const [id, f] = key.split('.') as ['a' | 'b', 'length' | 'variance' | 'period'];
  return s[id][f];
}
export function setHyper(s: GpSpec, key: string, v: number): GpSpec {
  if (key === 'noise') return { ...s, noise: v };
  const [id, f] = key.split('.') as ['a' | 'b', 'length' | 'variance' | 'period'];
  return { ...s, [id]: { ...s[id], [f]: v } };
}

export interface GpFit {
  spec: GpSpec;
  n: number;
  L: Vec;
  alpha: Vec;
  logMarginal: number;
  /** Data-fit and complexity parts: logMarginal = fit + complexity + constant. */
  fit: number;
  complexity: number;
  predict(Z: ArrayLike<number>): { mean: Vec; variance: Vec };
  posterior(Z: ArrayLike<number>): { mean: Vec; cov: Vec };
}

/** Zero-mean GP. `variance` is the uncertainty of the function; add noise² for a new observation. */
export function gpFit(s: GpSpec, X: ArrayLike<number>, d: number, y: ArrayLike<number>): GpFit {
  const n = y.length;
  const K = gpMatrix(s, X, X, d);
  for (let i = 0; i < n; i++) K[i * n + i] += s.noise ** 2;
  const L = n ? cholesky(K, n).L : new Float64Array(0);
  const alpha = cholSolve(L, n, y);
  const fit = -0.5 * dot(alpha, y);
  const complexity = -0.5 * cholLogDet(L, n);
  const cross = (Z: ArrayLike<number>, i: number) => {
    const k = new Float64Array(n);
    for (let j = 0; j < n; j++) k[j] = gpKernel(s, Z, i, X, j, d);
    return k;
  };
  return {
    spec: s, n, L, alpha, fit, complexity, logMarginal: fit + complexity - 0.5 * n * Math.log(2 * Math.PI),
    predict: (Z) => {
      const m = Z.length / d;
      const mean = new Float64Array(m);
      const variance = new Float64Array(m);
      for (let i = 0; i < m; i++) {
        const k = cross(Z, i);
        mean[i] = dot(k, alpha);
        const v = forwardSub(L, n, k);
        variance[i] = Math.max(0, gpKernel(s, Z, i, Z, i, d) - dot(v, v));
      }
      return { mean, variance };
    },
    posterior: (Z) => {
      const m = Z.length / d;
      const cov = gpMatrix(s, Z, Z, d);
      const mean = new Float64Array(m);
      const V: Vec[] = [];
      for (let i = 0; i < m; i++) {
        const k = cross(Z, i);
        mean[i] = dot(k, alpha);
        V.push(forwardSub(L, n, k));
      }
      for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) cov[i * m + j] -= dot(V[i], V[j]);
      return { mean, cov };
    },
  };
}

/** log p(y) and its gradient with respect to the log of each hyperparameter: ½ tr((ααᵀ − K⁻¹) ∂K/∂log θ). */
export function gpGradient(s: GpSpec, X: ArrayLike<number>, d: number, y: ArrayLike<number>): { value: number; grad: Vec; keys: string[] } {
  const n = y.length;
  const f = gpFit(s, X, d, y);
  const keys = hypers(s).map((h) => h.key);
  const Ki = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    const e = new Float64Array(n);
    e[j] = 1;
    Ki.set(cholSolve(f.L, n, e), j * n);
  }
  const g = Object.fromEntries(keys.map((k) => [k, 0])) as Record<string, number>;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const w = 0.5 * (f.alpha[i] * f.alpha[j] - Ki[i * n + j]);
      const ka = part(s.a, X, i, X, j, d);
      const kb = s.op === 'none' ? 0 : part(s.b, X, i, X, j, d);
      const ca = s.op === 'mul' ? kb : 1;
      const cb = s.op === 'mul' ? ka : 1;
      const ga = partGrad(s.a, X, i, X, j, d);
      g['a.length'] += w * ga.dl * ca;
      g['a.variance'] += w * ka * ca;
      if (s.a.kind === 'periodic') g['a.period'] += w * ga.dp * ca;
      if (s.op !== 'none') {
        const gb = partGrad(s.b, X, i, X, j, d);
        g['b.length'] += w * gb.dl * cb;
        if (s.op === 'add') g['b.variance'] += w * kb;
        if (s.b.kind === 'periodic') g['b.period'] += w * gb.dp * cb;
      }
      if (i === j) g.noise += w * 2 * s.noise ** 2;
    }
  return { value: f.logMarginal, grad: Float64Array.from(keys, (k) => g[k]), keys };
}

const BOUND = [Math.log(0.01), Math.log(100)];

/**
 * Maximises the log marginal likelihood over log-hyperparameters with BFGS and a backtracking line search.
 * Returns every accepted iterate, so the climb can be drawn. It finds a local optimum near the start.
 */
export function gpOptimise(s0: GpSpec, X: ArrayLike<number>, d: number, y: ArrayLike<number>, maxIt = 60, fixed: string[] = []): { path: { spec: GpSpec; value: number }[]; converged: boolean } {
  const keys = hypers(s0).map((h) => h.key).filter((k) => !fixed.includes(k));
  const at = (t: Vec) => keys.reduce((s, k, i) => setHyper(s, k, Math.exp(t[i])), s0);
  const evaluate = (t: Vec) => {
    const r = gpGradient(at(t), X, d, y);
    return { f: -r.value, g: Float64Array.from(keys, (k) => -r.grad[r.keys.indexOf(k)]) };
  };
  const m = keys.length;
  let t = Float64Array.from(keys, (k) => Math.log(getHyper(s0, k)));
  let cur = evaluate(t);
  const path = [{ spec: s0, value: -cur.f }];
  let H = new Float64Array(m * m);
  const eye = () => { H = new Float64Array(m * m); for (let i = 0; i < m; i++) H[i * m + i] = 1; };
  eye();
  let converged = false;
  for (let it = 0; it < maxIt; it++) {
    if (Math.max(...cur.g.map(Math.abs)) < 1e-4) { converged = true; break; }
    let p = matVec(H, m, m, cur.g).map((v) => -v);
    if (dot(p, cur.g) >= 0) { eye(); p = cur.g.map((v) => -v); }
    const big = Math.max(...p.map(Math.abs));
    if (big > 1) p = p.map((v) => v / big); // never change a hyperparameter by more than a factor e at once
    let step = 1;
    let next = cur;
    let nt = t;
    let ok = false;
    for (let k = 0; k < 25; k++, step /= 2) {
      nt = t.map((v, i) => Math.min(BOUND[1], Math.max(BOUND[0], v + step * p[i])));
      next = evaluate(nt);
      if (Number.isFinite(next.f) && next.f <= cur.f + 1e-4 * dot(cur.g, nt.map((v, i) => v - t[i]))) { ok = true; break; }
    }
    if (!ok) { converged = true; break; }
    const sk = nt.map((v, i) => v - t[i]);
    const yk = next.g.map((v, i) => v - cur.g[i]);
    const sy = dot(sk, yk);
    if (sy > 1e-12) {
      const Hy = matVec(H, m, m, yk);
      const yHy = dot(yk, Hy);
      for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) H[i * m + j] += ((1 + yHy / sy) * sk[i] * sk[j] - Hy[i] * sk[j] - sk[i] * Hy[j]) / sy;
    }
    const small = Math.abs(cur.f - next.f) < 1e-9;
    t = nt;
    cur = next;
    path.push({ spec: at(t), value: -cur.f });
    if (small) { converged = true; break; }
  }
  return { path, converged };
}

/** Draws from N(mean, cov) as mean + Lz. The same z with changing hyperparameters shows how the prior itself moves. */
export function sampleGaussian(mean: Vec, cov: Vec, z: ArrayLike<number>): Vec {
  const n = mean.length;
  const A = cov.slice();
  let tr = 0;
  for (let i = 0; i < n; i++) tr += A[i * n + i] / n;
  for (let i = 0; i < n; i++) A[i * n + i] += Math.max(1e-10, 1e-8 * tr);
  const { L } = cholesky(A, n);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = mean[i];
    for (let j = 0; j <= i; j++) s += L[i * n + j] * z[j];
    out[i] = s;
  }
  return out;
}

export const normals = (r: RNG, n: number): Vec => Float64Array.from({ length: n }, () => r.normal());

// ---- sensor placement ----------------------------------------------------

/** log marginal likelihood on a grid of (length scale, noise), rows from the largest noise down. */
export function evidenceSurface(s: GpSpec, X: ArrayLike<number>, d: number, y: ArrayLike<number>, lengths: ArrayLike<number>, noises: ArrayLike<number>): Vec {
  const out = new Float64Array(lengths.length * noises.length);
  for (let i = 0; i < noises.length; i++)
    for (let j = 0; j < lengths.length; j++)
      out[i * lengths.length + j] = gpFit({ ...s, a: { ...s.a, length: lengths[j] }, noise: noises[i] }, X, d, y).logMarginal;
  return out;
}

export type PlacementRule = 'variance' | 'mutual';

/**
 * Score of adding a sensor at each candidate, given the sensors already placed.
 * variance: predictive variance there, which equals maximising the entropy of the readings.
 * mutual: ½ log[var(y | placed) / var(y | all other unobserved candidates)] (Krause, Singh & Guestrin, 2008).
 * Neither uses the readings: for a GP with fixed hyperparameters, where to look does not depend on what was seen.
 */
export function placementScores(s: GpSpec, placed: ArrayLike<number>, cand: ArrayLike<number>, d: number, rule: PlacementRule): Vec {
  const m = cand.length / d;
  const n2 = s.noise ** 2;
  const { variance } = gpFit(s, placed, d, new Float64Array(placed.length / d)).predict(cand);
  if (rule === 'variance') return variance;
  const taken = new Set<number>();
  for (let i = 0; i < placed.length / d; i++)
    for (let c = 0; c < m; c++) {
      let q = 0;
      for (let k = 0; k < d; k++) q += (placed[i * d + k] - cand[c * d + k]) ** 2;
      if (q < 1e-12) taken.add(c);
    }
  const rest = Array.from({ length: m }, (_, i) => i).filter((i) => !taken.has(i));
  const R = Float64Array.from(rest.flatMap((i) => Array.from({ length: d }, (_, k) => cand[i * d + k])));
  const K = gpMatrix(s, R, R, d);
  const q = rest.length;
  for (let i = 0; i < q; i++) K[i * q + i] += n2;
  const P = inverseSPD(K, q);
  const out = new Float64Array(m).fill(-Infinity);
  // 1 / P[i,i] is the variance of reading i given every other remaining candidate's reading.
  rest.forEach((c, i) => (out[c] = 0.5 * Math.log((variance[c] + n2) * P[i * q + i])));
  return out;
}
