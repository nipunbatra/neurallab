/** Bayesian linear regression on a fixed basis, with weights N(0, s²I) a priori and known noise σ. */
import { cholLogDet, cholSolve, cholesky, dot, forwardSub, gram, matTVec, type Vec } from '../engine/linalg';
import type { RNG } from '../engine/rng';

export type BasisKind = 'line' | 'poly' | 'rbf';
export interface Basis {
  kind: BasisKind;
  /** Polynomial degree, or the number of RBF bumps. */
  size: number;
  /** Width of each RBF bump. */
  width?: number;
  /** Interval the basis is laid out on. */
  lo: number;
  hi: number;
}

export function basisSize(b: Basis): number {
  return b.kind === 'line' ? 2 : b.size + 1;
}

/** Row-major [n, D] design matrix. Polynomials use x scaled to [−1, 1], which keeps the powers comparable. */
export function design(b: Basis, x: ArrayLike<number>): Vec {
  const n = x.length;
  const D = basisSize(b);
  const P = new Float64Array(n * D);
  const mid = (b.lo + b.hi) / 2;
  const half = (b.hi - b.lo) / 2;
  for (let i = 0; i < n; i++) {
    P[i * D] = 1;
    if (b.kind === 'line') P[i * D + 1] = x[i];
    else if (b.kind === 'poly') {
      const u = (x[i] - mid) / half;
      for (let j = 1; j < D; j++) P[i * D + j] = P[i * D + j - 1] * u;
    } else {
      const w = b.width ?? 1;
      for (let j = 1; j < D; j++) {
        const c = b.size === 1 ? mid : b.lo + ((j - 1) / (b.size - 1)) * (b.hi - b.lo);
        P[i * D + j] = Math.exp(-((x[i] - c) ** 2) / (2 * w * w));
      }
    }
  }
  return P;
}

export interface BlrPosterior {
  D: number;
  mean: Vec;
  /** Lower Cholesky factor of the posterior precision. */
  Lp: Vec;
  cov: Vec;
  logEvidence: number;
  /** Fit and complexity parts of the log evidence: logEvidence = fit + penalty. */
  fit: number;
  penalty: number;
  /** Predictive mean, and variance from not knowing the weights. Add σ² for the variance of a new observation. */
  predict(x: ArrayLike<number>): { mean: Vec; epistemic: Vec };
  /** One weight vector drawn from the posterior. */
  sample(r: RNG): Vec;
}

export function fitBlr(b: Basis, x: ArrayLike<number>, y: ArrayLike<number>, priorSd: number, sigma: number): BlrPosterior {
  const n = x.length;
  const D = basisSize(b);
  const P = design(b, x);
  const A = gram(P, n, D);
  const s2 = sigma * sigma;
  const a = 1 / (priorSd * priorSd);
  for (let i = 0; i < D * D; i++) A[i] /= s2;
  for (let j = 0; j < D; j++) A[j * D + j] += a;
  const { L } = cholesky(A, D);
  const mean = cholSolve(L, D, matTVec(P, n, D, y).map((v) => v / s2));
  const cov = new Float64Array(D * D);
  for (let j = 0; j < D; j++) {
    const e = new Float64Array(D);
    e[j] = 1;
    const c = cholSolve(L, D, e);
    for (let i = 0; i < D; i++) cov[i * D + j] = c[i];
  }
  let rss = 0;
  for (let i = 0; i < n; i++) {
    let f = 0;
    for (let j = 0; j < D; j++) f += P[i * D + j] * mean[j];
    rss += (y[i] - f) ** 2;
  }
  // Bishop (3.86): the evidence splits into data fit and a penalty for squeezing the prior.
  const fit = -0.5 * (rss / s2) - n * Math.log(sigma) - 0.5 * n * Math.log(2 * Math.PI);
  const penalty = -0.5 * a * dot(mean, mean) + 0.5 * D * Math.log(a) - 0.5 * cholLogDet(L, D);
  return {
    D, mean, Lp: L, cov, logEvidence: fit + penalty, fit, penalty,
    predict: (z) => {
      const Q = design(b, z);
      const m = new Float64Array(z.length);
      const v = new Float64Array(z.length);
      for (let i = 0; i < z.length; i++) {
        const row = Q.subarray(i * D, (i + 1) * D);
        m[i] = dot(row, mean);
        const u = forwardSub(L, D, row);
        v[i] = dot(u, u);
      }
      return { mean: m, epistemic: v };
    },
    sample: (r) => {
      // Precision = LLᵀ, so Lᵀw = z gives w with covariance (LLᵀ)⁻¹.
      const w = Float64Array.from({ length: D }, () => r.normal());
      for (let i = D - 1; i >= 0; i--) {
        let s = w[i];
        for (let k = i + 1; k < D; k++) s -= L[k * D + i] * w[k];
        w[i] = s / L[i * D + i];
      }
      for (let i = 0; i < D; i++) w[i] += mean[i];
      return w;
    },
  };
}
