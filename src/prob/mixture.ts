/** Starting points and model selection for Gaussian mixtures. The E and M steps live in src/classical. */
import { gmmE, gmmInit, gmmM, type GmmState } from '../classical';
import { covariance, type Vec } from '../engine/linalg';
import { RNG } from '../engine/rng';

export type InitKind = 'points' | 'crowded' | 'identical';

/** `crowded` starts every component inside one corner of the data; `identical` starts them all in the same place. */
export function mixtureStart(X: Vec, k: number, seed: number, kind: InitKind): GmmState {
  if (kind === 'points') return gmmInit(X, 2, k, seed);
  const n = X.length / 2;
  const { mean, cov } = covariance(X, n, 2);
  const r = new RNG(seed);
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => X[2 * i] + X[2 * i + 1] - X[2 * j] - X[2 * j + 1]);
  const means = new Float64Array(2 * k);
  const covs = new Float64Array(4 * k);
  for (let c = 0; c < k; c++) {
    if (kind === 'identical') means.set(mean, 2 * c);
    else {
      const i = order[r.int(Math.max(2, Math.floor(n * 0.08)))];
      means.set([X[2 * i] + 0.05 * r.normal(), X[2 * i + 1] + 0.05 * r.normal()], 2 * c);
    }
    covs.set([kind === 'identical' ? cov[0] : 0.15, 0, 0, kind === 'identical' ? cov[3] : 0.15], 4 * c);
  }
  return gmmE(X, 2, { weights: new Float64Array(k).fill(1 / k), means, covs, resp: new Float64Array(n * k), logLik: -Infinity });
}

export function runEm(X: Vec, s: GmmState, maxIt = 300, tol = 1e-8): GmmState {
  for (let i = 0; i < maxIt; i++) {
    const t = gmmE(X, 2, gmmM(X, 2, s));
    const d = t.logLik - s.logLik;
    s = t;
    if (Math.abs(d) < tol) break;
  }
  return s;
}

/** Free parameters of a full-covariance mixture in 2-D: k − 1 weights, 2k means, 3k covariances. */
export const mixtureParams = (k: number): number => k - 1 + 5 * k;
export const bic = (meanLogLik: number, n: number, k: number): number => mixtureParams(k) * Math.log(n) - 2 * n * meanLogLik;

/** Best of several EM runs from different random points. */
export function bestMixture(X: Vec, k: number, restarts: number, seed: number): { state: GmmState; bic: number } {
  let best: GmmState | null = null;
  for (let j = 0; j < restarts; j++) {
    const s = runEm(X, gmmInit(X, 2, k, seed * 100 + j), 200, 1e-7);
    if (!best || s.logLik > best.logLik) best = s;
  }
  return { state: best!, bic: bic(best!.logLik, X.length / 2, k) };
}

/** A two-dimensional sample from three known Gaussians, with their labels. */
export function mixtureData(n: number, spread: number, seed: number): { X: Vec; z: Uint8Array; truth: Pick<GmmState, 'weights' | 'means' | 'covs'> } {
  const r = new RNG(seed);
  const weights = Float64Array.from([0.45, 0.3, 0.25]);
  const means = Float64Array.from([-1.7, 0.9, 1.6, 1.3, 0.5, -1.7]);
  const s = spread * spread;
  const covs = Float64Array.from([0.55, 0.38, 0.38, 0.55, 0.3, 0, 0, 0.3, 1.1, -0.25, -0.25, 0.22].map((v) => v * s));
  const X = new Float64Array(2 * n);
  const z = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const c = (z[i] = r.categorical(weights));
    const [a, b, , d] = covs.subarray(4 * c, 4 * c + 4);
    const l11 = Math.sqrt(a);
    const l21 = b / l11;
    const u = r.normal();
    X[2 * i] = means[2 * c] + l11 * u;
    X[2 * i + 1] = means[2 * c + 1] + l21 * u + Math.sqrt(d - l21 * l21) * r.normal();
  }
  return { X, z, truth: { weights, means, covs } };
}
