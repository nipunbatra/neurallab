/** Exact t-SNE (van der Maaten and Hinton, 2008) with the optimizer settings scikit-learn uses. */
import { RNG } from '../engine/rng';
import type { TsneConfig } from './config';

/** Conditional Gaussian neighbour probabilities whose entropy matches log(perplexity), one bandwidth per point. */
export function conditionals(D: Float64Array, n: number, perplexity: number): { P: Float64Array; sigma: Float64Array } {
  const target = Math.log(perplexity);
  const P = new Float64Array(n * n);
  const sigma = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let near = Infinity;
    let mean = 0;
    for (let j = 0; j < n; j++) if (j !== i) { near = Math.min(near, D[i * n + j]); mean += D[i * n + j] / (n - 1); }
    let [lo, hi] = [0, Infinity];
    let beta = 1 / Math.max(mean, 1e-300);
    for (let it = 0; it < 200; it++) {
      let Z = 0;
      let E = 0;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        // Shifting by the nearest distance leaves the ratios alone and avoids underflow.
        const q = D[i * n + j] - near;
        const p = Math.exp(-q * beta);
        P[i * n + j] = p;
        Z += p;
        E += p * q;
      }
      const H = Math.log(Z) + (beta * E) / Z;
      for (let j = 0; j < n; j++) P[i * n + j] /= Z;
      if (Math.abs(H - target) < 1e-10) break;
      if (H > target) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; }
      else { hi = beta; beta = (beta + lo) / 2; }
    }
    sigma[i] = Math.sqrt(1 / (2 * beta));
  }
  return { P, sigma };
}

/** Symmetric joint probabilities over pairs; they sum to one. */
export function affinities(D: Float64Array, n: number, perplexity: number): Float64Array {
  const { P } = conditionals(D, n, perplexity);
  const J = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) J[i * n + j] = (P[i * n + j] + P[j * n + i]) / (2 * n);
  return J;
}

/** KL(P‖Q) and its gradient for a 2-D map. `exaggeration` multiplies P in the gradient only. */
export function klGradient(P: Float64Array, Y: Float64Array, n: number, exaggeration = 1, grad: Float64Array = new Float64Array(2 * n)): { kl: number; grad: Float64Array } {
  const W = new Float64Array((n * (n - 1)) / 2);
  let Z = 0;
  for (let i = 1, q = 0; i < n; i++)
    for (let j = 0; j < i; j++, q++) {
      const dx = Y[2 * i] - Y[2 * j];
      const dy = Y[2 * i + 1] - Y[2 * j + 1];
      Z += 2 * (W[q] = 1 / (1 + dx * dx + dy * dy));
    }
  grad.fill(0);
  let kl = 0;
  for (let i = 1, q = 0; i < n; i++)
    for (let j = 0; j < i; j++, q++) {
      const w = W[q];
      const p = P[i * n + j];
      const Q = w / Z;
      if (p > 0) kl += 2 * p * Math.log(p / Math.max(Q, 1e-300));
      const f = 4 * (exaggeration * p - Q) * w;
      const gx = f * (Y[2 * i] - Y[2 * j]);
      const gy = f * (Y[2 * i + 1] - Y[2 * j + 1]);
      grad[2 * i] += gx; grad[2 * i + 1] += gy;
      grad[2 * j] -= gx; grad[2 * j + 1] -= gy;
    }
  return { kl, grad };
}

export class Tsne {
  readonly n: number;
  P: Float64Array;
  readonly Y: Float64Array;
  lr: number;
  /** KL divergence of the current map, without exaggeration. */
  kl = NaN;
  steps = 0;
  private v: Float64Array;
  private gain: Float64Array;
  private g: Float64Array;

  /** `start` holds the first two principal components, needed for init = 'pca'. */
  constructor(D: Float64Array, readonly cfg: TsneConfig, start: Float64Array | null) {
    const n = (this.n = Math.round(Math.sqrt(D.length)));
    this.P = affinities(D, n, Math.min(cfg.perplexity, (n - 1) / 3));
    this.Y = new Float64Array(2 * n);
    if (cfg.init === 'pca' && start) {
      let s = 0;
      for (let i = 0; i < n; i++) s += start[2 * i] ** 2 / n;
      for (let i = 0; i < 2 * n; i++) this.Y[i] = (start[i] / Math.sqrt(s || 1)) * 1e-4;
    } else {
      const rng = new RNG(`tsne${cfg.seed}`);
      for (let i = 0; i < 2 * n; i++) this.Y[i] = rng.normal(0, 1e-4);
    }
    this.lr = Math.max(n / cfg.exaggeration / 4, 50);
    this.v = new Float64Array(2 * n);
    this.gain = new Float64Array(2 * n).fill(1);
    this.g = new Float64Array(2 * n);
    this.kl = klGradient(this.P, this.Y, n, 1, this.g).kl;
  }

  step(): void {
    const early = this.steps < this.cfg.early;
    const { Y, v, gain, g, lr } = this;
    // The value belongs to the positions before this update, one step behind.
    this.kl = klGradient(this.P, Y, this.n, early ? this.cfg.exaggeration : 1, g).kl;
    if (this.steps === this.cfg.early) { v.fill(0); gain.fill(1); }
    const momentum = early ? 0.5 : 0.8;
    for (let i = 0; i < Y.length; i++) {
      gain[i] = v[i] * g[i] < 0 ? gain[i] + 0.2 : Math.max(0.01, gain[i] * 0.8);
      v[i] = momentum * v[i] - lr * gain[i] * g[i];
      Y[i] += v[i];
    }
    this.steps++;
  }
}
