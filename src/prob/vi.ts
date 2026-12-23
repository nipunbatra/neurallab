/** Gaussian variational inference on 2-D targets with reparameterised gradients. */
import { RNG } from '../engine/rng';
import type { Target } from './targets';

export type Family = 'meanfield' | 'full';
/** q = N(m, LLᵀ) with L lower triangular; the diagonal is stored as logs. */
export interface Gauss2 { m: [number, number]; a: number; b: number; c: number }
export const chol = (q: Gauss2) => ({ l11: Math.exp(q.a), l21: q.b, l22: Math.exp(q.c) });
export function covOf(q: Gauss2): [number, number, number] {
  const { l11, l21, l22 } = chol(q);
  return [l11 * l11, l11 * l21, l21 * l21 + l22 * l22];
}
export function fromCov(m: [number, number], cov: [number, number, number]): Gauss2 {
  const l11 = Math.sqrt(cov[0]);
  const l21 = cov[1] / l11;
  return { m, a: Math.log(l11), b: l21, c: 0.5 * Math.log(Math.max(cov[2] - l21 * l21, 1e-12)) };
}

/** ELBO = E_q[log p − log q], averaged over the given standard-normal pairs. It has no sampling error when q equals p. */
export function elbo(t: Target, q: Gauss2, eps: ArrayLike<number>): number {
  const { l11, l21, l22 } = chol(q);
  const n = eps.length / 2;
  let s = 0;
  for (let i = 0; i < n; i++) s += t.logp(q.m[0] + l11 * eps[2 * i], q.m[1] + l21 * eps[2 * i] + l22 * eps[2 * i + 1]) + 0.5 * (eps[2 * i] ** 2 + eps[2 * i + 1] ** 2);
  return s / n + Math.log(2 * Math.PI) + q.a + q.c;
}

/** Pathwise gradient of the ELBO in (m₀, m₁, a, b, c). */
export function elboGrad(t: Target, q: Gauss2, eps: ArrayLike<number>, family: Family): Float64Array {
  const { l11, l21, l22 } = chol(q);
  const n = eps.length / 2;
  const g = new Float64Array(2);
  const out = new Float64Array(5);
  for (let i = 0; i < n; i++) {
    const e0 = eps[2 * i];
    const e1 = eps[2 * i + 1];
    t.grad(q.m[0] + l11 * e0, q.m[1] + l21 * e0 + l22 * e1, g);
    out[0] += g[0] / n;
    out[1] += g[1] / n;
    out[2] += (g[0] * e0 * l11) / n;
    if (family === 'full') out[3] += (g[1] * e0) / n;
    out[4] += (g[1] * e1 * l22) / n;
  }
  out[2] += 1; // the entropy grows by one for every unit of log scale
  out[4] += 1;
  return out;
}

export interface ViConfig { family: Family; lr: number; samples: number; seed: number; start: [number, number]; startSd: number }

/** Adam ascent on the ELBO with step size lr/√(1 + t/100), so the noise of the gradient dies away. The displayed ELBO uses a fixed set of 4096 draws, so its curve is comparable from step to step. */
export class Vi {
  q: Gauss2;
  step = 0;
  readonly history: number[] = [];
  readonly trail: Gauss2[] = [];
  private r: RNG;
  private fixed: Float64Array;
  private mt = new Float64Array(5);
  private vt = new Float64Array(5);
  constructor(readonly target: Target, readonly cfg: ViConfig) {
    this.r = new RNG(cfg.seed);
    const f = new RNG(cfg.seed + 9999);
    this.fixed = Float64Array.from({ length: 8192 }, () => f.normal());
    this.q = { m: [...cfg.start], a: Math.log(cfg.startSd), b: 0, c: Math.log(cfg.startSd) };
    this.record();
  }
  private record() { this.history.push(elbo(this.target, this.q, this.fixed)); this.trail.push(this.q); }
  advance(n = 1): void {
    for (let k = 0; k < n; k++) {
      const eps = Float64Array.from({ length: 2 * this.cfg.samples }, () => this.r.normal());
      const g = elboGrad(this.target, this.q, eps, this.cfg.family);
      const t = ++this.step;
      const d = g.map((v, i) => {
        this.mt[i] = 0.9 * this.mt[i] + 0.1 * v;
        this.vt[i] = 0.999 * this.vt[i] + 0.001 * v * v;
        return ((this.cfg.lr / Math.sqrt(1 + t / 100)) * (this.mt[i] / (1 - 0.9 ** t))) / (Math.sqrt(this.vt[i] / (1 - 0.999 ** t)) + 1e-8);
      });
      this.q = { m: [this.q.m[0] + d[0], this.q.m[1] + d[1]], a: this.q.a + d[2], b: this.cfg.family === 'full' ? this.q.b + d[3] : 0, c: this.q.c + d[4] };
      this.record();
    }
  }
}

/** The Gaussian minimising KL(p ‖ q) matches the target's moments; mean field keeps only the marginal variances. */
export const forwardKl = (t: Target, family: Family): Gauss2 => fromCov([...t.mean], [t.cov[0], family === 'full' ? t.cov[1] : 0, t.cov[2]]);
