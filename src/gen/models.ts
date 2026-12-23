/**
 * Six generative models of two-dimensional data, written on the reference engine.
 * Every model exposes the loss it is trained with, so the tests can compare its
 * gradient with finite differences, and a sampler that uses only its own weights.
 */
import { RNG } from '../engine/rng';
import { Tensor, bceWithLogits, concat, mean, noGrad, softplus, sum } from '../engine/tensor';
import { Optimizer, clipGradients, defaultOptimizer } from '../nn/optim';
import { Mlp } from './mlp';

export type ModelKind = 'ae' | 'vae' | 'gan' | 'diffusion' | 'flow' | 'nvp';

export interface GenConfig {
  model: ModelKind;
  width: number;
  /** Hidden layers per network, or per coupling network in the normalizing flow. */
  depth: number;
  lr: number;
  batch: number;
  seed: number;
  /** Autoencoders: latent dimensions. */
  latent: 1 | 2;
  /** VAE: weight of the KL term, and the fixed standard deviation of the decoder's Gaussian. */
  beta: number;
  sigmaX: number;
  /** GAN: strength of the R1 gradient penalty and the starting standard deviation of instance noise. */
  r1: number;
  /** Diffusion: number of noise levels and their schedule. */
  T: number;
  schedule: 'linear' | 'cosine';
  /** Normalizing flow: number of coupling layers. */
  couplings: number;
}

export const defaultGen: GenConfig = {
  model: 'flow', width: 64, depth: 3, lr: 0.002, batch: 128, seed: 1, latent: 2, beta: 1, sigmaX: 0.1, r1: 0.3, T: 100, schedule: 'cosine', couplings: 8,
};

/** Sampler settings can change without retraining. */
export interface SamplerConfig {
  /** Diffusion: ancestral DDPM uses every noise level; DDIM skips along a subsequence without added noise. */
  diffusion: 'ddpm' | 'ddim';
  ode: 'euler' | 'heun';
  steps: number;
}
export const defaultSampler: SamplerConfig = { diffusion: 'ddpm', ode: 'heun', steps: 20 };

/** Positions of the first points of a sample at successive stages, from noise to data. */
export interface Path {
  frames: Float32Array[];
  /** Stage of each frame: noise level t for diffusion, time for flow matching, layers undone for the normalizing flow. */
  at: number[];
}

export interface SampleResult {
  x: Float64Array;
  path?: Path;
  /** Passes through the trained network needed to produce the sample. */
  evaluations: number;
}

export type Terms = Record<string, number>;

export abstract class Gen {
  readonly rng: RNG;
  step = 0;
  abstract readonly nets: Mlp[];
  protected opt: Optimizer;

  constructor(readonly cfg: GenConfig) {
    this.rng = new RNG(cfg.seed);
    this.opt = new Optimizer({ ...defaultOptimizer, kind: 'adam', lr: cfg.lr });
  }

  get params(): number {
    return this.nets.reduce((s, n) => s + n.count, 0);
  }

  /** The training loss on one batch [n, 2]; randomness comes only from `rng`. */
  abstract loss(x: Float64Array, rng: RNG): { total: Tensor; terms: Terms };
  abstract sample(n: number, rng: RNG, s: SamplerConfig, keep?: number): SampleResult;

  train(x: Float64Array): Terms {
    this.step++;
    const { total, terms } = this.loss(x, this.rng);
    this.update(this.nets, total, this.opt);
    return terms;
  }

  protected update(nets: Mlp[], loss: Tensor, opt: Optimizer, clip = 5): void {
    const ps = nets.flatMap((n) => n.params());
    for (const p of ps) p.tensor.grad = null;
    loss.backward();
    clipGradients(ps.map((p) => p.tensor.grad), 'norm', clip);
    opt.step(ps.map((p) => ({ key: p.key, data: p.tensor.data, grad: p.tensor.grad, decay: p.decay })));
  }
}

const hidden = (c: GenConfig, k = c.depth) => new Array<number>(k).fill(c.width);
const normals = (n: number, r: RNG) => Float64Array.from({ length: n }, () => r.normal());
const pick = (x: Float64Array, m: number) => Float32Array.from(x.subarray(0, 2 * m));

// ---- autoencoder ------------------------------------------------------------

export class Autoencoder extends Gen {
  readonly nets: [Mlp, Mlp];
  constructor(c: GenConfig) {
    super(c);
    const r = this.rng.fork('init');
    this.nets = [new Mlp('encoder', [2, ...hidden(c, 2), c.latent], 'silu', r), new Mlp('decoder', [c.latent, ...hidden(c, 2), 2], 'silu', r)];
  }
  loss(x: Float64Array) {
    const X = new Tensor(x, [x.length / 2, 2]);
    const total = this.nets[1].forward(this.nets[0].forward(X)).sub(X).square().sum(1).mean();
    return { total, terms: { 'Reconstruction error': total.item() } };
  }
  encode = (x: Float64Array) => this.nets[0].run(x);
  decode = (z: Float64Array) => this.nets[1].run(z);

  /** Codes of training data, needed to choose where to sample. */
  private codes: { mean: Float64Array; L: Float64Array } | null = null;
  /** Fits a Gaussian to the codes. The autoencoder itself defines no distribution over them. */
  fitPrior(x: Float64Array): void {
    const d = this.cfg.latent;
    const z = this.encode(x);
    const n = z.length / d;
    const m = new Float64Array(d);
    for (let i = 0; i < z.length; i++) m[i % d] += z[i] / n;
    const C = new Float64Array(d * d);
    for (let i = 0; i < n; i++) for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) C[a * d + b] += ((z[i * d + a] - m[a]) * (z[i * d + b] - m[b])) / n;
    const L = new Float64Array(d * d);
    L[0] = Math.sqrt(C[0] + 1e-12);
    if (d === 2) { L[2] = C[2] / L[0]; L[3] = Math.sqrt(Math.max(C[3] - L[2] * L[2], 1e-12)); }
    this.codes = { mean: m, L };
  }
  sample(n: number, rng: RNG): SampleResult {
    const d = this.cfg.latent;
    const { mean: m, L } = this.codes ?? { mean: new Float64Array(d), L: d === 1 ? new Float64Array([1]) : new Float64Array([1, 0, 0, 1]) };
    const z = new Float64Array(n * d);
    for (let i = 0; i < n; i++) {
      const a = rng.normal();
      z[i * d] = m[0] + L[0] * a;
      if (d === 2) z[i * d + 1] = m[1] + L[2] * a + L[3] * rng.normal();
    }
    return { x: this.decode(z), evaluations: 1 };
  }
}

// ---- variational autoencoder ------------------------------------------------

/** KL( N(mu, exp(logvar)) ‖ N(0, 1) ) summed over the last axis, one value per row. */
export const gaussianKL = (mu: Tensor, logvar: Tensor): Tensor => sum(mu.square().add(logvar.exp()).sub(logvar).sub(1).mul(0.5), 1);

export class Vae extends Gen {
  readonly nets: [Mlp, Mlp];
  constructor(c: GenConfig) {
    super(c);
    const r = this.rng.fork('init');
    this.nets = [new Mlp('encoder', [2, ...hidden(c, 2), 2 * c.latent], 'silu', r), new Mlp('decoder', [c.latent, ...hidden(c, 2), 2], 'silu', r)];
  }
  loss(x: Float64Array, rng: RNG) {
    const { latent: d, sigmaX, beta } = this.cfg;
    const n = x.length / 2;
    const X = new Tensor(x, [n, 2]);
    const h = this.nets[0].forward(X);
    const mu = h.slice(1, 0, d);
    const lv = h.slice(1, d, 2 * d);
    const z = mu.add(lv.mul(0.5).exp().mul(new Tensor(normals(n * d, rng), [n, d])));
    const err = this.nets[1].forward(z).sub(X).square().sum(1);
    const recon = err.mul(1 / (2 * sigmaX * sigmaX)).add(2 * Math.log(sigmaX) + Math.log(2 * Math.PI)).mean();
    const kl = gaussianKL(mu, lv).mean();
    const total = recon.add(kl.mul(beta));
    return { total, terms: { 'Negative ELBO': recon.item() + kl.item(), 'Reconstruction term': recon.item(), 'KL term': kl.item() } };
  }
  /** Posterior means and standard deviations, [n, d] each. */
  encode(x: Float64Array): { mean: Float64Array; sd: Float64Array } {
    const d = this.cfg.latent;
    const h = this.nets[0].run(x);
    const n = x.length / 2;
    const m = new Float64Array(n * d);
    const s = new Float64Array(n * d);
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) { m[i * d + j] = h[i * 2 * d + j]; s[i * d + j] = Math.exp(0.5 * h[i * 2 * d + d + j]); }
    return { mean: m, sd: s };
  }
  decode = (z: Float64Array) => this.nets[1].run(z);
  sample(n: number, rng: RNG): SampleResult {
    const x = this.decode(normals(n * this.cfg.latent, rng));
    // The model is a distribution over x, so its own observation noise belongs in the sample.
    for (let i = 0; i < x.length; i++) x[i] += this.cfg.sigmaX * rng.normal();
    return { x, evaluations: 1 };
  }
}

// ---- generative adversarial network -----------------------------------------

export class Gan extends Gen {
  readonly nets: [Mlp, Mlp];
  private optD: Optimizer;
  constructor(c: GenConfig) {
    super(c);
    const r = this.rng.fork('init');
    this.nets = [new Mlp('generator', [2, ...hidden(c), 2], 'leakyRelu', r), new Mlp('discriminator', [2, ...hidden(c), 1], 'leakyRelu', r)];
    const adam = { ...defaultOptimizer, kind: 'adam' as const, beta1: 0, beta2: 0.99 };
    this.opt = new Optimizer({ ...adam, lr: c.lr });
    this.optD = new Optimizer({ ...adam, lr: c.lr });
  }
  /** Binary cross-entropy of the discriminator plus the exact R1 penalty γ/2 · E‖∇ₓD(x)‖² on real points. */
  lossD(x: Float64Array, rng: RNG) {
    const n = x.length / 2;
    const fake = noGrad(() => this.nets[0].forward(new Tensor(normals(2 * n, rng), [n, 2])));
    const { out: real, tangents } = this.nets[1].forwardWithInputGrad(new Tensor(x, [n, 2]));
    const f = this.nets[1].forward(fake.detach());
    const bce = bceWithLogits(real, new Float64Array(n).fill(1)).add(bceWithLogits(f, new Float64Array(n)));
    const gp = tangents.map((t) => t.square().mean()).reduce((a, b) => a.add(b));
    return { total: bce.add(gp.mul(this.cfg.r1 / 2)), bce: bce.item(), gp: gp.item() };
  }
  /** Non-saturating generator loss −E log D(G(z)). */
  loss(x: Float64Array, rng: RNG) {
    const n = x.length / 2;
    const out = this.nets[1].forward(this.nets[0].forward(new Tensor(normals(2 * n, rng), [n, 2])));
    const total = mean(softplus(out.mul(-1)));
    return { total, terms: { Generator: total.item() } };
  }
  override train(x: Float64Array): Terms {
    this.step++;
    const d = this.lossD(x, this.rng);
    this.update([this.nets[1]], d.total, this.optD);
    const g = this.loss(x, this.rng);
    this.update([this.nets[0]], g.total, this.opt);
    this.nets[0].updateAverage(0.995);
    return { Discriminator: d.bce, Generator: g.total.item() };
  }
  /** Discriminator probability that a point is real. */
  judge(x: Float64Array): Float64Array {
    return this.nets[1].run(x).map((v) => 1 / (1 + Math.exp(-v)));
  }
  sample(n: number, rng: RNG): SampleResult {
    return { x: this.nets[0].run(normals(2 * n, rng)), evaluations: 1 };
  }
}

// ---- diffusion ----------------------------------------------------------------

export interface NoiseSchedule {
  T: number;
  /** All arrays are indexed by t = 0 … T, with t = 0 the clean data. */
  beta: Float64Array;
  alpha: Float64Array;
  alphaBar: Float64Array;
  /** Variance of q(x_{t−1} | x_t, x_0). */
  posteriorVar: Float64Array;
}

export function noiseSchedule(T: number, kind: 'linear' | 'cosine'): NoiseSchedule {
  const beta = new Float64Array(T + 1);
  const alpha = new Float64Array(T + 1).fill(1);
  const alphaBar = new Float64Array(T + 1).fill(1);
  const posteriorVar = new Float64Array(T + 1);
  const f = (t: number) => Math.cos(((t / T + 0.008) / 1.008) * (Math.PI / 2)) ** 2;
  // The published linear schedule runs from 1e-4 to 0.02 over 1000 levels; rescale it to T levels.
  const k = 1000 / T;
  for (let t = 1; t <= T; t++) {
    beta[t] = Math.min(0.999, kind === 'linear' ? k * (1e-4 + ((t - 1) / Math.max(1, T - 1)) * (0.02 - 1e-4)) : 1 - f(t) / f(t - 1));
    alpha[t] = 1 - beta[t];
    alphaBar[t] = alphaBar[t - 1] * alpha[t];
    posteriorVar[t] = ((1 - alphaBar[t - 1]) / (1 - alphaBar[t])) * beta[t];
  }
  return { T, beta, alpha, alphaBar, posteriorVar };
}

/** Coefficients of x_0 and x_t in the mean of q(x_{t−1} | x_t, x_0). */
export function posteriorMean(s: NoiseSchedule, t: number): [number, number] {
  return [
    (Math.sqrt(s.alphaBar[t - 1]) * s.beta[t]) / (1 - s.alphaBar[t]),
    (Math.sqrt(s.alpha[t]) * (1 - s.alphaBar[t - 1])) / (1 - s.alphaBar[t]),
  ];
}

/** x, y, then smooth features of time in [0, 1]. */
export const TIME_FEATURES = 7;
function withTime(x: Float64Array, u: (i: number) => number): Float64Array {
  const n = x.length / 2;
  const w = 2 + TIME_FEATURES;
  const out = new Float64Array(n * w);
  for (let i = 0; i < n; i++) {
    const t = u(i);
    const o = i * w;
    out[o] = x[2 * i];
    out[o + 1] = x[2 * i + 1];
    out[o + 2] = 2 * t - 1;
    for (let k = 0; k < 3; k++) {
      out[o + 3 + 2 * k] = Math.sin(Math.PI * 2 ** k * t);
      out[o + 4 + 2 * k] = Math.cos(Math.PI * 2 ** k * t);
    }
  }
  return out;
}

const CLIP = 3.5;

export class Diffusion extends Gen {
  readonly nets: [Mlp];
  readonly sched: NoiseSchedule;
  constructor(c: GenConfig) {
    super(c);
    this.sched = noiseSchedule(c.T, c.schedule);
    this.nets = [new Mlp('noise', [2 + TIME_FEATURES, ...hidden(c), 2], 'silu', this.rng.fork('init'))];
  }
  /** Mean squared error of the predicted noise at uniformly drawn noise levels (the “simple” DDPM loss). */
  loss(x: Float64Array, rng: RNG) {
    const n = x.length / 2;
    const { T } = this.sched;
    const t = Int32Array.from({ length: n }, () => 1 + rng.int(T));
    const e = normals(2 * n, rng);
    const xt = this.noised(x, e, (i) => t[i]);
    const pred = this.nets[0].forward(new Tensor(withTime(xt, (i) => t[i] / T), [n, 2 + TIME_FEATURES]));
    const total = pred.sub(new Tensor(e, [n, 2])).square().mean();
    return { total, terms: { 'Noise prediction error': total.item() } };
  }
  override train(x: Float64Array): Terms {
    const r = super.train(x);
    this.nets[0].updateAverage(0.995);
    return r;
  }
  /** Forward process in closed form: √ᾱ x₀ + √(1−ᾱ) ε. */
  noised(x: Float64Array, e: Float64Array, t: (i: number) => number): Float64Array {
    const out = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) {
      const a = this.sched.alphaBar[t(i >> 1)];
      out[i] = Math.sqrt(a) * x[i] + Math.sqrt(1 - a) * e[i];
    }
    return out;
  }
  predict(x: Float64Array, t: number): Float64Array {
    return this.nets[0].run(withTime(x, () => t / this.sched.T));
  }
  /** Learned score ∇ log p_t(x) = −ε̂ / √(1−ᾱ_t). */
  score(x: Float64Array, t: number): Float64Array {
    const s = -1 / Math.sqrt(1 - this.sched.alphaBar[t]);
    return this.predict(x, t).map((v) => v * s);
  }
  sample(n: number, rng: RNG, s: SamplerConfig, keep = 0): SampleResult {
    const { T, alphaBar, posteriorVar } = this.sched;
    let x = normals(2 * n, rng);
    const path: Path = { frames: [pick(x, keep)], at: [T] };
    const ts: number[] = [];
    if (s.diffusion === 'ddpm') for (let t = T; t >= 0; t--) ts.push(t);
    else {
      const m = Math.min(s.steps, T);
      for (let i = 0; i <= m; i++) ts.push(Math.round((T * (m - i)) / m));
    }
    for (let q = 0; q + 1 < ts.length; q++) {
      const [t, p] = [ts[q], ts[q + 1]];
      const e = this.predict(x, t);
      const next = new Float64Array(x.length);
      const [a, ap] = [alphaBar[t], alphaBar[p]];
      const [c0, ct] = s.diffusion === 'ddpm' ? posteriorMean(this.sched, t) : [0, 0];
      const sd = s.diffusion === 'ddpm' && t > 1 ? Math.sqrt(posteriorVar[t]) : 0;
      for (let i = 0; i < x.length; i++) {
        const x0 = Math.max(-CLIP, Math.min(CLIP, (x[i] - Math.sqrt(1 - a) * e[i]) / Math.sqrt(a)));
        if (s.diffusion === 'ddpm') next[i] = c0 * x0 + ct * x[i] + (sd ? sd * rng.normal() : 0);
        else {
          // Recompute the noise from the clipped estimate so both stay consistent.
          const eh = (x[i] - Math.sqrt(a) * x0) / Math.sqrt(1 - a);
          next[i] = Math.sqrt(ap) * x0 + Math.sqrt(1 - ap) * eh;
        }
      }
      x = next;
      if (keep) { path.frames.push(pick(x, keep)); path.at.push(p); }
    }
    return { x, path: keep ? path : undefined, evaluations: ts.length - 1 };
  }
}

// ---- flow matching ------------------------------------------------------------

export class FlowMatching extends Gen {
  readonly nets: [Mlp];
  constructor(c: GenConfig) {
    super(c);
    this.nets = [new Mlp('velocity', [2 + TIME_FEATURES, ...hidden(c), 2], 'silu', this.rng.fork('init'))];
  }
  /** Regress the velocity x₁ − x₀ along straight paths x_t = (1−t) x₀ + t x₁ from noise x₀ to data x₁. */
  loss(x: Float64Array, rng: RNG) {
    const n = x.length / 2;
    const e = normals(2 * n, rng);
    const t = Float64Array.from({ length: n }, () => rng.next());
    const xt = this.noised(x, e, (i) => t[i]);
    const pred = this.nets[0].forward(new Tensor(withTime(xt, (i) => t[i]), [n, 2 + TIME_FEATURES]));
    const total = pred.sub(new Tensor(x.map((v, i) => v - e[i]), [n, 2])).square().mean();
    return { total, terms: { 'Velocity error': total.item() } };
  }
  override train(x: Float64Array): Terms {
    const r = super.train(x);
    this.nets[0].updateAverage(0.995);
    return r;
  }
  noised(x: Float64Array, e: Float64Array, t: (i: number) => number): Float64Array {
    return x.map((v, i) => { const u = t(i >> 1); return (1 - u) * e[i] + u * v; });
  }
  velocity(x: Float64Array, t: number): Float64Array {
    return this.nets[0].run(withTime(x, () => t));
  }
  sample(n: number, rng: RNG, s: SamplerConfig, keep = 0): SampleResult {
    let x = normals(2 * n, rng);
    const path: Path = { frames: [pick(x, keep)], at: [0] };
    const h = 1 / s.steps;
    for (let k = 0; k < s.steps; k++) {
      const v = this.velocity(x, k * h);
      let next = x.map((q, i) => q + h * v[i]);
      if (s.ode === 'heun') {
        const w = this.velocity(next, (k + 1) * h);
        next = x.map((q, i) => q + (h / 2) * (v[i] + w[i]));
      }
      x = next;
      if (keep) { path.frames.push(pick(x, keep)); path.at.push((k + 1) * h); }
    }
    return { x, path: keep ? path : undefined, evaluations: s.steps * (s.ode === 'heun' ? 2 : 1) };
  }
}

// ---- normalizing flow -----------------------------------------------------------

/** Largest log-scale a coupling layer may apply; keeps the map well conditioned. */
const S_MAX = 2;

export class RealNvp extends Gen {
  readonly nets: Mlp[];
  constructor(c: GenConfig) {
    super(c);
    const r = this.rng.fork('init');
    this.nets = Array.from({ length: c.couplings }, (_, k) => new Mlp(`coupling${k}`, [1, ...hidden(c, 2), 2], 'silu', r, 0.05));
  }
  /** Layer k rescales and shifts coordinate `moves(k)` using the other one. */
  static moves = (k: number) => (k % 2 === 0 ? 1 : 0);

  /** Data to noise, with the exact log-determinant of the Jacobian per row. */
  forward(X: Tensor): { z: Tensor; logdet: Tensor } {
    let cols = [X.slice(1, 0, 1), X.slice(1, 1, 2)];
    let logdet: Tensor | null = null;
    this.nets.forEach((net, k) => {
      const m = RealNvp.moves(k);
      const h = net.forward(cols[1 - m]);
      const s = h.slice(1, 0, 1).div(S_MAX).tanh().mul(S_MAX);
      const y = cols[m].mul(s.exp()).add(h.slice(1, 1, 2));
      cols = m === 1 ? [cols[0], y] : [y, cols[1]];
      logdet = logdet ? logdet.add(s) : s;
    });
    return { z: concat(cols, 1), logdet: logdet!.reshape([X.shape[0]]) };
  }
  /** Mean negative log-likelihood in nats per point, exact by the change-of-variables formula. */
  loss(x: Float64Array) {
    const { z, logdet } = this.forward(new Tensor(x, [x.length / 2, 2]));
    const total = z.square().sum(1).mul(0.5).add(Math.log(2 * Math.PI)).sub(logdet).mean();
    return { total, terms: { 'Negative log-likelihood': total.item() } };
  }
  override train(x: Float64Array): Terms {
    const r = super.train(x);
    for (const n of this.nets) n.updateAverage(0.99);
    return r;
  }
  /** Exact log-density at each point, from plain arrays. */
  logProb(x: Float64Array, averaged = true): Float64Array {
    const n = x.length / 2;
    const y = x.slice();
    const ld = new Float64Array(n);
    this.nets.forEach((net, k) => {
      const m = RealNvp.moves(k);
      const h = net.run(Float64Array.from({ length: n }, (_, i) => y[2 * i + 1 - m]), averaged);
      for (let i = 0; i < n; i++) {
        const s = S_MAX * Math.tanh(h[2 * i] / S_MAX);
        y[2 * i + m] = y[2 * i + m] * Math.exp(s) + h[2 * i + 1];
        ld[i] += s;
      }
    });
    return ld.map((v, i) => v - Math.log(2 * Math.PI) - 0.5 * (y[2 * i] ** 2 + y[2 * i + 1] ** 2));
  }
  /** Noise to data. `upTo` layers are undone, starting from the last; all of them by default. */
  inverse(z: Float64Array, upTo = this.nets.length, each?: (x: Float64Array, undone: number) => void): Float64Array {
    const x = z.slice();
    const n = z.length / 2;
    for (let q = 0; q < upTo; q++) {
      const k = this.nets.length - 1 - q;
      const m = RealNvp.moves(k);
      const h = this.nets[k].run(Float64Array.from({ length: n }, (_, i) => x[2 * i + 1 - m]));
      for (let i = 0; i < n; i++) x[2 * i + m] = (x[2 * i + m] - h[2 * i + 1]) * Math.exp(-S_MAX * Math.tanh(h[2 * i] / S_MAX));
      each?.(x, q + 1);
    }
    return x;
  }
  sample(n: number, rng: RNG, _s: SamplerConfig, keep = 0): SampleResult {
    const z = normals(2 * n, rng);
    const path: Path = { frames: [pick(z, keep)], at: [0] };
    const x = this.inverse(z, undefined, keep ? (y, k) => { path.frames.push(pick(y, keep)); path.at.push(k); } : undefined);
    return { x, path: keep ? path : undefined, evaluations: 1 };
  }
}

export function makeModel(c: GenConfig): Gen {
  switch (c.model) {
    case 'ae': return new Autoencoder(c);
    case 'vae': return new Vae(c);
    case 'gan': return new Gan(c);
    case 'diffusion': return new Diffusion(c);
    case 'flow': return new FlowMatching(c);
    case 'nvp': return new RealNvp(c);
  }
}
