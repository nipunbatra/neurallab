/** Networks that learn a representation: an autoencoder, a contrastive encoder and a classifier. */
import { RNG } from '../engine/rng';
import { Tensor, maskedFill, softmaxCrossEntropy } from '../engine/tensor';
import { Mlp } from '../gen/mlp';
import { Optimizer, defaultOptimizer } from '../nn/optim';
import type { AugmentConfig, EncoderConfig } from './config';

/** One random view of a point. Images are turned, scaled, shifted, dimmed, speckled and partly erased; vectors get noise and missing features. */
export function augment(x: Float64Array, side: number | null, scale: Float64Array, a: AugmentConfig, rng: RNG): Float64Array {
  const d = x.length;
  let out = x.slice();
  if (side) {
    const s = side;
    const m = (s - 1) / 2;
    if (a.move) {
      const t = rng.uniform(-1, 1) * a.strength * 0.44; // up to 25 degrees
      const z = 1 + rng.uniform(-1, 1) * a.strength * 0.25;
      const [dx, dy] = [rng.uniform(-2, 2) * a.strength, rng.uniform(-2, 2) * a.strength];
      const [c, q] = [Math.cos(t) / z, Math.sin(t) / z];
      out = new Float64Array(d);
      const at = (r: number, k: number) => (r < 0 || k < 0 || r >= s || k >= s ? 0 : x[r * s + k]);
      for (let r = 0; r < s; r++) for (let k = 0; k < s; k++) {
        const u = c * (k - m - dx) + q * (r - m - dy) + m;
        const v = -q * (k - m - dx) + c * (r - m - dy) + m;
        const [u0, v0] = [Math.floor(u), Math.floor(v)];
        const [fu, fv] = [u - u0, v - v0];
        out[r * s + k] = (1 - fv) * ((1 - fu) * at(v0, u0) + fu * at(v0, u0 + 1)) + fv * ((1 - fu) * at(v0 + 1, u0) + fu * at(v0 + 1, u0 + 1));
      }
    }
    if (a.erase && rng.next() < 0.7) {
      const w = Math.max(1, Math.round(a.strength * 6));
      const [r0, k0] = [rng.int(s - w + 1), rng.int(s - w + 1)];
      for (let r = r0; r < r0 + w; r++) for (let k = k0; k < k0 + w; k++) out[r * s + k] = 0;
    }
    if (a.noise) {
      const gain = 1 - rng.next() * 0.5 * a.strength;
      for (let j = 0; j < d; j++) out[j] = Math.min(1, Math.max(0, out[j] * gain + rng.normal(0, 0.12 * a.strength)));
    }
    return out;
  }
  for (let j = 0; j < d; j++) {
    if (a.noise) out[j] += rng.normal(0, 0.3 * a.strength * scale[j]);
    if (a.erase && d > 3 && rng.next() < 0.3 * a.strength) out[j] = 0;
  }
  return out;
}

/** Scales every row to unit length. */
export function normalize(z: Tensor): Tensor {
  return z.mul(z.square().sum(1, true).add(1e-12).log().mul(-0.5).exp());
}

/**
 * InfoNCE as in SimCLR: rows 2i and 2i+1 are two views of the same point. Each view must pick
 * its partner out of all other views in the batch.
 */
export function infoNCE(z: Tensor, temperature: number): Tensor {
  const n = z.shape[0];
  const u = normalize(z);
  const keep = new Float64Array(n * n).fill(1);
  for (let i = 0; i < n; i++) keep[i * n + i] = 0;
  const S = maskedFill(u.matmul(u.transpose()).mul(1 / temperature), keep, -1e9);
  return softmaxCrossEntropy(S, Int32Array.from({ length: n }, (_, i) => i ^ 1));
}

export interface Layer { name: string; dim: number; data: Float64Array }

export class Encoder {
  readonly net: Mlp;
  /** Decoder, or the projection head that is thrown away after contrastive training. */
  readonly head: Mlp | null;
  readonly losses: { step: number[]; loss: number[] } = { step: [], loss: [] };
  steps = 0;
  private opt: Optimizer;
  private rng: RNG;
  private mean: Float64Array;
  private sd: Float64Array;
  private overall: number;

  constructor(readonly cfg: EncoderConfig, readonly X: Float64Array, readonly y: ArrayLike<number>, readonly d: number, K: number, readonly side: number | null) {
    const rng = new RNG(`encoder${cfg.seed}`);
    const { hidden: h, code } = cfg;
    const out = cfg.kind === 'classifier' ? [code, K] : [code];
    this.net = new Mlp('encoder', [d, h, h, ...out], 'silu', rng.fork('net'));
    this.head = cfg.kind === 'classifier' ? null : new Mlp('head', cfg.kind === 'autoencoder' ? [code, h, h, d] : [code, h, 32], 'silu', rng.fork('head'));
    this.opt = new Optimizer({ ...defaultOptimizer, kind: 'adamw', lr: cfg.lr, weightDecay: 1e-4 });
    this.rng = rng.fork('batches');
    // Inputs are centred and divided by one overall scale, so their geometry stays the same.
    const n = X.length / d;
    this.mean = new Float64Array(d);
    this.sd = new Float64Array(d);
    for (let i = 0; i < X.length; i++) this.mean[i % d] += X[i] / n;
    for (let i = 0; i < X.length; i++) this.sd[i % d] += (X[i] - this.mean[i % d]) ** 2 / n;
    this.overall = Math.sqrt(this.sd.reduce((s, v) => s + v, 0) / d) || 1;
    this.sd = this.sd.map(Math.sqrt);
  }

  get params() { return [...this.net.params(), ...(this.head?.params() ?? [])]; }
  get count(): number { return this.params.reduce((s, p) => s + p.tensor.size, 0); }

  private prepare(X: Float64Array): Float64Array {
    return X.map((v, i) => (v - this.mean[i % this.d]) / this.overall);
  }
  view(x: Float64Array, rng = this.rng): Float64Array {
    return augment(x, this.side, this.sd, this.cfg.augment, rng);
  }

  /** The training loss on a given batch of rows, before any update. */
  loss(B: Float64Array, labels: ArrayLike<number>): Tensor {
    const n = B.length / this.d;
    const x = new Tensor(this.prepare(B), [n, this.d]);
    const z = this.net.forward(x);
    if (this.cfg.kind === 'classifier') return softmaxCrossEntropy(z, labels);
    if (this.cfg.kind === 'autoencoder') return this.head!.forward(z).sub(x).square().mean();
    return infoNCE(this.head!.forward(z), this.cfg.temperature);
  }

  step(): number {
    const { d, X } = this;
    const N = X.length / d;
    const m = Math.min(this.cfg.batch, N);
    const pair = this.cfg.kind === 'contrastive';
    const B = new Float64Array(m * (pair ? 2 : 1) * d);
    const labels = new Int32Array(m);
    // Two views of the same point must come from different rows of the batch, so draw without replacement.
    const used = new Set<number>();
    while (used.size < m) used.add(this.rng.int(N));
    [...used].forEach((i, r) => {
      labels[r] = this.y[i];
      const x = X.subarray(i * d, (i + 1) * d);
      if (pair) { B.set(this.view(x), 2 * r * d); B.set(this.view(x), (2 * r + 1) * d); } else B.set(x, r * d);
    });
    const L = this.loss(B, labels);
    const params = this.params;
    params.forEach((p) => p.tensor.zeroGrad());
    L.backward();
    this.opt.step(params.map((p) => ({ key: p.key, data: p.tensor.data as Float64Array, grad: p.tensor.grad as Float64Array, decay: p.decay })));
    const v = L.item();
    this.steps++;
    this.losses.step.push(this.steps);
    this.losses.loss.push(v);
    return v;
  }

  /** The representation used downstream: the code, or the classifier's last hidden layer. */
  features(X: Float64Array): Layer {
    const all = this.layers(X);
    return this.cfg.kind === 'classifier' ? all[all.length - 2] : all[all.length - 1];
  }
  layers(X: Float64Array): Layer[] {
    const out: Layer[] = [{ name: 'Input', dim: this.d, data: X }];
    const L = this.net.sizes.length - 1;
    this.net.run(this.prepare(X), false, (l, H) => {
      const name = l < L - 1 ? `Layer ${l + 1}` : this.cfg.kind === 'classifier' ? 'Class scores' : 'Code';
      out.push({ name, dim: this.net.sizes[l + 1], data: H });
    });
    return out;
  }
  /** Classifier accuracy on given points. */
  accuracy(X: Float64Array, y: ArrayLike<number>): number {
    const K = this.net.sizes.at(-1)!;
    const P = this.net.run(this.prepare(X), false);
    let ok = 0;
    for (let i = 0; i < y.length; i++) {
      let b = 0;
      for (let k = 1; k < K; k++) if (P[i * K + k] > P[i * K + b]) b = k;
      if (b === y[i]) ok++;
    }
    return ok / y.length;
  }
}
