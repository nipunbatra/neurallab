/**
 * Mini-batch training on a TensorFlow.js backend. It follows the reference
 * `Trainer` step for step: the same initial weights, batch order, dropout masks,
 * losses and optimizer equations. Only the arithmetic differs, because these
 * backends compute with 32-bit floats.
 *
 * Every parameter lives in one flat vector on the device. An optimizer step is
 * then a handful of vector operations, and reading the weights back is a single
 * transfer that happens only when somebody asks for them.
 */
import * as tf from '@tensorflow/tfjs-core';
import '@tensorflow/tfjs-core/dist/register_all_gradients';
import { RNG } from '../../engine/rng';
import { convGeometry, sizeOf, type Padding as Pad } from '../../engine/tensor';
import type { Activation, GraphSpec, NodeSpec, NodeType } from '../layers';
import { Model, type ModelState, type Param } from '../model';
import { scheduleFactor, type OptimizerState } from '../optim';
import type { LossKind, TrainConfig, TrainerState } from '../trainer';

export const SUPPORTED: ReadonlySet<NodeType> = new Set<NodeType>([
  'input', 'dense', 'activation', 'dropout', 'batchnorm', 'layernorm', 'add', 'concat', 'flatten', 'conv2d', 'maxpool', 'avgpool', 'globalavgpool',
]);

/** Node types in this graph that the accelerated engine cannot run. */
export const unsupportedNodes = (g: GraphSpec): NodeType[] => [...new Set(g.nodes.map((n) => n.type).filter((t) => !SUPPORTED.has(t)))];

const EPS = 1e-5;
type Custom4D = Parameters<typeof tf.customGrad<tf.Tensor4D>>[0];

function activate(x: tf.Tensor, a: Activation | undefined): tf.Tensor {
  switch (a) {
    case 'relu': return tf.relu(x);
    case 'leakyRelu': return tf.leakyRelu(x, 0.01);
    case 'elu': return tf.elu(x);
    case 'gelu': return tf.mul(x, tf.mul(0.5, tf.add(1, tf.erf(tf.mul(x, Math.SQRT1_2)))));
    case 'silu': return tf.mul(x, tf.sigmoid(x));
    case 'tanh': return tf.tanh(x);
    case 'sigmoid': return tf.sigmoid(x);
    case 'softplus': return tf.softplus(x);
    case 'sin': return tf.sin(x);
    default: return x;
  }
}

/**
 * The gradient of a convolution with respect to its kernel, written as another
 * convolution: batch and channel axes trade places, and the stride becomes a
 * dilation. The WebAssembly backend has no kernel-gradient operation of its own.
 */
export function filterGradient(x: tf.Tensor4D, dy: tf.Tensor4D, shape: [number, number, number, number], stride: number, pad: Pad): tf.Tensor4D {
  const [, H, W] = x.shape;
  const [, oh, ow] = dy.shape;
  const lead = (size: number, k: number, out: number) => (pad === 'same' ? Math.floor(Math.max((out - 1) * stride + k - size, 0) / 2) : 0);
  const pt = lead(H, shape[0], oh);
  const pl = lead(W, shape[1], ow);
  // Trailing padding that makes the output exactly kernel-sized. Negative means trailing pixels no window ever reached.
  const pb = shape[0] + (oh - 1) * stride - H - pt;
  const pr = shape[1] + (ow - 1) * stride - W - pl;
  let u = tf.transpose(x, [3, 1, 2, 0]);
  if (pb < 0 || pr < 0) u = tf.slice(u, [0, 0, 0, 0], [-1, H + Math.min(pb, 0), W + Math.min(pr, 0), -1]);
  if (pt > 0 || pl > 0 || pb > 0 || pr > 0) u = tf.pad(u, [[0, 0], [pt, Math.max(pb, 0)], [pl, Math.max(pr, 0)], [0, 0]]);
  const g = tf.conv2d(u, tf.transpose(dy, [1, 2, 0, 3]), 1, 'valid', 'NHWC', stride);
  return tf.transpose(g, [1, 2, 0, 3]);
}

function conv(x: tf.Tensor4D, w: tf.Tensor4D, stride: number, pad: Pad): tf.Tensor4D {
  if (tf.getBackend() !== 'wasm') return tf.conv2d(x, w, stride, pad);
  const f = tf.customGrad(((a: tf.Tensor4D, k: tf.Tensor4D, save: tf.GradSaveFunc) => {
    save([a, k]);
    return {
      value: tf.conv2d(a, k, stride, pad),
      gradFunc: (dy: tf.Tensor4D, saved: tf.Tensor[]) => {
        const [a0, k0] = saved as [tf.Tensor4D, tf.Tensor4D];
        return [tf.conv2dTranspose(dy, k0, a0.shape, stride, pad), filterGradient(a0, dy, k0.shape, stride, pad)];
      },
    };
  }) as unknown as Custom4D);
  return f(x, w);
}

/**
 * TensorFlow.js 4.22 loses the gradient of any max-pooling window whose values are all
 * negative on WebAssembly. Shifting the values above zero keeps the same winners.
 */
function maxPool(x: tf.Tensor4D, size: number, stride: number, pad: Pad): tf.Tensor4D {
  if (tf.getBackend() !== 'wasm') return tf.maxPool(x, size, stride, pad);
  return tf.customGrad(((a: tf.Tensor4D, save: tf.GradSaveFunc) => {
    const value = tf.maxPool(a, size, stride, pad);
    save([a, value]);
    return {
      value,
      gradFunc: (dy: tf.Tensor4D, [a0, y0]: tf.Tensor[]) => {
        const lift = tf.sub(1, tf.min(a0));
        return tf.engine().runKernel(tf.MaxPoolGrad, { dy, input: tf.add(a0, lift), output: tf.add(y0, lift) }, { filterSize: size, strides: stride, pad }) as tf.Tensor;
      },
    };
  }) as unknown as Custom4D)(x);
}

/**
 * With `same` padding a border window averages only the pixels inside the image, but the
 * TensorFlow.js gradient divides by the full window everywhere. Rescaling the incoming
 * gradient by window area over pixels counted corrects it on every backend.
 */
function avgPool(x: tf.Tensor4D, size: number, stride: number, pad: Pad): tf.Tensor4D {
  if (pad === 'valid') return tf.avgPool(x, size, stride, pad);
  const covered = (n: number) => {
    const { out, pad: lead } = convGeometry(n, size, stride, pad);
    return Array.from({ length: out }, (_, i) => Math.min(n, i * stride - lead + size) - Math.max(0, i * stride - lead));
  };
  const [r, c] = [covered(x.shape[1]), covered(x.shape[2])];
  return tf.customGrad(((a: tf.Tensor4D, save: tf.GradSaveFunc) => {
    save([a]);
    return {
      value: tf.avgPool(a, size, stride, pad),
      gradFunc: (dy: tf.Tensor4D, [a0]: tf.Tensor[]) => {
        const k = tf.tensor(Float32Array.from(r.flatMap((p) => c.map((q) => (size * size) / (p * q)))), [1, r.length, c.length, 1]);
        return tf.engine().runKernel(tf.AvgPoolGrad, { dy: tf.mul(dy, k), input: a0 }, { filterSize: size, strides: stride, pad }) as tf.Tensor;
      },
    };
  }) as unknown as Custom4D)(x);
}

/** A variable that owns its storage: the tensor it was made from is released. */
function variable(t: tf.Tensor): tf.Variable {
  const v = tf.variable(t, false);
  t.dispose();
  return v;
}

export interface TfData {
  /** Rows × prod(shape), kept on the device for the whole run. */
  X: Float32Array;
  y: ArrayLike<number>;
  n: number;
  shape: number[];
}

interface Slot { p: Param; start: number; size: number }

export class TfTrainer {
  /** Weights here are stale until `sync()` copies them from the device. */
  readonly host: Model;
  cfg: TrainConfig;
  epoch = 0;
  step = 0;
  cursor = 0;
  order: Int32Array;
  private readonly slots: Slot[] = [];
  private readonly size: number;
  private flat: tf.Variable;
  private m: tf.Variable | null = null;
  private v: tf.Variable | null = null;
  private t = 0;
  private decay: tf.Tensor1D;
  private mask: tf.Tensor1D | null = null;
  private stats = new Map<string, tf.Variable>();
  private readonly X: tf.Tensor;
  private readonly Y: tf.Tensor2D;
  private readonly weights: tf.Tensor1D | null;
  private readonly shuffleRng: RNG;
  private readonly noiseRng: RNG;
  private lossSum: tf.Scalar;
  private lossRows = 0;
  private norm: tf.Scalar;
  private lastLoss: tf.Scalar;

  constructor(spec: GraphSpec, seed: number, readonly loss: LossKind, readonly data: TfData, cfg: TrainConfig) {
    if ((cfg.augment ?? 0) > 0) throw new Error('Input jitter is only available on the reference engine.');
    const bad = unsupportedNodes(spec);
    if (bad.length) throw new Error(`The accelerated engine cannot run these layers: ${bad.join(', ')}. Use the reference engine for this network.`);
    this.host = new Model(spec, seed);
    this.cfg = cfg;
    const r = new RNG(cfg.seed);
    this.shuffleRng = r.fork('shuffle');
    this.noiseRng = r.fork('noise');
    this.order = this.shuffleRng.permutation(data.n);
    let o = 0;
    for (const p of this.host.params.values()) {
      this.slots.push({ p, start: o, size: p.tensor.size });
      o += p.tensor.size;
    }
    this.size = o;
    this.flat = variable(tf.tensor1d(Float32Array.from(this.host.flatten())));
    this.decay = this.vector((s) => (s.p.kind === 'weight' ? 1 : 0));
    this.refreshMask();
    for (const [k, b] of this.host.buffers) this.stats.set(k, variable(tf.tensor1d(Float32Array.from(b))));
    this.X = tf.tensor(data.X, [data.n, ...data.shape]);
    const K = sizeOf(this.host.info.nodes[spec.output].shape!);
    if (loss === 'crossEntropy') {
      const hot = new Float32Array(data.n * K);
      let ignored = false;
      for (let i = 0; i < data.n; i++) if (data.y[i] >= 0) hot[i * K + data.y[i]] = 1; else ignored = true;
      this.Y = tf.tensor2d(hot, [data.n, K]);
      this.weights = ignored ? tf.tensor1d(Float32Array.from({ length: data.n }, (_, i) => (data.y[i] >= 0 ? 1 : 0))) : null;
    } else {
      this.Y = tf.tensor2d(Float32Array.from(data.y), [data.n, data.y.length / data.n]);
      this.weights = null;
    }
    this.lossSum = tf.scalar(0);
    this.norm = tf.scalar(0);
    this.lastLoss = tf.scalar(0);
  }

  private vector(f: (s: Slot) => number): tf.Tensor1D {
    const a = new Float32Array(this.size);
    for (const s of this.slots) a.fill(f(s), s.start, s.start + s.size);
    return tf.tensor1d(a);
  }
  private refreshMask(): void {
    this.mask?.dispose();
    this.mask = this.slots.every((s) => s.p.trainable) ? null : this.vector((s) => (s.p.trainable ? 1 : 0));
  }

  get params(): number { return this.size; }
  get batchSize(): number { return Math.max(1, Math.min(this.cfg.batchSize, this.data.n)); }
  get batchesPerEpoch(): number { return Math.ceil(this.data.n / this.batchSize); }
  get lr(): number {
    return this.cfg.optimizer.lr * scheduleFactor(this.cfg.schedule, this.epoch + this.cursor / this.data.n, this.cfg.epochs);
  }

  setFrozen(node: string, on: boolean): void {
    this.host.setFrozen(node, on);
    this.refreshMask();
  }

  // ---- forward ------------------------------------------------------------

  private unpack(flat: tf.Tensor): Map<string, tf.Tensor> {
    return new Map(this.slots.map((s) => [s.p.key, tf.reshape(tf.slice(flat, [s.start], [s.size]), s.p.tensor.shape)]));
  }

  private forward(x: tf.Tensor, P: Map<string, tf.Tensor>, training: boolean, moments?: Map<string, tf.Tensor>): tf.Tensor {
    const vals = new Map<string, tf.Tensor>();
    for (const n of this.host.info.order) vals.set(n.id, n.type === 'input' ? x : this.node(n, n.inputs.map((i) => vals.get(i)!), P, training, moments));
    return vals.get(this.host.spec.output)!;
  }

  private node(n: NodeSpec, ins: tf.Tensor[], P: Map<string, tf.Tensor>, training: boolean, moments?: Map<string, tf.Tensor>): tf.Tensor {
    const x = ins[0];
    const p = (name: string) => P.get(`${n.id}/${name}`);
    const bias = (t: tf.Tensor) => (p('b') ? tf.add(t, p('b')!) : t);
    switch (n.type) {
      case 'dense': {
        // Dense layers act on the last axis, whatever comes before it.
        const d = x.shape[x.rank - 1]!;
        const y = tf.matMul(x.rank === 2 ? (x as tf.Tensor2D) : tf.reshape(x, [-1, d]), p('W') as tf.Tensor2D);
        return activate(bias(x.rank === 2 ? y : tf.reshape(y, [...x.shape.slice(0, -1), n.units!])), n.activation);
      }
      case 'conv2d': return activate(bias(conv(x as tf.Tensor4D, p('W') as tf.Tensor4D, n.stride!, n.padding!)), n.activation);
      case 'activation': return activate(x, n.activation);
      case 'maxpool': return maxPool(x as tf.Tensor4D, n.size!, n.stride ?? n.size!, n.padding ?? 'valid');
      case 'avgpool': return avgPool(x as tf.Tensor4D, n.size!, n.stride ?? n.size!, n.padding ?? 'valid');
      case 'globalavgpool': return tf.mean(x, [1, 2]);
      case 'flatten': return tf.reshape(x, [x.shape[0], -1]);
      case 'add': return ins.slice(1).reduce((s, t) => tf.add(s, t), x);
      case 'concat': return tf.concat(ins, -1);
      case 'dropout': {
        const rate = n.rate ?? 0;
        if (!training || rate <= 0) return x;
        const keep = 1 / (1 - rate);
        const m = new Float32Array(x.size);
        for (let i = 0; i < m.length; i++) m[i] = this.noiseRng.next() < rate ? 0 : keep;
        return tf.mul(x, tf.tensor(m, x.shape));
      }
      case 'layernorm': {
        const { mean, variance } = tf.moments(x, -1, true);
        return tf.add(tf.mul(tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, EPS))), p('gamma')!), p('beta')!);
      }
      case 'batchnorm': {
        const mu = this.stats.get(`${n.id}/mean`)!;
        const va = this.stats.get(`${n.id}/var`)!;
        let mean: tf.Tensor = mu;
        let variance: tf.Tensor = va;
        if (training) {
          const axes = x.shape.map((_, i) => i).slice(0, -1);
          mean = tf.mean(x, axes);
          variance = tf.mean(tf.square(tf.sub(x, mean)), axes);
          if (moments) {
            const count = x.size / mu.size;
            const unbias = count > 1 ? count / (count - 1) : 1;
            moments.set(`${n.id}/mean`, tf.keep(tf.add(mu, tf.mul(0.1, tf.sub(mean, mu)))));
            moments.set(`${n.id}/var`, tf.keep(tf.add(va, tf.mul(0.1, tf.sub(tf.mul(variance, unbias), va)))));
          }
        }
        return tf.add(tf.mul(tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, EPS))), p('gamma')!), p('beta')!);
      }
      default: throw new Error(`The accelerated engine cannot run a ${n.type} layer.`);
    }
  }

  private lossOf(out: tf.Tensor, y: tf.Tensor2D, w: tf.Tensor1D | null): tf.Scalar {
    switch (this.loss) {
      case 'crossEntropy': {
        const s = tf.neg(tf.sum(tf.mul(y, tf.logSoftmax(out))));
        return (w ? tf.div(s, tf.maximum(tf.sum(w), 1)) : tf.div(s, y.shape[0])) as tf.Scalar;
      }
      case 'binaryCrossEntropy': return tf.mean(tf.sub(tf.softplus(out), tf.mul(y, out)));
      case 'mse': return tf.mean(tf.square(tf.sub(out, y)));
      case 'huber': {
        const e = tf.abs(tf.sub(out, y));
        const q = tf.minimum(e, 1);
        return tf.mean(tf.add(tf.mul(0.5, tf.square(q)), tf.sub(e, q)));
      }
      case 'gaussianNLL': {
        const mean = tf.slice2d(out as tf.Tensor2D, [0, 0], [-1, 1]);
        const lv = tf.slice2d(out as tf.Tensor2D, [0, 1], [-1, 1]);
        const q = tf.mul(tf.square(tf.sub(y, mean)), tf.exp(tf.neg(lv)));
        return tf.mean(tf.add(0.5 * Math.log(2 * Math.PI), tf.mul(0.5, tf.add(lv, q))));
      }
    }
  }

  /** Loss and flat gradient for the given rows, before clipping. The caller disposes both. */
  private gradient(rows: Int32Array, moments: Map<string, tf.Tensor>, training = true): [tf.Scalar, tf.Tensor1D] {
    return tf.tidy(() => {
      const idx = tf.tensor1d(rows, 'int32');
      const x = tf.gather(this.X, idx);
      const y = tf.gather(this.Y, idx);
      const w = this.weights ? tf.gather(this.weights, idx) : null;
      const keys = this.slots.map((s) => s.p.key);
      const f = (...p: tf.Tensor[]) => this.lossOf(this.forward(x, new Map(keys.map((k, i) => [k, p[i]])), training, moments), y, w);
      const { value, grads } = tf.valueAndGrads(f)([...this.unpack(this.flat).values()]);
      let g = tf.concat(grads.map((t) => tf.reshape(t, [-1]))) as tf.Tensor1D;
      if (this.cfg.l1 > 0) g = tf.add(g, tf.mul(this.cfg.l1, tf.mul(this.decay, tf.sign(this.flat))));
      if (this.mask) g = tf.mul(g, this.mask);
      return [value, g];
    });
  }

  // ---- training -----------------------------------------------------------

  /** Queues one optimizer step on the device. Nothing is read back. */
  stepBatch(): { size: number; lr: number } {
    const rows = this.order.slice(this.cursor, this.cursor + this.batchSize);
    const lr = this.lr;
    const { optimizer: o, clip, clipLimit } = this.cfg;
    const moments = new Map<string, tf.Tensor>();
    const t = ++this.t;
    const first = (cur: tf.Variable | null) => cur ?? variable(tf.zeros([this.size]));
    const [loss, raw] = this.gradient(rows, moments);
    const usesM = o.kind !== 'sgd' && o.kind !== 'rmsprop';
    const usesV = o.kind === 'rmsprop' || o.kind === 'adam' || o.kind === 'adamw';
    if (usesM) this.m = first(this.m);
    if (usesV) this.v = first(this.v);
    const M = this.m!;
    const V = this.v!;

    const r = tf.tidy(() => {
      const w = this.flat;
      let g: tf.Tensor = raw;
      const nrm = tf.sqrt(tf.sum(tf.square(g)));
      if (clip === 'norm') g = tf.mul(g, tf.where(tf.greater(nrm, clipLimit), tf.div(clipLimit, tf.add(nrm, 1e-6)), tf.scalar(1)));
      else if (clip === 'value') g = tf.clipByValue(g, -clipLimit, clipLimit);
      if (o.weightDecay > 0 && o.kind !== 'adamw') g = tf.add(g, tf.mul(o.weightDecay, tf.mul(this.decay, w)));
      let mNew: tf.Tensor | null = null;
      let vNew: tf.Tensor | null = null;
      let du: tf.Tensor;
      switch (o.kind) {
        case 'sgd': du = tf.mul(g, -lr); break;
        case 'momentum':
        case 'nesterov':
          mNew = t === 1 ? tf.clone(g) : tf.add(tf.mul(M, o.momentum), g);
          du = tf.mul(o.kind === 'nesterov' ? tf.add(g, tf.mul(mNew, o.momentum)) : mNew, -lr);
          break;
        case 'rmsprop':
          vNew = tf.add(tf.mul(V, o.beta2), tf.mul(tf.square(g), 1 - o.beta2));
          du = tf.div(tf.mul(g, -lr), tf.add(tf.sqrt(vNew), o.eps));
          break;
        default: {
          mNew = tf.add(tf.mul(M, o.beta1), tf.mul(g, 1 - o.beta1));
          vNew = tf.add(tf.mul(V, o.beta2), tf.mul(tf.square(g), 1 - o.beta2));
          const c1 = 1 - o.beta1 ** t;
          const c2 = 1 - o.beta2 ** t;
          du = tf.div(tf.mul(mNew, -lr / c1), tf.add(tf.sqrt(tf.div(vNew, c2)), o.eps));
          if (o.kind === 'adamw' && o.weightDecay > 0) du = tf.sub(du, tf.mul(lr * o.weightDecay, tf.mul(this.decay, w)));
        }
      }
      if (this.mask) {
        // Frozen entries keep their weights and their optimizer memory untouched.
        const hold = (now: tf.Tensor, old: tf.Tensor) => tf.add(old, tf.mul(this.mask!, tf.sub(now, old)));
        du = tf.mul(du, this.mask);
        if (mNew) mNew = hold(mNew, M);
        if (vNew) vNew = hold(vNew, V);
      }
      return { next: tf.add(w, du), m: mNew ?? undefined, v: vNew ?? undefined, norm: nrm, sum: tf.add(this.lossSum, tf.mul(loss, rows.length)) };
    });
    this.flat.assign(r.next);
    if (r.m) this.m!.assign(r.m);
    if (r.v) this.v!.assign(r.v);
    for (const [k, s] of moments) { this.stats.get(k)!.assign(s); s.dispose(); }
    this.norm.dispose();
    this.norm = r.norm as tf.Scalar;
    this.lossSum.dispose();
    this.lossSum = r.sum as tf.Scalar;
    this.lossRows += rows.length;
    this.lastLoss.dispose();
    this.lastLoss = loss;
    tf.dispose([raw, r.next, ...(r.m ? [r.m] : []), ...(r.v ? [r.v] : [])]);

    this.step++;
    this.cursor += rows.length;
    if (this.cursor >= this.data.n) {
      this.epoch++;
      this.cursor = 0;
      this.order = this.shuffleRng.permutation(this.data.n);
    }
    return { size: rows.length, lr };
  }

  /** Reads the last batch loss, which also waits until every queued step has finished. */
  async settle(): Promise<{ loss: number; gradNorm: number }> {
    const both = tf.stack([this.lastLoss, this.norm]);
    const [loss, gradNorm] = await both.data();
    both.dispose();
    return { loss, gradNorm };
  }

  /** Example-weighted mean loss since the last call. */
  async takeLoss(): Promise<number> {
    const v = (await this.lossSum.data())[0] / Math.max(1, this.lossRows);
    this.lossSum.dispose();
    this.lossSum = tf.scalar(0);
    this.lossRows = 0;
    return v;
  }

  async stepEpoch(): Promise<{ loss: number }> {
    const e = this.epoch;
    let k = 0;
    do {
      this.stepBatch();
      if (++k % 16 === 0) await this.settle();
    } while (this.epoch === e);
    return { loss: await this.takeLoss() };
  }

  /**
   * Gradients at the current weights for the given rows, one array per parameter. Changes nothing:
   * looking at a gradient must not use up random numbers that training would have drawn.
   */
  async gradients(rows: Int32Array, training = true): Promise<{ loss: number; grads: Map<string, Float32Array> }> {
    const moments = new Map<string, tf.Tensor>();
    const random = this.noiseRng.getState();
    const [loss, g] = this.gradient(rows, moments, training);
    this.noiseRng.setState(random);
    const [l, flat] = [(await loss.data())[0], (await g.data()) as Float32Array];
    tf.dispose([loss, g, ...moments.values()]);
    return { loss: l, grads: new Map(this.slots.map((s) => [s.p.key, flat.slice(s.start, s.start + s.size)])) };
  }

  /** Raw outputs [n, width] in evaluation mode. Pass a device tensor to avoid uploading the same images again. */
  async predict(X: Float32Array | tf.Tensor, chunk = 512): Promise<Float32Array> {
    if (!(X instanceof tf.Tensor) && X.length === 0) return new Float32Array(0);
    const own = !(X instanceof tf.Tensor);
    const x = own ? tf.tensor(X as Float32Array, [X.length / sizeOf(this.data.shape), ...this.data.shape]) : (X as tf.Tensor);
    const n = x.shape[0]!;
    const out = tf.tidy(() => {
      const P = this.unpack(this.flat);
      const parts: tf.Tensor[] = [];
      for (let i = 0; i < n; i += chunk) parts.push(this.forward(tf.slice(x, i, Math.min(chunk, n - i)), P, false));
      return parts.length === 1 ? parts[0] : tf.concat(parts);
    });
    const v = (await out.data()) as Float32Array;
    out.dispose();
    if (own) x.dispose();
    return v;
  }

  // ---- state --------------------------------------------------------------

  /** Copies weights and running statistics into `host` in one transfer and returns it. */
  async sync(): Promise<Model> {
    const stats = [...this.stats.values()];
    const all = stats.length ? tf.tidy(() => tf.concat([this.flat, ...stats])) : this.flat;
    const v = Float64Array.from(await all.data());
    if (stats.length) all.dispose();
    this.host.unflatten(v);
    let o = this.size;
    for (const [k, s] of this.stats) {
      this.host.buffers.get(k)!.set(v.subarray(o, o + s.size));
      o += s.size;
    }
    return this.host;
  }

  /** Uploads whatever is in `host`, after the caller edited it. */
  push(): void {
    const put = (v: tf.Variable, a: Float64Array) => { const t = tf.tensor1d(Float32Array.from(a)); v.assign(t); t.dispose(); };
    put(this.flat, this.host.flatten());
    for (const [k, s] of this.stats) put(s, this.host.buffers.get(k)!);
  }

  async modelState(): Promise<ModelState> { return (await this.sync()).getState(); }

  /** The same format as the reference trainer, so either engine can continue the other's run. */
  async getState(): Promise<TrainerState> {
    const model = await this.modelState();
    const dump = async (v: tf.Variable | null): Promise<Record<string, number[]>> => {
      if (!v || this.t === 0) return {};
      const a = await v.data();
      return Object.fromEntries(this.slots.map((s) => [s.p.key, Array.from(a.slice(s.start, s.start + s.size))]));
    };
    const optimizer: OptimizerState = { t: this.t, m: await dump(this.m), v: await dump(this.v) };
    return {
      model, optimizer, epoch: this.epoch, step: this.step, cursor: this.cursor, order: Array.from(this.order),
      rng: [this.shuffleRng.getState(), this.noiseRng.getState()],
    };
  }

  setState(s: TrainerState): void {
    this.host.setState(s.model);
    this.push();
    this.t = s.optimizer.t;
    const load = (cur: tf.Variable | null, src: Record<string, number[]>): tf.Variable | null => {
      cur?.dispose();
      if (!Object.keys(src).length) return null;
      const a = new Float32Array(this.size);
      for (const q of this.slots) if (src[q.p.key]) a.set(src[q.p.key], q.start);
      return variable(tf.tensor1d(a));
    };
    this.m = load(this.m, s.optimizer.m);
    this.v = load(this.v, s.optimizer.v);
    this.epoch = s.epoch;
    this.step = s.step;
    this.cursor = s.cursor;
    this.order = Int32Array.from(s.order);
    this.shuffleRng.setState(s.rng[0]);
    this.noiseRng.setState(s.rng[1]);
  }

  dispose(): void {
    tf.dispose([this.flat, this.m, this.v, this.decay, this.mask, this.X, this.Y, this.weights, this.lossSum, this.norm, this.lastLoss, ...this.stats.values()].filter((t): t is tf.Tensor => !!t));
  }
}
