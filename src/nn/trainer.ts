/** Mini-batch training for any GraphSpec with the reference engine. Fully deterministic given its seed. */
import { RNG } from '../engine/rng';
import {
  Tensor, abs, add, bceWithLogits, gaussianNLL, huberLoss, mseLoss, mul, noGrad, sizeOf, softmaxCrossEntropy, sum,
} from '../engine/tensor';
import { Model, type Hook, type ModelState } from './model';
import {
  Optimizer, clipGradients, defaultOptimizer, scheduleFactor, type ClipMode, type OptimTarget, type OptimizerConfig, type OptimizerState, type ScheduleKind,
} from './optim';

export type LossKind = 'crossEntropy' | 'binaryCrossEntropy' | 'mse' | 'huber' | 'gaussianNLL';

export interface TrainConfig {
  optimizer: OptimizerConfig;
  schedule: ScheduleKind;
  batchSize: number;
  epochs: number;
  clip: ClipMode;
  clipLimit: number;
  l1: number;
  /** Data augmentation: standard deviation of fresh Gaussian noise added to every training input, in standardized units. */
  augment?: number;
  earlyStopping: boolean;
  patience: number;
  seed: number;
}

export const defaultTrain: TrainConfig = {
  optimizer: { ...defaultOptimizer }, schedule: 'constant', batchSize: 32, epochs: 300, clip: 'none', clipLimit: 1,
  l1: 0, earlyStopping: false, patience: 30, seed: 1,
};

export interface TrainData {
  X: Float64Array;
  y: Float64Array;
  n: number;
  /** Shape of one example. */
  shape: number[];
}

export interface StepResult {
  loss: number;
  gradNorm: number;
  lr: number;
  size: number;
}

export interface TrainerState {
  model: ModelState;
  optimizer: OptimizerState;
  epoch: number;
  step: number;
  cursor: number;
  order: number[];
  rng: number[][];
}

export function lossTensor(kind: LossKind, out: Tensor, y: ArrayLike<number>): Tensor {
  switch (kind) {
    case 'crossEntropy': return softmaxCrossEntropy(out, y);
    case 'binaryCrossEntropy': return bceWithLogits(out, y);
    case 'mse': return mseLoss(out, y);
    case 'huber': return huberLoss(out, y);
    case 'gaussianNLL': return gaussianNLL(out, y);
  }
}

/** The loss of raw outputs that were already computed, for example by another engine. */
export function lossValue(kind: LossKind, out: Float64Array, y: ArrayLike<number>): number {
  return y.length ? noGrad(() => lossTensor(kind, new Tensor(out, [y.length, out.length / y.length]), y).item()) : NaN;
}

export class Trainer {
  model: Model;
  opt: Optimizer;
  cfg: TrainConfig;
  loss: LossKind;
  data: TrainData;
  epoch = 0;
  step = 0;
  /** Position inside the current epoch's shuffled order. */
  cursor = 0;
  order: Int32Array;
  lastBatch: Int32Array = new Int32Array(0);
  private shuffleRng: RNG;
  private noiseRng: RNG;
  /** Applied on every training and evaluation pass; used for ablations. */
  hook?: Hook;

  constructor(model: Model, loss: LossKind, data: TrainData, cfg: TrainConfig) {
    this.model = model;
    this.loss = loss;
    this.data = data;
    this.cfg = cfg;
    this.opt = new Optimizer(cfg.optimizer);
    const r = new RNG(cfg.seed);
    this.shuffleRng = r.fork('shuffle');
    this.noiseRng = r.fork('noise');
    this.order = this.shuffleRng.permutation(data.n);
  }

  get batchesPerEpoch(): number {
    return Math.max(1, Math.ceil(this.data.n / this.batchSize));
  }
  get batchSize(): number {
    return Math.max(1, Math.min(this.cfg.batchSize, this.data.n));
  }
  /** Learning rate the next step will use. */
  get lr(): number {
    const t = this.epoch + this.cursor / Math.max(1, this.data.n);
    return this.cfg.optimizer.lr * scheduleFactor(this.cfg.schedule, t, this.cfg.epochs);
  }

  batch(idx: ArrayLike<number>): { x: Tensor; y: Float64Array } {
    const s = sizeOf(this.data.shape);
    const X = new Float64Array(idx.length * s);
    const w = this.data.y.length / this.data.n;
    const y = new Float64Array(idx.length * w);
    for (let i = 0; i < idx.length; i++) {
      X.set(this.data.X.subarray(idx[i] * s, (idx[i] + 1) * s), i * s);
      for (let j = 0; j < w; j++) y[i * w + j] = this.data.y[idx[i] * w + j];
    }
    return { x: new Tensor(X, [idx.length, ...this.data.shape]), y };
  }

  peekBatch(): Int32Array {
    return this.order.slice(this.cursor, this.cursor + this.batchSize);
  }

  /** Forward and backward on the given rows without touching the weights. Returns the data loss. */
  computeGradients(idx: ArrayLike<number>, training = true, hook: Hook | undefined = this.hook): number {
    const { x, y } = this.batch(idx);
    const jitter = this.cfg.augment ?? 0;
    if (training && jitter > 0) for (let i = 0; i < x.data.length; i++) x.data[i] += this.noiseRng.normal(0, jitter);
    this.model.zeroGrad();
    const out = this.model.forward(x, { training, rng: this.noiseRng, hook });
    const data = lossTensor(this.loss, out, y);
    let total = data;
    if (this.cfg.l1 > 0)
      for (const p of this.model.trainable) if (p.kind === 'weight') total = add(total, mul(sum(abs(p.tensor)), this.cfg.l1));
    if (total.requiresGrad) total.backward();
    return data.item();
  }

  targets(): OptimTarget[] {
    return this.model.trainable.map((p) => ({ key: p.key, data: p.tensor.data, grad: p.tensor.grad, decay: p.kind === 'weight' }));
  }

  stepBatch(): StepResult {
    const idx = this.peekBatch();
    this.lastBatch = idx;
    const lr = this.lr;
    this.opt.cfg = this.cfg.optimizer;
    const loss = this.computeGradients(idx);
    const targets = this.targets();
    const gradNorm = clipGradients(targets.map((t) => t.grad), this.cfg.clip, this.cfg.clipLimit);
    this.opt.step(targets, lr);
    this.step++;
    this.cursor += idx.length;
    if (this.cursor >= this.data.n) {
      this.epoch++;
      this.cursor = 0;
      this.order = this.shuffleRng.permutation(this.data.n);
    }
    return { loss, gradNorm, lr, size: idx.length };
  }

  /** Runs to the end of the current epoch and returns the example-weighted mean batch loss. */
  stepEpoch(): StepResult {
    const e = this.epoch;
    let loss = 0;
    let n = 0;
    let r: StepResult;
    do {
      r = this.stepBatch();
      loss += r.loss * r.size;
      n += r.size;
    } while (this.epoch === e);
    return { ...r, loss: loss / n };
  }

  /** Raw outputs, evaluated in chunks without recording a graph. */
  predict(X: Float64Array, shape = this.data.shape, hook: Hook | undefined = this.hook, chunk = 1024): Float64Array {
    return predict(this.model, X, shape, hook, chunk);
  }

  evalLoss(X: Float64Array, y: Float64Array): number {
    const n = X.length / sizeOf(this.data.shape);
    if (n === 0) return NaN;
    const out = this.predict(X);
    return noGrad(() => lossTensor(this.loss, new Tensor(out, [n, out.length / n]), y).item());
  }

  getState(): TrainerState {
    return {
      model: this.model.getState(), optimizer: this.opt.getState(), epoch: this.epoch, step: this.step, cursor: this.cursor,
      order: Array.from(this.order), rng: [this.shuffleRng.getState(), this.noiseRng.getState()],
    };
  }
  setState(s: TrainerState): void {
    if (s.order.length !== this.data.n || s.cursor < 0 || s.cursor >= this.data.n)
      throw new Error(`This checkpoint was made with ${s.order.length} training examples, but there are ${this.data.n} now.`);
    this.model.setState(s.model);
    this.opt.setState(s.optimizer);
    this.epoch = s.epoch;
    this.step = s.step;
    this.cursor = s.cursor;
    this.order = Int32Array.from(s.order);
    this.shuffleRng.setState(s.rng[0]);
    this.noiseRng.setState(s.rng[1]);
  }
}

export function predict(model: Model, X: Float64Array, shape: number[], hook?: Hook, chunk = 1024): Float64Array {
  const s = sizeOf(shape);
  const n = X.length / s;
  const width = sizeOf(model.info.nodes[model.spec.output].shape!);
  const out = new Float64Array(n * width);
  noGrad(() => {
    for (let i = 0; i < n; i += chunk) {
      const m = Math.min(chunk, n - i);
      out.set(model.forward(new Tensor(X.subarray(i * s, (i + m) * s), [m, ...shape]), { hook }).data, i * width);
    }
  });
  return out;
}

/** Turns raw network outputs into class probabilities [n, K]. A single logit is read as P(class 1). */
export function toProbabilities(out: Float64Array, n: number, K: number): Float64Array {
  const w = out.length / n;
  const p = new Float64Array(n * K);
  if (w === 1) {
    for (let i = 0; i < n; i++) {
      const q = out[i] >= 0 ? 1 / (1 + Math.exp(-out[i])) : Math.exp(out[i]) / (1 + Math.exp(out[i]));
      p[2 * i] = 1 - q;
      p[2 * i + 1] = q;
    }
    return p;
  }
  for (let i = 0; i < n; i++) {
    let mx = -Infinity;
    for (let j = 0; j < K; j++) mx = Math.max(mx, out[i * K + j]);
    let z = 0;
    for (let j = 0; j < K; j++) z += p[i * K + j] = Math.exp(out[i * K + j] - mx);
    for (let j = 0; j < K; j++) p[i * K + j] /= z;
  }
  return p;
}
