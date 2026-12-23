/** Trains any custom graph on one of the lab's tasks and reports how each layer is doing. */
import { rowAccuracy, rmse } from './score';
import { poolImages, type Digits } from '../data/digits';
import { RNG } from '../engine/rng';
import { analyzeGraph, type GraphSpec } from '../nn/layers';
import { Model, type ModelState } from '../nn/model';
import { prepare, type LabConfig } from '../nn/session';
import { TfTrainer, unsupportedNodes } from '../nn/tf/trainer';
import { describeBackend, type BackendReport } from '../nn/tf/types';
import { Trainer, lossValue, type LossKind, type TrainConfig } from '../nn/trainer';
import type { LoopTask } from '../workers/loop';
import { letterData, taskShape, type TaskId } from './tasks';

export interface ArchConfig {
  graph: GraphSpec;
  task: TaskId;
  lab: LabConfig;
  train: TrainConfig;
  seed: number;
  examples: number;
  base: string;
}

export interface Point { epoch: number; step: number; train: number; val: number; trainMetric: number; valMetric: number }
export interface ArchSnap {
  step: number;
  epoch: number;
  epochs: number;
  history: Point[];
  /** Per node: root-mean-square gradient and weight over its parameters, on one fixed batch. */
  layers: Record<string, { grad: number; weight: number }>;
  engine: string;
  metric: 'accuracy' | 'rmse';
  chance: number | null;
  counts: { train: number; val: number };
}

export interface Problem { X: Float64Array; y: Float64Array; n: number; vX: Float64Array; vy: Float64Array; vn: number; shape: number[]; loss: LossKind; classes: number }

export function loadProblem(c: Pick<ArchConfig, 'task' | 'lab' | 'examples'>, digits?: Digits): Problem {
  const s = taskShape(c.task, c.lab);
  const base = { shape: s.input, loss: s.loss, classes: s.classes };
  if (c.task === 'letters') {
    const t = letterData(c.examples, c.lab.data.seed);
    const v = letterData(400, c.lab.data.seed + 100003);
    return { ...base, X: t.X, y: t.y, n: c.examples, vX: v.X, vy: v.y, vn: 400 };
  }
  if (c.task === 'digits') {
    const d = digits!;
    const order = new RNG(c.lab.data.seed).fork('digits').permutation(d.trainY.length);
    const pick = (idx: Int32Array) => {
      const X = new Float32Array(idx.length * 784);
      idx.forEach((i, k) => X.set(d.trainX.subarray(i * 784, (i + 1) * 784), k * 784));
      return { X: Float64Array.from(poolImages(X, 28, 2)), y: Float64Array.from(idx, (i) => d.trainY[i]) };
    };
    const n = Math.min(c.examples, 5000);
    const t = pick(order.slice(0, n));
    const v = pick(order.slice(5500));
    return { ...base, X: t.X, y: t.y, n, vX: v.X, vy: v.y, vn: 500 };
  }
  const p = prepare(c.lab);
  const rows = (k: 0 | 1) => {
    const idx = p.idx[k];
    const X = new Float64Array(idx.length * p.d);
    idx.forEach((i, r) => X.set(p.X.subarray(i * p.d, (i + 1) * p.d), r * p.d));
    return { X, y: Float64Array.from(idx, (i) => p.ds.y[i]) };
  };
  const t = rows(0);
  const v = rows(1);
  return { ...base, X: t.X, y: t.y, n: t.y.length, vX: v.X, vy: v.y, vn: v.y.length };
}

const regression = (l: LossKind) => l === 'mse' || l === 'huber' || l === 'gaussianNLL';

export class ArchTask implements LoopTask {
  private ref: Trainer | null = null;
  private tf: TfTrainer | null = null;
  private history: Point[] = [];
  private readonly probe: Int32Array;
  private target: number;
  readonly problem: Problem;

  constructor(readonly cfg: ArchConfig, digits: Digits | undefined, private readonly backend: BackendReport | null) {
    const info = analyzeGraph(cfg.graph);
    if (!info.ok) throw new Error(info.errors[0].message);
    this.problem = loadProblem(cfg, digits);
    const p = this.problem;
    if (backend) this.tf = new TfTrainer(cfg.graph, cfg.seed, p.loss, { X: Float32Array.from(p.X), y: p.y, n: p.n, shape: p.shape }, cfg.train);
    else this.ref = new Trainer(new Model(cfg.graph, cfg.seed), p.loss, { X: p.X, y: p.y, n: p.n, shape: p.shape }, cfg.train);
    this.probe = Int32Array.from({ length: Math.min(p.n, 64) }, (_, i) => i);
    this.target = cfg.train.epochs;
  }

  private get at(): { epoch: number; step: number } { return this.ref ?? this.tf!; }

  private async score(X: Float64Array, y: Float64Array, n: number): Promise<{ loss: number; metric: number }> {
    const p = this.problem;
    const out = this.tf ? Float64Array.from(await this.tf.predict(Float32Array.from(X))) : this.ref!.predict(X);
    const loss = lossValue(p.loss, out, y);
    return { loss, metric: regression(p.loss) ? rmse(out, y, n) : rowAccuracy(out, y, n) };
  }

  private async record(): Promise<void> {
    const p = this.problem;
    const m = Math.min(p.n, 500);
    const t = await this.score(p.X.subarray(0, m * p.X.length / p.n), p.y.subarray(0, m), m);
    const v = p.vn ? await this.score(p.vX, p.vy, p.vn) : { loss: NaN, metric: NaN };
    this.history.push({ epoch: this.at.epoch, step: this.at.step, train: t.loss, val: v.loss, trainMetric: t.metric, valMetric: v.metric });
  }

  async init(): Promise<this> { await this.record(); return this; }

  async step(): Promise<boolean> {
    if (this.at.epoch >= this.target) this.target += this.cfg.train.epochs;
    const before = this.at.epoch;
    if (this.tf) {
      // A handful of batches per slice keeps the page responsive on slow devices.
      for (let i = 0; i < 8 && this.tf.epoch === before; i++) this.tf.stepBatch();
      await this.tf.settle();
    } else this.ref!.stepBatch();
    if (this.at.epoch !== before) {
      await this.record();
      const last = this.history[this.history.length - 1];
      if (!Number.isFinite(last.train)) throw new Error('The loss is no longer a finite number. Lower the learning rate and reset.');
    }
    return this.at.epoch >= this.target;
  }

  /** Gradients on one fixed batch, computed without changing any weight. */
  private async layers(): Promise<ArchSnap['layers']> {
    const out: ArchSnap['layers'] = {};
    const put = (node: string, g: ArrayLike<number> | null | undefined, w: ArrayLike<number>) => {
      const o = (out[node] ??= { grad: 0, weight: 0, n: 0 } as never) as { grad: number; weight: number; n: number };
      for (let i = 0; i < w.length; i++) { o.weight += w[i] ** 2; if (g) o.grad += g[i] ** 2; }
      o.n += w.length;
    };
    if (this.tf) {
      const { grads } = await this.tf.gradients(this.probe, false);
      const model = await this.tf.sync();
      for (const p of model.params.values()) put(p.node, p.trainable ? grads.get(p.key) : null, p.tensor.data);
    } else {
      const t = this.ref!;
      t.computeGradients(this.probe, false);
      for (const p of t.model.params.values()) put(p.node, p.trainable ? p.tensor.grad : null, p.tensor.data);
      t.model.zeroGrad();
    }
    for (const k of Object.keys(out)) {
      const o = out[k] as { grad: number; weight: number; n?: number };
      o.grad = Math.sqrt(o.grad / o.n!);
      o.weight = Math.sqrt(o.weight / o.n!);
      delete o.n;
    }
    return out;
  }

  async snapshot(): Promise<ArchSnap> {
    const p = this.problem;
    const reg = regression(p.loss);
    return {
      step: this.at.step, epoch: this.at.epoch, epochs: this.target, history: this.history.slice(), layers: await this.layers(),
      engine: this.backend ? describeBackend(this.backend) : 'JavaScript reference engine, 64-bit floats', metric: reg ? 'rmse' : 'accuracy',
      chance: reg ? null : 1 / p.classes, counts: { train: p.n, val: p.vn },
    };
  }

  async call(name: string): Promise<ModelState> {
    if (name !== 'state') throw new Error(`Unknown request ${name}`);
    return this.ref ? this.ref.model.getState() : this.tf!.modelState();
  }

  dispose(): void { this.tf?.dispose(); }
}

/** Images are worth accelerating. Small tables and short sequences are faster on the reference engine. */
export const wantsAccelerator = (c: Pick<ArchConfig, 'task' | 'graph'>): boolean => c.task === 'digits' && unsupportedNodes(c.graph).length === 0;
