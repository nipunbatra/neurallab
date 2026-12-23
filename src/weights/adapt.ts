/** Fine-tuning a trained network on a shifted task: everything, chosen layers only, or a low-rank update. */
import { RNG } from '../engine/rng';
import { Tensor, matmul, add, noGrad } from '../engine/tensor';
import { Session, type LabConfig } from '../nn/session';
import { Model, type ModelState } from '../nn/model';
import { Optimizer } from '../nn/optim';
import { Trainer, lossTensor, predict, toProbabilities, type LossKind, type TrainData } from '../nn/trainer';
import { regressionReport } from '../engine/metrics';

export type ShiftKind = 'rotate' | 'move' | 'relabel';
export interface AdaptConfig {
  config: LabConfig;
  state: ModelState;
  shift: ShiftKind;
  /** Degrees for a rotation, data units for a move. */
  amount: number;
  rank: number;
  lr: number;
  epochs: number;
  methods: Method[];
  seed: number;
}
export type Method = 'full' | 'first' | 'last' | 'lora';
export const METHODS: { value: Method; label: string }[] = [
  { value: 'full', label: 'All weights' }, { value: 'first', label: 'First layer only' }, { value: 'last', label: 'Last layer only' }, { value: 'lora', label: 'Low-rank update' },
];

/** Moves raw inputs (and, for `relabel`, targets) to make the new task. */
export function shiftRaw(X: Float64Array, d: number, kind: ShiftKind, amount: number): Float64Array {
  const out = X.slice();
  const c = Math.cos((amount * Math.PI) / 180);
  const s = Math.sin((amount * Math.PI) / 180);
  for (let i = 0; i < X.length; i += d) {
    if (kind === 'rotate' && d > 1) { out[i] = c * X[i] - s * X[i + 1]; out[i + 1] = s * X[i] + c * X[i + 1]; }
    else if (kind === 'move') out[i] = X[i] + amount;
  }
  return out;
}
export const shiftTargets = (y: Float64Array, task: string, K: number, kind: ShiftKind): Float64Array =>
  kind !== 'relabel' ? y.slice() : y.map((v) => (task === 'classification' ? K - 1 - v : -v));

/**
 * W + (α/r)·A·B with W frozen, A random and B zero, so training starts exactly at the original network.
 * With this library's [in, out] weights, A is [in, r] and B is [r, out].
 */
export class LoraModel {
  readonly factors: { key: string; A: Tensor; B: Tensor; base: Tensor }[] = [];
  constructor(readonly model: Model, readonly rank: number, seed: number, readonly scale = 1) {
    const r = new RNG(seed);
    for (const p of model.params.values()) {
      p.tensor.requiresGrad = false;
      p.trainable = false;
      if (p.kind !== 'weight' || p.tensor.rank !== 2) continue;
      const [n, m] = p.tensor.shape;
      const k = Math.min(rank, n, m);
      if (k < 1) continue;
      const A = new Tensor(Float64Array.from({ length: n * k }, () => r.normal(0, 1 / Math.sqrt(k))), [n, k], true);
      const B = Tensor.zeros([k, m], true);
      this.factors.push({ key: p.key, A, B, base: p.tensor });
    }
  }
  get trainable(): number { return this.factors.reduce((s, f) => s + f.A.size + f.B.size, 0); }
  /** Puts W + AB into the model, recorded for backpropagation when gradients are on. */
  bind(): void {
    for (const f of this.factors) this.model.params.get(f.key)!.tensor = add(f.base, matmul(f.A, f.B).mul(this.scale));
  }
  /** Ordinary weights with the update folded in. */
  merged(): ModelState {
    noGrad(() => this.bind());
    return this.model.getState();
  }
}

interface Runner { method: Method; trainable: number; step(): void; state(): ModelState }

export interface AdaptSnap {
  epoch: number;
  done: boolean;
  methods: { method: Method; trainable: number; target: { loss: number; metric: number }; source: { loss: number; metric: number }; curve: number[]; sourceCurve: number[]; field: Float32Array; updateRank: { key: string; S: number[] }[] }[];
  before: { target: { loss: number; metric: number }; source: { loss: number; metric: number }; field: Float32Array };
  total: number;
  fieldSize: number;
  points: { X: Float64Array; y: Float64Array; split: Uint8Array };
}

export class AdaptTask {
  readonly session: Session;
  readonly loss: LossKind;
  readonly data: TrainData;
  readonly val: { X: Float64Array; y: Float64Array };
  readonly srcVal: { X: Float64Array; y: Float64Array };
  readonly raw: { X: Float64Array; y: Float64Array };
  runners: Runner[];
  epoch = 0;
  private curves = new Map<Method, { t: number[]; s: number[] }>();
  constructor(readonly cfg: AdaptConfig) {
    const s = (this.session = new Session(cfg.config));
    s.trainer.model.setState(cfg.state);
    const { ds, idx, d } = s.prep;
    this.loss = s.info.loss;
    const rawX = shiftRaw(ds.X, ds.d, cfg.shift, cfg.amount);
    const y = shiftTargets(ds.y, ds.task, ds.classes, cfg.shift);
    this.raw = { X: rawX, y };
    // The scaler belongs to the pretrained model, so the new data passes through the old one.
    const X = s.prep.transform(rawX);
    const rows = (A: Float64Array, w: number, ix: ArrayLike<number>) => { const o = new Float64Array(ix.length * w); for (let i = 0; i < ix.length; i++) o.set(A.subarray(ix[i] * w, (ix[i] + 1) * w), i * w); return o; };
    this.data = { X: rows(X, d, idx[0]), y: rows(y, 1, idx[0]), n: idx[0].length, shape: [d] };
    const ev = idx[1].length ? idx[1] : idx[0];
    this.val = { X: rows(X, d, ev), y: rows(y, 1, ev) };
    this.srcVal = { X: rows(s.prep.X, d, ev), y: rows(ds.y, 1, ev) };
    this.runners = cfg.methods.map((m) => this.runner(m));
    for (const r of this.runners) this.curves.set(r.method, { t: [this.score(r.state(), this.val).loss], s: [this.score(r.state(), this.srcVal).loss] });
  }
  private runner(method: Method): Runner {
    const { cfg } = this;
    const model = Model.fromState(this.session.info.graph, cfg.state);
    const train = { ...cfg.config.train, optimizer: { ...cfg.config.train.optimizer, kind: 'adam' as const, lr: cfg.lr, weightDecay: 0 }, l1: 0, schedule: 'constant' as const, seed: cfg.seed, epochs: cfg.epochs };
    const t = new Trainer(model, this.loss, this.data, train);
    if (method === 'lora') {
      const lora = new LoraModel(model, cfg.rank, cfg.seed);
      const opt = new Optimizer(train.optimizer);
      const noise = new RNG(cfg.seed);
      let order = noise.permutation(this.data.n);
      return {
        method, trainable: lora.trainable, state: () => lora.merged(),
        step: () => {
          for (let i = 0; i < this.data.n; i += t.batchSize) {
            const { x, y } = t.batch(order.slice(i, i + t.batchSize));
            lora.bind();
            for (const f of lora.factors) { f.A.grad = null; f.B.grad = null; }
            const l = lossTensor(this.loss, model.forward(x, { training: true, rng: noise }), y);
            if (l.requiresGrad) l.backward();
            opt.step(lora.factors.flatMap((f) => [{ key: `${f.key}.A`, data: f.A.data, grad: f.A.grad, decay: false }, { key: `${f.key}.B`, data: f.B.data, grad: f.B.grad, decay: false }]), cfg.lr);
          }
          order = noise.permutation(this.data.n);
        },
      };
    }
    const dense = this.session.info.graph.nodes.filter((n) => n.type === 'dense').map((n) => n.id);
    const keep = method === 'first' ? dense[0] : dense[dense.length - 1];
    if (method !== 'full') for (const n of this.session.info.graph.nodes) if (n.id !== keep) model.setFrozen(n.id, true);
    return { method, trainable: model.trainable.reduce((s, p) => s + p.tensor.size, 0), step: () => { t.stepEpoch(); }, state: () => model.getState() };
  }
  score(state: ModelState, d: { X: Float64Array; y: Float64Array }): { loss: number; metric: number } {
    const model = Model.fromState(this.session.info.graph, state);
    const out = predict(model, d.X, this.data.shape);
    const n = d.y.length;
    const w = out.length / n;
    const loss = noGrad(() => lossTensor(this.loss, new Tensor(out, [n, w]), d.y).item());
    if (this.session.info.task === 'regression') return { loss, metric: regressionReport(d.y, Float64Array.from({ length: n }, (_, i) => out[i * w])).rmse };
    const K = this.session.info.classes;
    const P = toProbabilities(out, n, K);
    let ok = 0;
    for (let i = 0; i < n; i++) { let b = 0; for (let k = 1; k < K; k++) if (P[i * K + k] > P[i * K + b]) b = k; if (b === d.y[i]) ok++; }
    return { loss, metric: ok / n };
  }
  step(): boolean {
    for (const r of this.runners) {
      r.step();
      const c = this.curves.get(r.method)!;
      const st = r.state();
      c.t.push(this.score(st, this.val).loss);
      c.s.push(this.score(st, this.srcVal).loss);
    }
    return ++this.epoch >= this.cfg.epochs;
  }
  private field(state: ModelState): Float32Array {
    this.session.trainer.model.setState(state);
    return this.session.outputField(this.session.info.task === 'regression' ? 160 : 44);
  }
  snapshot(update: (key: string, delta: Float64Array, shape: number[]) => number[]): AdaptSnap {
    const { cfg } = this;
    const reg = this.session.info.task === 'regression';
    return {
      epoch: this.epoch, done: this.epoch >= cfg.epochs, fieldSize: reg ? 160 : 44, total: this.session.trainer.model.info.totalParams,
      points: { X: this.raw.X, y: this.raw.y, split: this.session.prep.ds.split },
      before: { target: this.score(cfg.state, this.val), source: this.score(cfg.state, this.srcVal), field: this.field(cfg.state) },
      methods: this.runners.map((r) => {
        const st = r.state();
        const c = this.curves.get(r.method)!;
        return {
          method: r.method, trainable: r.trainable, target: this.score(st, this.val), source: this.score(st, this.srcVal), curve: c.t.slice(), sourceCurve: c.s.slice(), field: this.field(st),
          updateRank: Object.entries(st.params).filter(([, p]) => p.shape.length === 2).map(([key, p]) => ({ key, S: update(key, Float64Array.from(p.data, (v, i) => v - cfg.state.params[key].data[i]), p.shape) })),
        };
      }),
    };
  }
}
