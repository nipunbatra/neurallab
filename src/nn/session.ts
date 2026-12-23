/**
 * A playground session: one dataset, one network, one trainer, and the
 * measurements the interface draws. It is plain TypeScript with no DOM
 * access, so the web worker, the test suite and the experiment sweeps all run
 * exactly the same code.
 */
import { Tensor, noGrad } from '../engine/tensor';
import {
  classificationReport, histogram, regressionReport, type ClassificationReport, type RegressionReport,
} from '../engine/metrics';
import { cholSolve, cholesky, gram, matTVec, matVec } from '../engine/linalg';
import { pca } from '../classical';
import {
  TEST, TRAIN, VAL, applyScaler, defaultData, featurize, fitScaler, generate, indicesOf, take, takeRows,
  type DataConfig, type Dataset, type FeatureId, type Scaler, type ScalerKind,
} from '../data/tabular';
import { buildMlp, type Activation, type GraphSpec, type InitScheme } from './layers';
import { Model, type Hook } from './model';
import { Trainer, defaultTrain, lossTensor, toProbabilities, type LossKind, type TrainConfig, type TrainerState } from './trainer';

export interface NetConfig {
  hidden: number[];
  activation: Activation;
  init: InitScheme;
  initScale: number;
  norm: 'none' | 'batch' | 'layer';
  dropout: number;
  residual: boolean;
}

export type LossChoice = 'auto' | 'mse' | 'huber' | 'gaussianNLL' | 'crossEntropy';

export interface LabConfig {
  data: DataConfig;
  features: FeatureId[];
  scaler: ScalerKind;
  net: NetConfig;
  /** When present, replaces `net`: a graph drawn in the architecture lab. */
  graph?: GraphSpec | null;
  loss: LossChoice;
  train: TrainConfig;
  /** Seeds the initial weights. The data and the shuffling have seeds of their own. */
  seed: number;
}

export const defaultConfig: LabConfig = {
  data: { ...defaultData },
  features: ['x1', 'x2'],
  scaler: 'standard',
  net: { hidden: [6, 4], activation: 'tanh', init: 'glorotUniform', initScale: 1, norm: 'none', dropout: 0, residual: false },
  graph: null,
  loss: 'auto',
  train: { ...defaultTrain },
  seed: 1,
};

export interface HistoryPoint {
  epoch: number;
  step: number;
  train: number;
  val: number;
  trainMetric: number; // accuracy, or RMSE for regression
  valMetric: number;
  gradNorm: number;
  lr: number;
  /** Only filled while the test set is open. */
  test?: number;
  testMetric?: number;
}

export interface LayerStats {
  id: string;
  units: number;
  pre: { lo: number; hi: number; counts: number[] };
  out: { lo: number; hi: number; counts: number[] };
  grad: { lo: number; hi: number; counts: number[] };
  outMean: number;
  outStd: number;
  /** Per-unit share of training points with zero gradient through the activation. */
  dead: number[];
  /** Per-unit share of training points where a squashing activation is flat (|slope| below 5% of its peak). */
  saturated: number[];
  weightNorm: number;
  gradNorm: number;
  updateRatio: number;
  /** RMS of dLoss/d(output) for this layer: the signal backpropagation delivers. */
  signal: number;
}

export interface UnitField {
  id: string;
  units: number;
  /** units × G × G activations, row 0 at the top (largest x₂). */
  data: Float32Array;
  lo: number;
  hi: number;
}

export interface Representation {
  id: string;
  /** n × 2 */
  xy: Float32Array;
  method: 'raw' | 'pca';
  explained: number;
  /** Accuracy of the best straight line (least squares) on this layer's features. */
  linearSeparability: number;
}

export interface ParamView {
  key: string;
  shape: number[];
  kind: string;
  data: Float64Array;
  grad: Float64Array | null;
  update: Float64Array | null;
}

export interface Snapshot {
  epoch: number;
  step: number;
  lr: number;
  batchLoss: number;
  gradNorm: number;
  trainMs: number;
  history: HistoryPoint[];
  historyStart: number;
  /** Loss and accuracy (or RMSE) of the current weights, including any interventions. */
  /** Scores of the current weights. Test scores exist only while the test set is open. */
  now: { train: number; val: number; trainMetric: number; valMetric: number; test?: number; testMetric?: number };
  /** Classification: G×G×K probabilities. Regression: G predictions, then G standard deviations if modelled. */
  field: Float32Array;
  fieldSize: number;
  fields: UnitField[];
  unitSize: number;
  stats: LayerStats[];
  reps: Representation[];
  params: ParamView[];
  frozen: string[];
  ablated: Record<string, number[]>;
  message: string | null;
  done: boolean;
}

export interface SessionInfo {
  task: 'classification' | 'regression';
  classes: number;
  inputNames: string[];
  graph: GraphSpec;
  loss: LossKind;
  dataset: Dataset;
  /** Domain drawn in the output plot, in original data units. */
  domain: Domain;
  /** Region of the first two inputs covered by the unit thumbnails. */
  unitDomain: Domain;
  scaler: Scaler;
  baseline: number;
}

export interface Domain {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

const KINDS_WITH_UNITS = new Set(['input', 'dense', 'activation', 'batchnorm', 'layernorm', 'add', 'concat', 'dropout']);

export function outputDim(task: string, classes: number, loss: LossChoice): number {
  if (task === 'classification') return classes === 2 ? 1 : classes;
  return loss === 'gaussianNLL' ? 2 : 1;
}

export function resolveLoss(task: string, classes: number, choice: LossChoice): LossKind {
  if (task === 'classification') return classes === 2 ? 'binaryCrossEntropy' : 'crossEntropy';
  return choice === 'huber' || choice === 'gaussianNLL' ? choice : 'mse';
}

export interface Prepared {
  ds: Dataset;
  X: Float64Array;
  d: number;
  names: string[];
  scaler: Scaler;
  idx: [Int32Array, Int32Array, Int32Array];
  /** Maps original inputs [n, ds.d] to network inputs [n, d]. */
  transform(raw: Float64Array): Float64Array;
}

/** Generates data, applies feature maps, and fits the scaler on the training rows only. */
export function prepare(cfg: Pick<LabConfig, 'data' | 'features' | 'scaler'>): Prepared {
  const ds = generate(cfg.data);
  if (ds.n === 0) throw new Error('This dataset has no points yet. Draw some, or choose another dataset.');
  const f = featurize(ds.X, ds.d, cfg.features);
  const idx: Prepared['idx'] = [indicesOf(ds, TRAIN), indicesOf(ds, VAL), indicesOf(ds, TEST)];
  if (idx[0].length === 0) throw new Error('No training points are left after splitting. Add points or lower the validation and test shares.');
  const scaler = fitScaler(cfg.scaler, takeRows(f.X, f.d, idx[0]), f.d);
  return {
    ds, X: applyScaler(scaler, f.X), d: f.d, names: f.names, scaler, idx,
    transform: (raw) => applyScaler(scaler, featurize(raw, ds.d, cfg.features).X),
  };
}

export function graphFor(cfg: LabConfig, inputDim: number, outDim: number): GraphSpec {
  if (cfg.graph) {
    const g: GraphSpec = structuredClone(cfg.graph);
    const inp = g.nodes.find((n) => n.type === 'input')!;
    inp.shape = [inputDim];
    const out = g.nodes.find((n) => n.id === g.output)!;
    if (out.type !== 'dense') throw new Error('The output node of a playground network must be a dense layer.');
    out.units = outDim;
    out.activation = 'linear';
    return g;
  }
  return buildMlp({ inputDim, outputDim: outDim, ...cfg.net });
}

/** Units silenced and layers held fixed by hand. They are part of what a network computes, so they are saved with it. */
export interface Interventions { frozen: string[]; ablated: Record<string, number[]> }

/** Everything about one moment of training, taken together so that no two parts can disagree. */
export interface Capture extends Interventions {
  state: TrainerState;
  now: Snapshot['now'];
  history: HistoryPoint[];
  epoch: number;
  step: number;
  trainMs: number;
  message: string | null;
}

export class Session {
  cfg: LabConfig;
  prep: Prepared;
  trainer: Trainer;
  info: SessionInfo;
  history: HistoryPoint[] = [];
  ablated: Record<string, Set<number>> = {};
  frozen = new Set<string>();
  testOpen = false;
  message: string | null = null;
  done = false;
  trainMs = 0;
  private batchLoss = NaN;
  private gradNorm = NaN;
  private best = { val: Infinity, epoch: 0, state: null as TrainerState | null };
  private sent = 0;
  private repIdx: Int32Array;
  private grid: { size: number; domain: Domain; X: Float64Array } | null = null;
  private unitGrid: Float64Array | null = null;
  readonly unitSize = 26;

  constructor(cfg: LabConfig) {
    this.cfg = cfg;
    this.prep = prepare(cfg);
    const { ds } = this.prep;
    const outDim = outputDim(ds.task, ds.classes, cfg.loss);
    const graph = graphFor(cfg, this.prep.d, outDim);
    const loss = resolveLoss(ds.task, ds.classes, cfg.loss);
    this.trainer = this.makeTrainer(graph, loss);
    this.repIdx = this.prep.idx[0].slice(0, 260);
    this.info = {
      task: ds.task, classes: ds.classes, inputNames: this.prep.names, graph, loss, dataset: ds, scaler: this.prep.scaler,
      domain: domainOf(ds, cfg.data), unitDomain: inputDomain(ds, cfg.data), baseline: this.baseline(),
    };
    this.record(NaN, NaN);
  }

  private makeTrainer(graph: GraphSpec, loss: LossKind): Trainer {
    const { ds, X, d, idx } = this.prep;
    const model = new Model(graph, this.cfg.seed);
    const t = new Trainer(
      model, loss, { X: takeRows(X, d, idx[0]), y: take(ds.y, idx[0]), n: idx[0].length, shape: [d] }, this.cfg.train,
    );
    t.hook = this.hook;
    return t;
  }

  /** Accuracy of always guessing the training majority, or RMSE of always guessing the training mean. */
  private baseline(): number {
    const { ds, idx } = this.prep;
    const y = take(ds.y, idx[0]);
    if (ds.task === 'classification') {
      const c = new Float64Array(ds.classes);
      for (const v of y) c[v]++;
      return Math.max(...c) / y.length;
    }
    return regressionReport(y, new Float64Array(y.length).fill(y.reduce((a, b) => a + b, 0) / y.length)).rmse;
  }

  /** Ablated units output exactly zero, everywhere, for as long as they stay ablated. */
  private hook: Hook = (node, site, t) => {
    const set = this.ablated[node];
    if (site !== 'out' || !set || set.size === 0) return;
    const w = t.shape[t.rank - 1];
    const m = new Float64Array(w).fill(1);
    for (const u of set) m[u] = 0;
    return t.mul(new Tensor(m, [w]));
  };

  reset(): void {
    this.trainer = this.makeTrainer(this.info.graph, this.info.loss);
    for (const f of this.frozen) this.trainer.model.setFrozen(f, true);
    this.history = [];
    this.sent = 0;
    this.message = null;
    this.done = false;
    this.trainMs = 0;
    this.best = { val: Infinity, epoch: 0, state: null };
    this.batchLoss = this.gradNorm = NaN;
    this.record(NaN, NaN);
  }

  /** Early stopping measures patience from here on. */
  private startWatching(): void {
    const t = this.trainer;
    this.best = { val: this.evaluate(1).loss, epoch: t.epoch, state: this.cfg.train.earlyStopping ? t.getState() : null };
    if (!Number.isFinite(this.best.val)) this.best = { val: Infinity, epoch: t.epoch, state: null };
  }

  /** Drops curve points that lie ahead of the current weights, which happens after going back to earlier ones. */
  private rewind(): void {
    while (this.history.length && this.history[this.history.length - 1].step > this.trainer.step) this.history.pop();
    this.sent = Math.min(this.sent, this.history.length);
  }

  /** Continues from saved weights, optimizer memory and random state. */
  restore(state: TrainerState, o: Partial<Interventions> & { history?: HistoryPoint[] } = {}): void {
    this.trainer.setState(state);
    if (o.ablated) this.ablated = Object.fromEntries(Object.entries(o.ablated).map(([k, u]) => [k, new Set(u)]));
    if (o.frozen) {
      for (const f of this.frozen) this.trainer.model.setFrozen(f, false);
      this.frozen = new Set(o.frozen.filter((f) => this.trainer.model.info.nodes[f]));
      for (const f of this.frozen) this.trainer.model.setFrozen(f, true);
    }
    if (o.history?.length) { this.history = o.history.slice(); this.sent = 0; }
    this.rewind();
    this.done = false;
    this.message = null;
    this.batchLoss = this.gradNorm = NaN;
    if (this.history[this.history.length - 1]?.step !== state.step) this.record(NaN, NaN);
    this.startWatching();
  }

  capture(): Capture {
    const t = this.trainer;
    return {
      state: t.getState(), now: this.scores(), history: this.history.slice(), epoch: t.epoch, step: t.step, trainMs: this.trainMs, message: this.message,
      frozen: [...this.frozen], ablated: Object.fromEntries(Object.entries(this.ablated).filter(([, u]) => u.size).map(([k, u]) => [k, [...u]])),
    };
  }

  setTrain(t: TrainConfig): void {
    const watch = t.earlyStopping && !this.cfg.train.earlyStopping;
    this.cfg = { ...this.cfg, train: t };
    if (watch) this.startWatching();
    this.trainer.cfg = t;
    this.done = false;
  }

  setFrozen(id: string, on: boolean): void {
    if (on) this.frozen.add(id);
    else this.frozen.delete(id);
    this.trainer.model.setFrozen(id, on);
  }

  setAblated(id: string, units: number[]): void {
    this.ablated[id] = new Set(units);
  }

  setParam(key: string, index: number, value: number): void {
    this.trainer.model.params.get(key)!.tensor.data[index] = value;
  }

  split(k: 0 | 1 | 2) {
    const { X, d, ds, idx } = this.prep;
    return { X: takeRows(X, d, idx[k]), y: take(ds.y, idx[k]), idx: idx[k] };
  }

  evaluate(k: 0 | 1 | 2): { loss: number; metric: number } {
    const { X, y } = this.split(k);
    if (y.length === 0) return { loss: NaN, metric: NaN };
    const out = this.trainer.predict(X);
    const loss = noGrad(() => this.trainer.evalLoss(X, y));
    if (this.info.task === 'classification') {
      const K = this.info.classes;
      const P = toProbabilities(out, y.length, K);
      let ok = 0;
      for (let i = 0; i < y.length; i++) {
        let b = 0;
        for (let j = 1; j < K; j++) if (P[i * K + j] > P[i * K + b]) b = j;
        if (b === y[i]) ok++;
      }
      return { loss, metric: ok / y.length };
    }
    const w = out.length / y.length;
    return { loss, metric: regressionReport(y, Float64Array.from(y, (_, i) => out[i * w])).rmse };
  }

  private record(loss: number, norm: number): void {
    const a = this.evaluate(0);
    const b = this.evaluate(1);
    const p: HistoryPoint = {
      epoch: this.trainer.epoch + this.trainer.cursor / this.trainer.data.n, step: this.trainer.step,
      train: a.loss, val: b.loss, trainMetric: a.metric, valMetric: b.metric, gradNorm: norm, lr: this.trainer.lr,
    };
    if (this.testOpen) {
      const c = this.evaluate(2);
      p.test = c.loss;
      p.testMetric = c.metric;
    }
    this.history.push(p);
    this.batchLoss = loss;
  }

  stepBatch(): void {
    this.rewind();
    const t0 = performance.now();
    const r = this.trainer.stepBatch();
    this.trainMs += performance.now() - t0;
    this.gradNorm = r.gradNorm;
    this.record(r.loss, r.gradNorm);
    this.check(r.loss);
  }

  /** Trains to the end of the current epoch, then records one point on the curves. */
  stepEpoch(): void {
    this.rewind();
    const t0 = performance.now();
    const r = this.trainer.stepEpoch();
    this.trainMs += performance.now() - t0;
    this.gradNorm = r.gradNorm;
    this.record(r.loss, r.gradNorm);
    this.check(r.loss);
  }

  private check(loss: number): void {
    const { train } = this.cfg;
    const h = this.history[this.history.length - 1];
    if (!Number.isFinite(loss) || !Number.isFinite(h.train)) {
      this.done = true;
      this.message = 'Training diverged: the loss is no longer a finite number. Lower the learning rate or clip gradients, then reset.';
      return;
    }
    if (h.val < this.best.val - 1e-6)
      this.best = { val: h.val, epoch: this.trainer.epoch, state: train.earlyStopping ? this.trainer.getState() : null };
    if (train.earlyStopping && this.trainer.epoch - this.best.epoch >= train.patience && this.best.state) {
      const e = this.trainer.epoch;
      this.trainer.setState(this.best.state);
      this.done = true;
      this.message = `Stopped at epoch ${e}: validation loss had not improved for ${train.patience} epochs. Restored the weights from epoch ${this.best.epoch}.`;
    } else if (this.trainer.epoch >= train.epochs) {
      this.done = true;
      this.message = `Finished ${train.epochs} epochs.`;
    }
  }

  // ---- measurements -------------------------------------------------------

  /** Output over the drawn domain, or a wider one. Extra input dimensions are held at their training mean. */
  outputField(size: number, domain: Domain = this.info.domain): Float32Array {
    const { ds } = this.prep;
    const { task, classes } = this.info;
    if (!this.grid || this.grid.size !== size || this.grid.domain !== domain) {
      const raw = task === 'regression' ? lineGrid(ds.d, domain, size, this.trainMeans()) : domainGrid(ds.d, domain, size, this.trainMeans());
      this.grid = { size, domain, X: this.prep.transform(raw) };
    }
    const n = this.grid.X.length / this.prep.d;
    const out = this.trainer.predict(this.grid.X);
    if (task === 'classification') return Float32Array.from(toProbabilities(out, n, classes));
    const w = out.length / n;
    const f = new Float32Array(n * w);
    for (let i = 0; i < n; i++) {
      f[i] = out[i * w];
      if (w === 2) f[n + i] = Math.exp(0.5 * out[i * 2 + 1]);
    }
    return f;
  }

  private means: Float64Array | null = null;
  private trainMeans(): Float64Array {
    if (this.means) return this.means;
    const { ds, idx } = this.prep;
    const m = new Float64Array(ds.d);
    for (const i of idx[0]) for (let j = 0; j < ds.d; j++) m[j] += ds.X[i * ds.d + j] / idx[0].length;
    return (this.means = m);
  }

  private measure(): Pick<Snapshot, 'fields' | 'stats' | 'reps'> {
    const { model } = this.trainer;
    const { ds, d } = this.prep;
    const G = this.unitSize;
    if (!this.unitGrid) this.unitGrid = this.prep.transform(domainGrid(ds.d, this.info.unitDomain, G, this.trainMeans()));

    // Unit activations over the whole input domain.
    const fields: UnitField[] = [];
    const n1 = this.unitGrid.length / d;
    noGrad(() =>
      model.forward(new Tensor(this.unitGrid!, [n1, d]), {
        hook: (id, site, t) => {
          const r = this.hook(id, site, t) ?? t;
          if (site === 'out' && KINDS_WITH_UNITS.has(model.info.nodes[id].type)) {
            const u = r.shape[1];
            const f = new Float32Array(u * n1);
            let lo = Infinity;
            let hi = -Infinity;
            for (let i = 0; i < n1; i++)
              for (let k = 0; k < u; k++) {
                const v = r.data[i * u + k];
                f[k * n1 + i] = v;
                if (v < lo) lo = v;
                if (v > hi) hi = v;
              }
            fields.push({ id, units: u, data: f, lo, hi });
          }
          return r;
        },
      }),
    );

    // Activations and back-propagated signal on training points.
    const stats: LayerStats[] = [];
    const reps: Representation[] = [];
    const pre = new Map<string, Tensor>();
    const outs = new Map<string, Tensor>();
    const rows = Int32Array.from({ length: Math.min(this.trainer.data.n, 260) }, (_, i) => i);
    const keepGrads = new Map([...model.params].map(([k, p]) => [k, p.tensor.grad]));
    for (const p of model.params.values()) p.tensor.grad = null;
    const { x, y } = this.trainer.batch(rows);
    x.requiresGrad = true;
    const o = model.forward(x, {
      hook: (id, site, t) => {
        const r = this.hook(id, site, t) ?? t;
        if (site === 'pre') pre.set(id, r);
        if (site === 'out') outs.set(id, r);
        return r;
      },
    });
    lossTensor(this.trainer.loss, o, y).backward();

    for (const node of model.info.order) {
      const has = [...model.params.values()].filter((p) => p.node === node.id);
      const out = outs.get(node.id)!;
      if (node.type === 'input' || (has.length === 0 && node.type !== 'activation' && node.type !== 'add')) continue;
      const u = out.shape[1];
      const z = pre.get(node.id) ?? out;
      const m = out.shape[0];
      const { dead, saturated } = activationHealth(node.activation ?? 'linear', z.data, m, u);
      let mean = 0;
      let sq = 0;
      for (const v of out.data) mean += v / out.size;
      for (const v of out.data) sq += (v - mean) ** 2 / out.size;
      const W = has.find((p) => p.kind === 'weight');
      const g = W ? keepGrads.get(W.key) ?? W.tensor.grad : null;
      const up = W ? this.trainer.opt.lastUpdate.get(W.key) : null;
      const wn = W ? norm(W.tensor.data) : 0;
      stats.push({
        id: node.id, units: u, pre: histogram(z.data, 32), out: histogram(out.data, 32),
        grad: histogram(g ?? [0], 32), outMean: mean, outStd: Math.sqrt(sq), dead, saturated,
        weightNorm: wn, gradNorm: g ? norm(g) : 0, updateRatio: up && wn ? norm(up) / wn : 0,
        // The loss averages over m examples, so multiply by m to get the per-example gradient.
        signal: out.grad ? (norm(out.grad) * m) / Math.sqrt(out.size) : 0,
      });
      reps.push(this.represent(node.id, out.data, m, u, y));
    }
    reps.unshift(this.represent(model.inputNode.id, x.data, rows.length, d, y));
    for (const [k, p] of model.params) p.tensor.grad = keepGrads.get(k) ?? null;
    return { fields, stats, reps };
  }

  private represent(id: string, H: Float64Array, n: number, u: number, y: Float64Array): Representation {
    const m = Math.min(n, this.repIdx.length);
    const xy = new Float32Array(m * 2);
    let explained = 1;
    let method: Representation['method'] = 'raw';
    if (u > 2) {
      const p = pca(H.slice(0, m * u), u);
      xy.set(p.transform(H.slice(0, m * u), 2));
      explained = p.ratio[0] + p.ratio[1];
      method = 'pca';
    } else for (let i = 0; i < m; i++) {
      xy[2 * i] = H[i * u];
      xy[2 * i + 1] = u > 1 ? H[i * u + 1] : 0;
    }
    return {
      id, xy, method, explained: Number.isFinite(explained) ? explained : 1,
      linearSeparability: this.info.task === 'classification' ? linearProbe(H, n, u, y, this.info.classes) : NaN,
    };
  }

  /** Scores of the current weights, with the test set only while it is open. */
  private scores(): Snapshot['now'] {
    const a = this.evaluate(0);
    const b = this.evaluate(1);
    const c = this.testOpen ? this.evaluate(2) : null;
    return { train: a.loss, val: b.loss, trainMetric: a.metric, valMetric: b.metric, ...(c ? { test: c.loss, testMetric: c.metric } : {}) };
  }

  snapshot(full: boolean, fieldSize = 44): Snapshot {
    const t = this.trainer;
    const m = this.measure();
    const start = this.sent;
    this.sent = this.history.length;
    const size = this.info.task === 'regression' ? 240 : fieldSize;
    return {
      epoch: t.epoch, step: t.step, lr: t.lr, batchLoss: this.batchLoss, gradNorm: this.gradNorm, trainMs: this.trainMs,
      history: this.history.slice(full ? 0 : start), historyStart: full ? 0 : start,
      now: this.scores(),
      field: this.outputField(size), fieldSize: size,
      ...m, unitSize: this.unitSize,
      params: [...t.model.params.values()].map((p) => ({
        key: p.key, shape: p.tensor.shape, kind: p.kind, data: p.tensor.data.slice(), grad: p.tensor.grad?.slice() ?? null,
        update: t.opt.lastUpdate.get(p.key)?.slice() ?? null,
      })),
      frozen: [...this.frozen], ablated: Object.fromEntries(Object.entries(this.ablated).map(([k, s]) => [k, [...s]])),
      message: this.message, done: this.done,
    };
  }

  /** Per-example outputs and the full report for one split. */
  report(k: 0 | 1 | 2): SplitReport {
    const { X, y, idx } = this.split(k);
    const out = this.trainer.predict(X);
    const n = y.length;
    if (this.info.task === 'classification') {
      const K = this.info.classes;
      const P = toProbabilities(out, n, K);
      return { split: k, idx, y, P, classification: classificationReport(y, P, K) };
    }
    const w = out.length / Math.max(n, 1);
    const pred = Float64Array.from({ length: n }, (_, i) => out[i * w]);
    const sd = w === 2 ? Float64Array.from({ length: n }, (_, i) => Math.exp(0.5 * out[2 * i + 1])) : undefined;
    return { split: k, idx, y, pred, sd, regression: regressionReport(y, pred, sd) };
  }
}

export interface SplitReport {
  split: 0 | 1 | 2;
  idx: Int32Array;
  y: Float64Array;
  P?: Float64Array;
  pred?: Float64Array;
  sd?: Float64Array;
  classification?: ClassificationReport;
  regression?: RegressionReport;
}

const norm = (v: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
};


/** Share of rows, per unit, where the activation passes no gradient (dead) or almost none (saturated). */
export function activationHealth(a: Activation, z: ArrayLike<number>, n: number, u: number): { dead: number[]; saturated: number[] } {
  const dead = new Array<number>(u).fill(0);
  const saturated = new Array<number>(u).fill(0);
  for (let i = 0; i < n; i++)
    for (let k = 0; k < u; k++) {
      const v = z[i * u + k];
      if (a === 'relu' && v <= 0) dead[k] += 1 / n;
      // tanh′ < 0.05 beyond |z| ≈ 2.18; sigmoid′ < 0.0125 (5% of its 0.25 peak) beyond |z| ≈ 4.36.
      if ((a === 'tanh' && Math.abs(v) > 2.18) || (a === 'sigmoid' && Math.abs(v) > 4.36)) saturated[k] += 1 / n;
    }
  return { dead, saturated };
}

/** Training accuracy of a least-squares linear classifier: how separable a representation already is. */
export function linearProbe(H: ArrayLike<number>, n: number, u: number, y: ArrayLike<number>, K: number): number {
  const D = u + 1;
  const P = new Float64Array(n * D);
  for (let i = 0; i < n; i++) {
    P[i * D] = 1;
    for (let j = 0; j < u; j++) P[i * D + j + 1] = H[i * u + j];
  }
  const A = gram(P, n, D);
  let tr = 0;
  for (let j = 0; j < D; j++) tr += A[j * D + j];
  if (!Number.isFinite(tr)) return NaN;
  for (let j = 1; j < D; j++) A[j * D + j] += (1e-6 * tr) / D;
  const { L } = cholesky(A, D);
  const best = new Float64Array(n).fill(-Infinity);
  const arg = new Int32Array(n);
  for (let k = 0; k < K; k++) {
    const w = cholSolve(L, D, matTVec(P, n, D, Float64Array.from({ length: n }, (_, i) => (y[i] === k ? 1 : 0))));
    matVec(P, n, D, w).forEach((v, i) => {
      if (v > best[i]) {
        best[i] = v;
        arg[i] = k;
      }
    });
  }
  let ok = 0;
  for (let i = 0; i < n; i++) if (arg[i] === y[i]) ok++;
  return ok / n;
}

export function domainOf(ds: Dataset, c?: DataConfig): Domain {
  const synthetic = c && c.kind !== 'csv' && c.kind !== 'custom' && c.shift === 'none';
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < ds.n; i++) {
    const a = ds.X[i * ds.d];
    const b = ds.d > 1 && ds.task === 'classification' ? ds.X[i * ds.d + 1] : ds.y[i];
    x0 = Math.min(x0, a); x1 = Math.max(x1, a);
    y0 = Math.min(y0, b); y1 = Math.max(y1, b);
  }
  if (ds.task === 'classification') {
    if (synthetic || c?.kind === 'custom') return { x0: -4, x1: 4, y0: -4, y1: 4 };
    // Equal scales on both axes for shifted synthetic data; independent scales for real tables.
    if (c?.kind !== 'csv') {
      const r = Math.max(4, Math.abs(x0), Math.abs(x1), Math.abs(y0), Math.abs(y1)) * 1.04;
      return { x0: -r, x1: r, y0: -r, y1: r };
    }
  }
  const px = (x1 - x0 || 1) * 0.08;
  const py = (y1 - y0 || 1) * 0.12;
  if (ds.d === 1 && c?.kind !== 'csv') return { x0: Math.min(-3.6, x0 - px), x1: Math.max(3.6, x1 + px), y0: Math.min(-3, y0 - py), y1: Math.max(3, y1 + py) };
  return { x0: x0 - px, x1: x1 + px, y0: y0 - py, y1: y1 + py };
}

/** Range of the first two inputs, whatever the task. */
export function inputDomain(ds: Dataset, c: DataConfig): Domain {
  if (ds.task === 'classification') return domainOf(ds, c);
  const plot = domainOf(ds, c);
  if (ds.d === 1) return plot;
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < ds.n; i++) {
    lo = Math.min(lo, ds.X[i * ds.d + 1]);
    hi = Math.max(hi, ds.X[i * ds.d + 1]);
  }
  const p = (hi - lo || 1) * 0.08;
  return { x0: plot.x0, x1: plot.x1, y0: lo - p, y1: hi + p };
}

/** G points along the first input, every other input held at its mean. */
export function lineGrid(d: number, D: Domain, G: number, means: Float64Array): Float64Array {
  const X = new Float64Array(G * d);
  for (let i = 0; i < G; i++) {
    for (let j = 1; j < d; j++) X[i * d + j] = means[j];
    X[i * d] = D.x0 + (i / (G - 1)) * (D.x1 - D.x0);
  }
  return X;
}

/** G×G image over the first two inputs, top row first; the rest held at their means. With one input every row repeats. */
export function domainGrid(d: number, D: Domain, G: number, means: Float64Array): Float64Array {
  const X = new Float64Array(G * G * d);
  for (let r = 0; r < G; r++)
    for (let c = 0; c < G; c++) {
      const o = (r * G + c) * d;
      for (let j = 2; j < d; j++) X[o + j] = means[j];
      X[o] = D.x0 + ((c + 0.5) / G) * (D.x1 - D.x0);
      if (d > 1) X[o + 1] = D.y1 - ((r + 0.5) / G) * (D.y1 - D.y0);
    }
  return X;
}
