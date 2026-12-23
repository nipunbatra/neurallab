import { RNG } from '../engine/rng';
import { mseLoss, noGrad, Tensor } from '../engine/tensor';
import { clipGradients, defaultOptimizer, Optimizer } from '../nn/optim';
import { Forecaster, isRecurrent, type CellKind } from './forecaster';
import { chronologicalSplit, fitScaler, makeSeries, persistence, seasonalNaive, spread, targetRange, type Series, type SeriesKind, type Split } from './series';
import type { LoopTask } from '../workers/loop';

export interface ForecastConfig {
  part: 'forecast';
  series: SeriesKind;
  length: number;
  noise: number;
  window: number;
  cell: CellKind;
  units: number;
  delta: boolean;
  gain: number;
  lr: number;
  batch: number;
  steps: number;
  clip: boolean;
  horizon: number;
  seed: number;
}

export const defaultForecast: ForecastConfig = {
  part: 'forecast', series: 'sines', length: 1200, noise: 0.08, window: 32, cell: 'gru', units: 16, delta: false, gain: 1, lr: 0.01, batch: 32, steps: 600, clip: true, horizon: 48, seed: 1,
};

export interface ErrorByHorizon { model: number[]; last: number[]; season: number[]; origins: number }

/** Typical error one step ahead, for the network and the two baselines. */
export interface OneStep { model: number; last: number; season: number }

export interface ForecastSnap {
  part: 'forecast';
  /** Sent once per task; the page keeps it. */
  fixed?: {
    values: Float64Array; split: Split; season: number; unit: string; stepName: string; mean: number; sd: number; params: number;
    /** Mean squared error of the baselines on the validation targets, scaled units. */
    lastMse: number; seasonMse: number; initial: { input: Float64Array; state: Float64Array | null };
  };
  step: number;
  total: number;
  trainLoss: number;
  valLoss: number;
  gradNorm: number;
  history: { step: number[]; train: number[]; val: number[] };
  diverged: boolean;
  /** Steps ahead in `errors` and `view`; the page can change it without training again. */
  horizon: number;
  /** Errors on the validation part, in the units of the series. These may guide choices. */
  one: OneStep;
  errors: ErrorByHorizon;
  /** The same for the test part, once the reader has asked for it. */
  test: { one: OneStep; errors: ErrorByHorizon; step: number } | null;
  /** The forecast the page is showing. */
  view: {
    origin: number; horizon: number; model: Float64Array; last: Float64Array; season: Float64Array;
    window: Float64Array; hidden: Float32Array | null; cellState: Float32Array | null; gates: { name: string; values: Float32Array }[];
  };
  reach: { input: Float64Array; state: Float64Array | null };
}

const EVAL_EVERY = 10;
/** The longest forecast that fits in both held-out parts. */
export const maxHorizon = (s: Split): number => Math.max(1, Math.min(s.val - s.train, s.n - s.val) - 1);

export class ForecastLab implements LoopTask {
  readonly series: Series;
  readonly split: Split;
  readonly scaler: { mean: number; sd: number };
  readonly scaled: Float64Array;
  readonly model: Forecaster;
  private readonly opt: Optimizer;
  private readonly batches: RNG;
  private readonly initial: { input: Float64Array; state: Float64Array | null };
  private readonly probe: number[];
  private readonly valTargets: number[];
  private readonly baseline: { last: number; season: number };
  private n = 0;
  private gradNorm = 0;
  private running = NaN;
  private diverged = false;
  private history: ForecastSnap['history'] = { step: [], train: [], val: [] };
  private origin: number;
  private horizon: number;
  private errors!: ErrorByHorizon;
  private one!: OneStep;
  private test: ForecastSnap['test'] = null;

  constructor(readonly cfg: ForecastConfig, power?: Series) {
    if (cfg.series === 'power' && !power) throw new Error('The power series has not been loaded');
    this.series = cfg.series === 'power' ? power! : makeSeries(cfg.series, cfg.length, cfg.noise, cfg.seed);
    const v = this.series.values;
    this.split = chronologicalSplit(v.length);
    this.scaler = fitScaler(v, this.split.train);
    this.scaled = Float64Array.from(v, (q) => (q - this.scaler.mean) / this.scaler.sd);
    this.model = new Forecaster(cfg);
    this.opt = new Optimizer({ ...defaultOptimizer, kind: 'adam', lr: cfg.lr });
    this.batches = new RNG(cfg.seed).fork('batches');
    const L = cfg.window;
    this.valTargets = spread(...targetRange(this.split, 'val', Math.max(L, this.series.season)), 200);
    this.probe = spread(...targetRange(this.split, 'val', L), 16);
    this.baseline = { last: this.naive(this.valTargets, 1), season: this.naive(this.valTargets, this.series.season) };
    const [a, b] = targetRange(this.split, 'val', Math.max(L, this.series.season));
    this.horizon = Math.min(cfg.horizon, maxHorizon(this.split));
    this.origin = Math.min(a + Math.floor((b - a) / 4), Math.max(a, b - cfg.horizon));
    this.initial = this.model.sensitivity(this.windows(this.probe), this.probe.length);
    this.validate();
    this.evaluate();
  }

  /** Scaled windows that end just before each target index. */
  windows(targets: ArrayLike<number>): Float64Array {
    const L = this.cfg.window;
    const x = new Float64Array(targets.length * L);
    for (let i = 0; i < targets.length; i++) x.set(this.scaled.subarray(targets[i] - L, targets[i]), i * L);
    return x;
  }
  private naive(targets: number[], back: number): number {
    return targets.reduce((s, t) => s + (this.scaled[t] - this.scaled[t - back]) ** 2, 0) / targets.length;
  }

  trainStep(): number {
    const [a, b] = targetRange(this.split, 'train', this.cfg.window);
    const targets = Array.from({ length: this.cfg.batch }, () => a + this.batches.int(b - a));
    const params = [...this.model.params.values()];
    for (const p of params) p.tensor.grad = null;
    const { y } = this.model.forward(new Tensor(this.windows(targets), [targets.length, this.cfg.window]));
    const loss = mseLoss(y, targets.map((t) => this.scaled[t]));
    loss.backward();
    this.gradNorm = clipGradients(params.map((p) => p.tensor.grad), this.cfg.clip ? 'norm' : 'none', 1);
    this.opt.step(params.map((p) => ({ key: p.key, data: p.tensor.data as Float64Array, grad: p.tensor.grad as Float64Array, decay: p.decay })), this.cfg.lr);
    this.n++;
    return loss.item();
  }

  validate(): number {
    const y = this.model.predict(this.windows(this.valTargets), this.valTargets.length);
    const val = this.valTargets.reduce((s, t, i) => s + (y[i] - this.scaled[t]) ** 2, 0) / y.length;
    const h = this.history;
    h.step.push(this.n);
    h.train.push(this.running);
    h.val.push(val);
    if (!Number.isFinite(val)) this.diverged = true;
    return val;
  }

  private evaluate(): void {
    Object.assign(this, this.measure('val'));
    if (this.test) this.test = { ...this.measure('test'), step: this.n };
  }

  /** Errors one step ahead on up to 300 targets, and by horizon from up to 24 starting points. */
  private measure(part: 'val' | 'test'): { one: OneStep; errors: ErrorByHorizon } {
    const { sd } = this.scaler;
    const s = this.series.season;
    const L = Math.max(this.cfg.window, s);
    const targets = spread(...targetRange(this.split, part, L), 300);
    const y = this.model.predict(this.windows(targets), targets.length);
    const rmse = (e: number) => Math.sqrt(e) * sd;
    const one = {
      model: rmse(targets.reduce((q, t, i) => q + (y[i] - this.scaled[t]) ** 2, 0) / targets.length),
      last: rmse(this.naive(targets, 1)), season: rmse(this.naive(targets, s)),
    };
    const H = this.horizon;
    const [a, b] = targetRange(this.split, part, L);
    const origins = spread(a, Math.max(a + 1, b - H + 1), 24);
    const roll = this.model.rollout(this.windows(origins), origins.length, H);
    const by = (f: (o: number, i: number) => ArrayLike<number>) => {
      const e = new Float64Array(H);
      origins.forEach((o, i) => { const p = f(o, i); for (let h = 0; h < H; h++) e[h] += (p[h] - this.scaled[o + h]) ** 2 / origins.length; });
      return Array.from(e, rmse);
    };
    const errors = {
      model: by((_, i) => roll.subarray(i * H, (i + 1) * H)), last: by((o) => persistence(this.scaled, o, H)), season: by((o) => seasonalNaive(this.scaled, o, H, s)), origins: origins.length,
    };
    return { one, errors };
  }

  step(): boolean {
    if (this.n >= this.cfg.steps || this.diverged) return true;
    const loss = this.trainStep();
    this.running = Number.isFinite(this.running) ? 0.9 * this.running + 0.1 * loss : loss;
    if (this.n % EVAL_EVERY === 0) this.validate();
    const end = this.n >= this.cfg.steps || this.diverged;
    if (end || this.n % Math.ceil(this.cfg.steps / 6) === 0) this.evaluate();
    return end;
  }

  private view(): ForecastSnap['view'] {
    const { mean, sd } = this.scaler;
    const { window: L, units: U } = this.cfg;
    const o = this.origin;
    const H = Math.min(this.horizon, this.end - o);
    const w = this.windows([o]);
    const back = (v: Float64Array) => v.map((q) => q * sd + mean);
    const t = noGrad(() => this.model.forward(new Tensor(w, [1, L])));
    // [units, time], so time runs left to right like the series above it.
    const grid = (s: Tensor[]) => { const g = new Float32Array(U * L); s.forEach((q, i) => { for (let k = 0; k < U; k++) g[k * L + i] = q.data[k]; }); return g; };
    return {
      origin: o, horizon: H, model: back(this.model.rollout(w, 1, H)), last: persistence(this.series.values, o, H), season: seasonalNaive(this.series.values, o, H, this.series.season),
      window: this.series.values.slice(o - L, o), hidden: t.h.length ? grid(t.h) : null, cellState: t.c.length ? grid(t.c) : null, gates: Object.entries(t.gates).map(([name, s]) => ({ name, values: grid(s) })),
    };
  }

  snapshot(full: boolean): ForecastSnap {
    return {
      part: 'forecast',
      ...(full ? { fixed: {
        values: this.series.values, split: this.split, season: this.series.season, unit: this.series.unit, stepName: this.series.stepName, ...this.scaler, params: this.model.count,
        lastMse: this.baseline.last, seasonMse: this.baseline.season, initial: this.initial,
      } } : {}),
      step: this.n, total: this.cfg.steps, trainLoss: this.running, valLoss: this.history.val.at(-1)!, gradNorm: this.gradNorm, history: this.history, diverged: this.diverged, horizon: this.horizon,
      one: this.one, errors: this.errors, test: this.test, view: this.view(), reach: this.model.sensitivity(this.windows(this.probe), this.probe.length),
    };
  }

  call(name: string, args: unknown[]): unknown {
    if (name === 'origin') {
      const [a, b] = [Math.max(this.cfg.window, this.series.season), this.end - 2];
      this.origin = Math.max(a, Math.min(b, Math.round(args[0] as number)));
      return this.origin;
    }
    if (name === 'horizon') {
      this.horizon = Math.max(1, Math.min(maxHorizon(this.split), Math.round(args[0] as number)));
      this.evaluate();
      return this.horizon;
    }
    if (name === 'test') {
      this.test = { ...this.measure('test'), step: this.n };
      return null;
    }
    throw new Error(`Unknown request ${name}`);
  }

  /** Forecasts are compared with what followed only up to here: the test part stays out until it is opened. */
  private get end(): number { return this.test ? this.split.n : this.split.val; }

  get recurrent(): boolean { return isRecurrent(this.cfg.cell); }
}

/** Reads the bundled hourly power file. */
export function parsePower(d: { values: number[]; unit: string }): Series {
  return { values: Float64Array.from(d.values), season: 24, unit: d.unit, stepName: 'hour' };
}
