/** Four ways to put error bars on the same one-dimensional regression, each split into noise and ignorance. */
import { RNG } from '../engine/rng';
import { Tensor, noGrad } from '../engine/tensor';
import { buildMlp } from '../nn/layers';
import { Model } from '../nn/model';
import { Trainer, defaultTrain } from '../nn/trainer';
import { fitBlr } from './blr';
import { gpFit, gpOptimise, type GpSpec } from './gp';

export interface GapData { x: Float64Array; y: Float64Array }
export interface GapConfig { n: number; noise: number; varying: boolean; gapLo: number; gapHi: number; seed: number }
export const GAP_DOMAIN = { x0: -5, x1: 5, y0: -3.2, y1: 3.2 };
export const gapTruth = (x: number) => Math.sin(1.5 * x) + 0.25 * x;
/** True noise standard deviation; it triples from left to right when `varying`. */
export const gapNoise = (c: Pick<GapConfig, 'noise' | 'varying'>, x: number) => (c.varying ? c.noise * (0.5 + (x + 4) / 8) : c.noise);

export function gapData(c: GapConfig): GapData {
  const r = new RNG(c.seed);
  const x = new Float64Array(c.n);
  const y = new Float64Array(c.n);
  for (let i = 0; i < c.n; i++) {
    do x[i] = r.uniform(-4, 4); while (x[i] > c.gapLo && x[i] < c.gapHi);
    y[i] = gapTruth(x[i]) + gapNoise(c, x[i]) * r.normal();
  }
  return { x, y };
}

export interface Prediction {
  mean: Float64Array;
  /** Variances. Total variance = aleatoric + epistemic. */
  aleatoric: Float64Array;
  epistemic: Float64Array;
}

/** GP with hyperparameters, noise included, set by maximising the marginal likelihood on this data. */
export function gpPredict(d: GapData, grid: Float64Array): Prediction & { spec: GpSpec } {
  const blank = { kind: 'rbf' as const, length: 1, variance: 1, period: 2 };
  const { path } = gpOptimise({ a: blank, op: 'none', b: blank, noise: 0.3 }, d.x, 1, d.y);
  const spec = path[path.length - 1].spec;
  const p = gpFit(spec, d.x, 1, d.y).predict(grid);
  return { spec, mean: p.mean, epistemic: p.variance, aleatoric: new Float64Array(grid.length).fill(spec.noise ** 2) };
}

/** Bayesian linear regression on 12 RBF bumps, with prior scale and noise chosen by the evidence on a grid. */
export function blrPredict(d: GapData, grid: Float64Array): Prediction & { sigma: number; priorSd: number } {
  const basis = { kind: 'rbf' as const, size: 12, width: 0.8, lo: -5, hi: 5 };
  let best = { e: -Infinity, sigma: 0.3, priorSd: 1 };
  for (let i = 0; i < 16; i++)
    for (let j = 0; j < 10; j++) {
      const sigma = 0.05 * 24 ** (i / 15);
      const priorSd = 0.3 * 20 ** (j / 9);
      const e = fitBlr(basis, d.x, d.y, priorSd, sigma).logEvidence;
      if (e > best.e) best = { e, sigma, priorSd };
    }
  const p = fitBlr(basis, d.x, d.y, best.priorSd, best.sigma).predict(grid);
  return { sigma: best.sigma, priorSd: best.priorSd, mean: p.mean, epistemic: p.epistemic, aleatoric: new Float64Array(grid.length).fill(best.sigma ** 2) };
}

const SCALE = 2.5; // inputs span about ±2 after division
const inputs = (x: ArrayLike<number>) => Float64Array.from(x, (v) => v / SCALE);

/** Mixture of the members' Gaussians: average variance is aleatoric, disagreement between means is epistemic. */
export function combine(means: ArrayLike<number>[], vars: ArrayLike<number>[]): Prediction {
  const n = means[0].length;
  const M = means.length;
  const mean = new Float64Array(n);
  const aleatoric = new Float64Array(n);
  const epistemic = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    for (let m = 0; m < M; m++) { mean[i] += means[m][i] / M; aleatoric[i] += vars[m][i] / M; }
    for (let m = 0; m < M; m++) epistemic[i] += (means[m][i] - mean[i]) ** 2 / M;
  }
  return { mean, aleatoric, epistemic };
}

export interface EnsembleConfig { members: number; hidden: number; rate: number; epochs: number; seed: number }

/** Trains M independent networks with a Gaussian likelihood, plus one dropout network used for MC dropout. */
export class UncertaintyTask {
  members: Trainer[];
  dropout: Trainer;
  epoch = 0;
  constructor(readonly data: GapData, readonly cfg: EnsembleConfig) {
    const make = (seed: number, rate: number) => {
      const spec = buildMlp({ inputDim: 1, outputDim: 2, hidden: [cfg.hidden, cfg.hidden], activation: 'relu', init: 'heNormal', initScale: 1, norm: 'none', dropout: rate, residual: false });
      const d = { X: inputs(data.x), y: data.y, n: data.y.length, shape: [1] };
      return new Trainer(new Model(spec, seed), 'gaussianNLL', d, { ...defaultTrain, batchSize: 16, epochs: cfg.epochs, seed, schedule: 'cosine', clip: 'norm', clipLimit: 5, optimizer: { ...defaultTrain.optimizer, lr: 0.01 } });
    };
    this.members = Array.from({ length: cfg.members }, (_, m) => make(cfg.seed * 100 + m, 0));
    this.dropout = make(cfg.seed * 100 + 77, cfg.rate);
  }
  step(): boolean {
    for (const t of [...this.members, this.dropout]) t.stepEpoch();
    this.epoch++;
    return this.epoch >= this.cfg.epochs;
  }
  private split(o: Float64Array): { mean: Float64Array; v: Float64Array } {
    const n = o.length / 2;
    return { mean: Float64Array.from({ length: n }, (_, i) => o[2 * i]), v: Float64Array.from({ length: n }, (_, i) => Math.exp(o[2 * i + 1])) };
  }
  ensemble(grid: Float64Array): Prediction & { members: Float64Array[] } {
    const outs = this.members.map((t) => this.split(t.predict(inputs(grid))));
    return { ...combine(outs.map((o) => o.mean), outs.map((o) => o.v)), members: outs.map((o) => o.mean) };
  }
  mcDropout(grid: Float64Array, passes: number, seed: number): Prediction & { members: Float64Array[] } {
    const r = new RNG(seed);
    const X = new Tensor(inputs(grid), [grid.length, 1]);
    // Each pass keeps one random mask per grid point's units, exactly as in training.
    const outs = Array.from({ length: passes }, () => this.split(noGrad(() => this.dropout.model.forward(X, { training: true, rng: r })).data));
    return { ...combine(outs.map((o) => o.mean), outs.map((o) => o.v)), members: outs.slice(0, 8).map((o) => o.mean) };
  }
  loss(): { ensemble: number; dropout: number } {
    const X = inputs(this.data.x);
    return { ensemble: this.members.reduce((s, t) => s + t.evalLoss(X, this.data.y), 0) / this.members.length, dropout: this.dropout.evalLoss(X, this.data.y) };
  }
}
