/** Repeated, controlled experiments on generalization. Each function is one pool job and is deterministic given its seed. */
import { fitKnnRegressor, growTree, treesRegressor } from '../classical';
import { TEST, TRUTH, type DatasetKind, type ShiftKind } from '../data/tabular';
import { svd } from '../engine/linalg';
import { argmaxRow, calibration } from '../engine/metrics';
import { RNG } from '../engine/rng';
import { Session, prepare, type LabConfig } from '../nn/session';
import { predict, toProbabilities } from '../nn/trainer';

// ---- least squares ----------------------------------------------------------

/**
 * Ridge solution through the SVD of the n×p design. With lambda = 0 this is the minimum-norm
 * least-squares solution, so it interpolates whenever p ≥ n and the rows are independent.
 */
export function leastSquares(A: Float64Array, n: number, p: number, y: ArrayLike<number>, lambda = 0): Float64Array {
  const { U, S, V, r } = svd(A, n, p);
  const w = new Float64Array(p);
  let top = 0;
  for (let k = 0; k < r; k++) top = Math.max(top, S[k]);
  for (let k = 0; k < r; k++) {
    if (S[k] <= top * 1e-12) continue;
    let uy = 0;
    for (let i = 0; i < n; i++) uy += U[i * r + k] * y[i];
    const c = lambda > 0 ? S[k] / (S[k] * S[k] + lambda) : 1 / S[k];
    for (let j = 0; j < p; j++) w[j] += V[j * r + k] * c * uy;
  }
  return w;
}

/** Legendre polynomials 0..degree on [−1, 1]: the same model as raw powers, without the ill-conditioning. */
export function legendre(u: number, degree: number, out: Float64Array, off: number): void {
  let a = 1;
  let b = u;
  for (let k = 0; k <= degree; k++) {
    if (k === 0) out[off] = 1;
    else if (k === 1) out[off + 1] = u;
    else {
      const c = ((2 * k - 1) * u * b - (k - 1) * a) / k;
      a = b;
      b = c;
      out[off + k] = c;
    }
  }
}

// ---- bias and variance --------------------------------------------------------

export type Family = 'poly' | 'tree' | 'knn';
export interface BiasVarianceInput {
  truth: DatasetKind;
  family: Family;
  n: number;
  noise: number;
  repeats: number;
  seed: number;
  /** Ridge strength, polynomials only. */
  lambda: number;
}
export interface BiasVarianceOutput {
  grid: Float64Array;
  truth: Float64Array;
  /** Degree, tree depth, or number of neighbours, from simple to flexible. */
  complexity: number[];
  bias2: Float64Array;
  variance: Float64Array;
  /** Mean squared distance to the truth plus σ², computed directly from every fit rather than from the two terms. */
  expected: Float64Array;
  train: Float64Array;
  /** fits[c][r] is the prediction of repeat r at complexity c on the grid. */
  fits: Float64Array[][];
  sample: { x: Float64Array; y: Float64Array }[];
  noise2: number;
}

const GRID = 81;
/** Test answers drawn at every grid point for every training set. */
const FRESH = 4;

export function biasVariance(q: BiasVarianceInput, tick?: (d: number) => void): BiasVarianceOutput {
  const f = TRUTH[q.truth]!;
  const grid = Float64Array.from({ length: GRID }, (_, i) => -3 + (6 * (i + 0.5)) / GRID);
  const truth = grid.map(f);
  const all = q.family === 'poly' ? Array.from({ length: 13 }, (_, i) => i) : q.family === 'tree' ? [0, 1, 2, 3, 4, 5, 6, 7, 8] : [64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1];
  const complexity = all.filter((c) => (q.family === 'knn' ? c <= q.n : q.family === 'poly' ? c < q.n : true));
  const C = complexity.length;
  const fits = complexity.map(() => [] as Float64Array[]);
  const train = new Float64Array(C);
  const sample: BiasVarianceOutput['sample'] = [];
  const root = new RNG(q.seed);
  for (let r = 0; r < q.repeats; r++) {
    const g = root.fork(`set-${r}`);
    const x = Float64Array.from({ length: q.n }, () => g.uniform(-3, 3));
    const y = x.map((v) => f(v) + g.normal(0, q.noise));
    sample.push({ x, y });
    complexity.forEach((c, k) => {
      let on: Float64Array;
      let at: Float64Array;
      if (q.family === 'poly') {
        const p = c + 1;
        const A = new Float64Array(q.n * p);
        for (let i = 0; i < q.n; i++) legendre(x[i] / 3, c, A, i * p);
        const w = leastSquares(A, q.n, p, y, q.lambda);
        const row = new Float64Array(p);
        const go = (xs: Float64Array) => xs.map((v) => { legendre(v / 3, c, row, 0); let s = 0; for (let j = 0; j < p; j++) s += w[j] * row[j]; return s; });
        on = go(x);
        at = go(grid);
      } else {
        const m = q.family === 'knn' ? fitKnnRegressor(x, 1, y, c) : treesRegressor([growTree(x, 1, y, 0, { maxDepth: c, minLeaf: 1 })], 1);
        on = m.predict(x);
        at = m.predict(grid);
      }
      fits[k].push(at);
      let e = 0;
      for (let i = 0; i < q.n; i++) e += (on[i] - y[i]) ** 2 / q.n;
      train[k] += e / q.repeats;
    });
    tick?.((r + 1) / q.repeats);
  }
  const noise2 = q.noise * q.noise;
  const bias2 = new Float64Array(C);
  const variance = new Float64Array(C);
  const expected = new Float64Array(C);
  // Fresh noisy answers for every fit, the same for every complexity. They were used in no fit, so this is a real test.
  const fresh = Array.from({ length: q.repeats }, (_, r) => { const g = root.fork(`test-${r}`); return Float64Array.from({ length: GRID * FRESH }, (_, j) => truth[Math.floor(j / FRESH)] + g.normal(0, q.noise)); });
  for (let k = 0; k < C; k++)
    for (let i = 0; i < GRID; i++) {
      let m = 0;
      let e = 0;
      fits[k].forEach((p, r) => { m += p[i] / q.repeats; for (let j = 0; j < FRESH; j++) e += (p[i] - fresh[r][i * FRESH + j]) ** 2 / (q.repeats * FRESH); });
      let v = 0;
      for (const p of fits[k]) v += (p[i] - m) ** 2 / q.repeats;
      bias2[k] += (m - truth[i]) ** 2 / GRID;
      variance[k] += v / GRID;
      expected[k] += e / GRID;
    }
  return { grid, truth, complexity, bias2, variance, expected, train, fits, sample, noise2 };
}

// ---- double descent -------------------------------------------------------------

export type FeatureMap = 'relu' | 'fourier' | 'subset';
export interface DescentInput {
  features: FeatureMap;
  n: number;
  /** Input dimensions. For 'subset', the number of true features. */
  d: number;
  noise: number;
  lambda: number;
  counts: number[];
  seed: number;
}
export interface DescentOutput { train: number[]; test: number[]; norm: number[] }

/** One seed of the experiment: a linear teacher with noise, and a student that fits only its output weights. */
export function doubleDescent(q: DescentInput, tick?: (d: number) => void): DescentOutput {
  const root = new RNG(q.seed);
  const rt = root.fork('teacher');
  const rx = root.fork('train');
  const rz = root.fork('test');
  const rf = root.fork('features');
  const M = 500;
  const P = Math.max(...q.counts);
  const D = q.features === 'subset' ? P : q.d;
  const beta = Float64Array.from({ length: D }, () => rt.normal());
  const len = Math.sqrt(beta.reduce((s, b) => s + b * b, 0));
  for (let j = 0; j < D; j++) beta[j] /= len;
  const draw = (r: RNG, m: number) => {
    const X = Float64Array.from({ length: m * D }, () => r.normal());
    const y = new Float64Array(m);
    for (let i = 0; i < m; i++) { let s = 0; for (let j = 0; j < D; j++) s += beta[j] * X[i * D + j]; y[i] = s + r.normal(0, q.noise); }
    return { X, y };
  };
  const tr = draw(rx, q.n);
  const te = draw(rz, M);
  const W = Float64Array.from({ length: P * D }, () => rf.normal());
  const phase = Float64Array.from({ length: P }, () => rf.uniform(0, 2 * Math.PI));
  const phi = (X: Float64Array, m: number) => {
    const F = new Float64Array(m * P);
    for (let i = 0; i < m; i++)
      for (let k = 0; k < P; k++) {
        if (q.features === 'subset') { F[i * P + k] = X[i * D + k]; continue; }
        let s = 0;
        for (let j = 0; j < D; j++) s += W[k * D + j] * X[i * D + j];
        s /= Math.sqrt(D);
        F[i * P + k] = q.features === 'relu' ? Math.max(0, s) : Math.SQRT2 * Math.cos(1.2 * s + phase[k]);
      }
    return F;
  };
  const Ftr = phi(tr.X, q.n);
  const Fte = phi(te.X, M);
  const out: DescentOutput = { train: [], test: [], norm: [] };
  q.counts.forEach((p, c) => {
    const A = new Float64Array(q.n * p);
    for (let i = 0; i < q.n; i++) A.set(Ftr.subarray(i * P, i * P + p), i * p);
    const w = leastSquares(A, q.n, p, tr.y, q.lambda);
    const mse = (F: Float64Array, y: Float64Array, m: number) => { let e = 0; for (let i = 0; i < m; i++) { let s = 0; for (let j = 0; j < p; j++) s += w[j] * F[i * P + j]; e += (s - y[i]) ** 2; } return e / m; };
    out.train.push(mse(Ftr, tr.y, q.n));
    out.test.push(mse(Fte, te.y, M));
    out.norm.push(Math.sqrt(w.reduce((s, v) => s + v * v, 0)));
    tick?.((c + 1) / q.counts.length);
  });
  return out;
}

// ---- distribution shift ------------------------------------------------------------

export interface ShiftInput { config: LabConfig; shift: ShiftKind; amounts: number[] }
export interface ShiftOutput {
  /** Per amount: test accuracy or RMSE, mean top-class confidence (classification), expected calibration error, loss. */
  metric: number[];
  confidence: number[];
  ece: number[];
  loss: number[];
  valMetric: number;
}

/** Trains once on unshifted data, then scores the same weights on test sets shifted by increasing amounts. */
export function shiftCurve(q: ShiftInput, tick?: (d: number) => void): ShiftOutput {
  const cfg: LabConfig = { ...q.config, data: { ...q.config.data, shift: 'none' } };
  const s = new Session(cfg);
  while (!s.done) { s.stepEpoch(); if (s.trainer.epoch % 10 === 0) tick?.((0.9 * s.trainer.epoch) / cfg.train.epochs); }
  const cls = s.info.task === 'classification';
  const K = s.info.classes;
  const out: ShiftOutput = { metric: [], confidence: [], ece: [], loss: [], valMetric: s.evaluate(1).metric };
  for (const amount of q.amounts) {
    const P = prepare({ ...cfg, data: { ...cfg.data, shift: amount > 0 ? q.shift : 'none', shiftAmount: amount } });
    const idx = P.idx[TEST];
    const X = new Float64Array(idx.length * P.d);
    // The scaler fitted on the training rows is reused: the model must not peek at the shifted test set.
    const f = s.prep.transform(P.ds.X);
    idx.forEach((i, r) => X.set(f.subarray(i * P.d, (i + 1) * P.d), r * P.d));
    const y = Float64Array.from(idx, (i) => P.ds.y[i]);
    out.loss.push(s.trainer.evalLoss(X, y));
    const raw = predict(s.trainer.model, X, [P.d]);
    if (cls) {
      const Pr = toProbabilities(raw, idx.length, K);
      let hit = 0;
      let conf = 0;
      for (let i = 0; i < idx.length; i++) { const k = argmaxRow(Pr, i, K); if (k === y[i]) hit++; conf += Pr[i * K + k]; }
      out.metric.push(hit / idx.length);
      out.confidence.push(conf / idx.length);
      out.ece.push(calibration(y, Pr, K).ece);
    } else {
      const w = raw.length / idx.length;
      let e = 0;
      for (let i = 0; i < idx.length; i++) e += (raw[i * w] - y[i]) ** 2;
      out.metric.push(Math.sqrt(e / idx.length));
      out.confidence.push(NaN);
      out.ece.push(NaN);
    }
  }
  return out;
}
