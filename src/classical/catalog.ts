/**
 * Every method in the comparison lab behind one interface: identical data in, a field,
 * metrics, timings and the parts that make the method what it is, out.
 */
import { classificationReport, meanStd, regressionReport, type ClassificationReport, type RegressionReport } from '../engine/metrics';
import type { Vec } from '../engine/linalg';
import type { DataConfig, Task } from '../data/tabular';
import { take, takeRows } from '../data/tabular';
import { defaultConfig, domainGrid, domainOf, lineGrid, prepare, Session, type Domain, type Prepared } from '../nn/session';
import {
  fitFisher, fitGP, fitGaussianNB, fitGmmClassifier, fitGpClassifier, fitKernelClassifier, fitKernelRidge, fitKnnClassifier, fitKnnRegressor,
  fitLogistic, fitPolynomialRegression, fitSvm, growForest, growTree, treesClassifier, treesRegressor, type KernelConfig, type TreeNode,
} from './index';

export interface Hyper {
  key: string;
  label: string;
  min: number;
  max: number;
  default: number;
  log?: boolean;
  int?: boolean;
  step?: number;
  /** Values tried by the complexity curve, from simplest to most flexible when possible. */
  sweep?: number[];
  hint?: string;
}

export type MethodId =
  | 'linear' | 'poly' | 'logistic' | 'polylogistic' | 'knn' | 'nb' | 'lda' | 'gmm' | 'tree' | 'forest' | 'svmLinear' | 'svmRbf' | 'kernel' | 'gp' | 'mlp';

export interface Method {
  id: MethodId;
  label: string;
  tasks: Task[];
  /** One line on how it decides. */
  idea: string;
  /** What it assumes about the data, and so where it breaks. */
  assumes: string;
  hypers: Hyper[];
}

const length: Hyper = { key: 'length', label: 'Kernel length scale', min: 0.05, max: 5, log: true, default: 0.6, sweep: [5, 3, 1.8, 1, 0.6, 0.35, 0.2, 0.12, 0.07], hint: 'In standard deviations of the inputs. Shorter is more flexible.' };

export const METHODS: Method[] = [
  { id: 'linear', label: 'Linear regression', tasks: ['regression'], idea: 'The line with the least squared error.', assumes: 'The target changes at a constant rate everywhere.', hypers: [] },
  { id: 'poly', label: 'Polynomial regression', tasks: ['regression'], idea: 'Linear regression on powers of the input.', assumes: 'One smooth global formula. High degrees swing wildly near the edges.', hypers: [
    { key: 'degree', label: 'Degree', min: 1, max: 15, int: true, default: 5, sweep: [1, 2, 3, 4, 5, 7, 9, 12, 15] },
    { key: 'l2', label: 'Ridge penalty', min: 1e-8, max: 10, log: true, default: 1e-6 },
  ] },
  { id: 'logistic', label: 'Logistic regression', tasks: ['classification'], idea: 'A linear score turned into a probability.', assumes: 'Classes separate along a straight line.', hypers: [
    { key: 'l2', label: 'L2 penalty', min: 1e-4, max: 100, log: true, default: 0.01, sweep: [100, 30, 10, 3, 1, 0.3, 0.1, 0.01, 0.001] },
  ] },
  { id: 'polylogistic', label: 'Polynomial logistic', tasks: ['classification'], idea: 'Logistic regression on products and powers of the inputs.', assumes: 'The boundary is a polynomial curve of the chosen degree.', hypers: [
    { key: 'degree', label: 'Degree', min: 1, max: 8, int: true, default: 3, sweep: [1, 2, 3, 4, 5, 6, 7, 8] },
    { key: 'l2', label: 'L2 penalty', min: 1e-4, max: 100, log: true, default: 0.01 },
  ] },
  { id: 'knn', label: 'k nearest neighbours', tasks: ['classification', 'regression'], idea: 'A vote among the closest training points.', assumes: 'Nearby points behave alike, and distance means the same in every direction.', hypers: [
    { key: 'k', label: 'Neighbours k', min: 1, max: 60, int: true, log: true, default: 7, sweep: [60, 40, 25, 15, 9, 5, 3, 2, 1] },
  ] },
  { id: 'nb', label: 'Gaussian naive Bayes', tasks: ['classification'], idea: 'One axis-aligned Gaussian per class, combined with Bayes’ rule.', assumes: 'Inputs are independent within a class.', hypers: [] },
  { id: 'lda', label: 'Fisher discriminant (LDA)', tasks: ['classification'], idea: 'Projects onto the direction that best separates class means relative to their spread.', assumes: 'Every class is Gaussian with the same covariance.', hypers: [] },
  { id: 'gmm', label: 'Gaussian mixture classifier', tasks: ['classification'], idea: 'Fits several Gaussians per class by EM, then applies Bayes’ rule.', assumes: 'Each class is a handful of blobs.', hypers: [
    { key: 'comps', label: 'Gaussians per class', min: 1, max: 8, int: true, default: 3, sweep: [1, 2, 3, 4, 5, 6, 7, 8] },
  ] },
  { id: 'tree', label: 'Decision tree', tasks: ['classification', 'regression'], idea: 'Asks one yes-or-no question about one input at a time.', assumes: 'Boundaries run parallel to the axes, so diagonals become staircases.', hypers: [
    { key: 'depth', label: 'Maximum depth', min: 1, max: 14, int: true, default: 5, sweep: [1, 2, 3, 4, 5, 6, 8, 10, 14] },
    { key: 'leaf', label: 'Smallest leaf', min: 1, max: 40, int: true, default: 2 },
  ] },
  { id: 'forest', label: 'Random forest', tasks: ['classification', 'regression'], idea: 'Averages many trees, each grown on a resampled dataset.', assumes: 'Averaging cancels the errors that single trees make independently.', hypers: [
    { key: 'trees', label: 'Trees', min: 1, max: 100, int: true, log: true, default: 40, sweep: [1, 2, 4, 7, 12, 20, 40, 70, 100] },
    { key: 'depth', label: 'Maximum depth', min: 1, max: 14, int: true, default: 8 },
    { key: 'leaf', label: 'Smallest leaf', min: 1, max: 40, int: true, default: 1 },
  ] },
  { id: 'svmLinear', label: 'Linear SVM', tasks: ['classification'], idea: 'The line with the widest margin. Only the points at the margin matter.', assumes: 'Classes separate along a straight line, with some slack.', hypers: [
    { key: 'C', label: 'Cost of violations C', min: 0.01, max: 100, log: true, default: 1, sweep: [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100] },
  ] },
  { id: 'svmRbf', label: 'Kernel SVM', tasks: ['classification'], idea: 'The widest margin in the feature space of a Gaussian kernel.', assumes: 'Similarity fades with distance at one length scale.', hypers: [
    { ...length, default: 0.7 }, { key: 'C', label: 'Cost of violations C', min: 0.01, max: 100, log: true, default: 2 },
  ] },
  { id: 'kernel', label: 'Kernel ridge', tasks: ['classification', 'regression'], idea: 'Least squares on kernel similarities to every training point.', assumes: 'The target is smooth at the kernel’s length scale.', hypers: [
    length, { key: 'l2', label: 'Ridge penalty', min: 1e-4, max: 10, log: true, default: 0.1 },
  ] },
  { id: 'gp', label: 'Gaussian process', tasks: ['classification', 'regression'], idea: 'A distribution over functions, conditioned on the data. It knows where it has not looked.', assumes: 'The target is a draw from the chosen kernel, with Gaussian noise.', hypers: [
    { ...length, default: 0.8 }, { key: 'variance', label: 'Signal variance', min: 0.05, max: 50, log: true, default: 2 },
    { key: 'noise', label: 'Noise standard deviation', min: 0.01, max: 1, log: true, default: 0.25, hint: 'Used for regression.' },
  ] },
  { id: 'mlp', label: 'Small neural network', tasks: ['classification', 'regression'], idea: 'Learns its own features by gradient descent.', assumes: 'Little, so it needs data and tuning.', hypers: [
    { key: 'width', label: 'Units in each of two layers', min: 1, max: 48, int: true, log: true, default: 12, sweep: [1, 2, 3, 4, 6, 8, 12, 24, 48] },
    { key: 'epochs', label: 'Epochs', min: 10, max: 600, int: true, log: true, default: 150 },
  ] },
];

export const methodOf = (id: MethodId): Method => METHODS.find((m) => m.id === id)!;
export type Params = Record<string, number>;
export const defaultsOf = (m: Method): Params => Object.fromEntries(m.hypers.map((h) => [h.key, h.default]));

/** Pieces of the fitted model worth drawing, already mapped to original units. */
export interface Detail {
  /** Mean and covariance of Gaussian components. */
  gaussians?: { x: number; y: number; cov: [number, number, number]; k: number; w: number }[];
  /** Row numbers in the dataset of the support vectors. */
  support?: number[];
  /** Signed decision value on the G×G grid (margin at ±1), or latent standard deviation. */
  margin?: Float32Array;
  latentSd?: Float32Array;
  /** Tree splits as line segments, with the depth of the question. */
  splits?: { axis: 0 | 1; at: number; lo: number; hi: number; depth: number }[];
  tree?: TreeView;
  /** LDA: direction in original units through the grand mean, and projections of the training points. */
  axis?: { x: number; y: number; dx: number; dy: number };
  projection?: { v: Float64Array; y: Float64Array };
  /** Predictions of individual forest members, for the spread between trees. */
  members?: Float32Array[];
  weights?: { name: string; value: number }[];
  importance?: { name: string; value: number }[];
}
export interface TreeView { label: string; n: number; value: number[]; left?: TreeView; right?: TreeView }

export interface Fitted {
  id: MethodId;
  params: Params;
  field: Float32Array;
  /** Regression: predictive standard deviation, total and from limited data only. */
  sd?: Float32Array;
  epistemic?: Float32Array;
  G: number;
  train: ClassificationReport | RegressionReport;
  val: ClassificationReport | RegressionReport;
  test?: ClassificationReport | RegressionReport;
  complexity: string;
  probabilistic: boolean;
  fitMs: number;
  predictMs: number;
  detail: Detail;
  error?: string;
}

export interface Bench {
  prep: Prepared;
  domain: Domain;
  Xtr: Vec;
  ytr: Vec;
  data: DataConfig;
  trainIdx: Int32Array;
}

export function makeBench(data: DataConfig): Bench {
  const prep = prepare({ data, features: ['x1', 'x2'], scaler: 'standard' });
  const { ds, X, d, idx } = prep;
  return { prep, domain: domainOf(ds, data), Xtr: takeRows(X, d, idx[0]), ytr: take(ds.y, idx[0]), data, trainIdx: idx[0] };
}

const rbf = (p: Params): KernelConfig => ({ kind: 'rbf', length: p.length, variance: p.variance ?? 1 });

interface Model {
  proba?(X: Vec): Vec;
  predict?(X: Vec): Vec;
  sd?(X: Vec): { total: Vec; epistemic: Vec };
  complexity: string;
  probabilistic: boolean;
  detail(b: Bench, grid: Vec): Detail;
}

function fitModel(b: Bench, id: MethodId, p: Params, seed: number): Model {
  const { prep: { ds, d, scaler, names }, Xtr: X, ytr: y } = b;
  const K = ds.classes;
  const cls = ds.task === 'classification';
  const X0 = scaler.shift;
  const S = scaler.scale;
  const two = d >= 2;
  const gaussian = (mean: ArrayLike<number>, o: number, cov: (i: number, j: number) => number, k: number, w: number) => ({
    x: mean[o] * S[0] + X0[0], y: two ? mean[o + 1] * S[1] + X0[1] : 0, k, w,
    cov: [cov(0, 0) * S[0] ** 2, two ? cov(0, 1) * S[0] * S[1] : 0, two ? cov(1, 1) * S[1] ** 2 : 0] as [number, number, number],
  });
  const none = () => ({});
  switch (id) {
    case 'linear': case 'poly': {
      const m = fitPolynomialRegression(X, d, y, id === 'linear' ? 1 : p.degree, id === 'linear' ? 0 : p.l2);
      return { ...m, probabilistic: false, detail: () => (id === 'linear' ? { weights: linearIn(m.predict, d, names) } : {}) };
    }
    case 'logistic': case 'polylogistic': {
      const m = fitLogistic(X, d, y, K, id === 'logistic' ? 1 : p.degree, p.l2);
      return { proba: m.proba, complexity: `${m.W.length} coefficients, ${m.iterations} Newton steps`, probabilistic: true, detail: () => (id === 'logistic' && K === 2 ? { weights: linearIn((Z) => logit(m.proba(Z)), d, names) } : {}) };
    }
    case 'knn': {
      const k = Math.min(p.k, y.length);
      return cls ? { ...fitKnnClassifier(X, d, y, K, k), detail: none } : { ...fitKnnRegressor(X, d, y, k), probabilistic: false, detail: none };
    }
    case 'nb': {
      const m = fitGaussianNB(X, d, y, K);
      return { ...m, detail: () => ({ gaussians: Array.from({ length: K }, (_, k) => gaussian(m.mean, k * d, (i, j) => (i === j ? m.variance[k * d + i] : 0), k, m.prior[k])) }) };
    }
    case 'lda': {
      const m = fitFisher(X, d, y, K);
      return {
        ...m, detail: () => {
          const dir = [m.direction[0] * S[0], two ? m.direction[1] * S[1] : 0];
          const len = Math.hypot(...dir);
          const v = Float64Array.from({ length: y.length }, (_, i) => { let s = 0; for (let j = 0; j < d; j++) s += X[i * d + j] * m.direction[j]; return s; });
          return {
            gaussians: Array.from({ length: K }, (_, k) => gaussian(m.means, k * d, (i, j) => m.pooled[i * d + j], k, 1 / K)),
            axis: { x: X0[0], y: two ? X0[1] : 0, dx: dir[0] / len, dy: dir[1] / len }, projection: { v, y },
          };
        },
      };
    }
    case 'gmm': {
      const m = fitGmmClassifier(X, d, y, K, p.comps, seed);
      return { ...m, detail: () => ({ gaussians: m.perClass.flatMap((s, k) => Array.from(s.weights, (w, c) => gaussian(s.means, c * d, (i, j) => s.covs[c * d * d + i * d + j], k, w))) }) };
    }
    case 'tree': case 'forest': {
      const o = { maxDepth: p.depth, minLeaf: p.leaf };
      const trees = id === 'tree' ? [growTree(X, d, y, cls ? K : 0, o)] : growForest(X, d, y, cls ? K : 0, { ...o, trees: p.trees, seed });
      const m = cls ? { proba: treesClassifier(trees, d, K).proba, complexity: treesClassifier(trees, d, K).complexity } : treesRegressor(trees, d);
      return {
        ...m, probabilistic: false,
        detail: (bench, grid) => {
          const imp = importance(trees, d);
          const base = { importance: names.map((name, j) => ({ name, value: imp[j] })) };
          if (id === 'tree') return { ...base, splits: d <= 2 && cls ? splitsOf(trees[0], bench, X0, S) : undefined, tree: viewTree(trees[0], names, X0, S, 4) };
          const few = trees.slice(0, 8);
          return { ...base, members: few.map((t) => Float32Array.from(cls ? treesClassifier([t], d, K).proba(grid) : treesRegressor([t], d).predict(grid))) };
        },
      };
    }
    case 'svmLinear': case 'svmRbf': {
      const k: KernelConfig = id === 'svmLinear' ? { kind: 'linear', length: 1, variance: 1 } : { kind: 'rbf', length: p.length, variance: 1 };
      const m = fitSvm(X, d, y, K, p.C, k);
      return { proba: m.proba, complexity: m.complexity, probabilistic: false, detail: (bench, grid) => ({ support: m.support.map((i) => bench.trainIdx[i]), margin: K === 2 ? Float32Array.from(m.machines[0].decision(grid)) : undefined }) };
    }
    case 'kernel': {
      if (cls) return { ...fitKernelClassifier(X, d, y, K, rbf(p), p.l2), detail: none };
      const mu = y.reduce((a, v) => a + v, 0) / y.length;
      const m = fitKernelRidge(X, d, y.map((v) => v - mu), rbf(p), p.l2);
      return { predict: (Z) => m.predict(Z).map((v) => v + mu), complexity: m.complexity, probabilistic: false, detail: none };
    }
    case 'gp': {
      if (!cls) {
        const m = fitGP(X, d, y, rbf(p), p.noise);
        return { predict: m.predict, sd: m.std, complexity: `log evidence ${m.logMarginal.toFixed(1)}`, probabilistic: true, detail: none };
      }
      if (K === 2) {
        const m = fitGpClassifier(X, d, y, rbf(p));
        return { proba: m.proba, complexity: `log evidence ${m.logMarginal.toFixed(1)}`, probabilistic: true, detail: (_, grid) => ({ latentSd: Float32Array.from(m.latent(grid).variance, Math.sqrt) }) };
      }
      // One-vs-rest Laplace approximations, normalized. The normalization is a convenience, not a joint model.
      const ms = Array.from({ length: K }, (_, c) => fitGpClassifier(X, d, y.map((v) => (v === c ? 1 : 0)), rbf(p)));
      return {
        complexity: `${K} one-vs-rest processes`, probabilistic: true, detail: none,
        proba: (Z) => {
          const n = Z.length / d;
          const out = new Float64Array(n * K);
          ms.forEach((m, c) => { const q = m.proba(Z); for (let i = 0; i < n; i++) out[i * K + c] = q[2 * i + 1]; });
          for (let i = 0; i < n; i++) { let s = 0; for (let c = 0; c < K; c++) s += out[i * K + c]; for (let c = 0; c < K; c++) out[i * K + c] /= s; }
          return out;
        },
      };
    }
    case 'mlp': {
      const s = mlpSession(b.data, p, seed);
      while (!s.done) s.stepEpoch();
      const w = s.trainer.model.info.totalParams;
      const run = (Z: Vec) => s.trainer.predict(Z);
      return {
        ...(cls ? { proba: (Z: Vec) => { const o = run(Z); const n = Z.length / d; return probs(o, n, K); } } : { predict: run }),
        complexity: `${w} weights`, probabilistic: cls, detail: none,
      };
    }
  }
}

const mlpSession = (data: DataConfig, p: Params, seed: number) => new Session({
  ...defaultConfig, data, seed, net: { ...defaultConfig.net, hidden: [p.width, p.width] },
  train: { ...defaultConfig.train, epochs: p.epochs, seed, optimizer: { ...defaultConfig.train.optimizer, lr: 0.01 } },
});

function probs(o: Vec, n: number, K: number): Vec {
  const out = new Float64Array(n * K);
  if (K === 2) for (let i = 0; i < n; i++) { out[2 * i + 1] = 1 / (1 + Math.exp(-o[i])); out[2 * i] = 1 - out[2 * i + 1]; }
  else for (let i = 0; i < n; i++) {
    let m = -Infinity;
    for (let k = 0; k < K; k++) m = Math.max(m, o[i * K + k]);
    let z = 0;
    for (let k = 0; k < K; k++) z += out[i * K + k] = Math.exp(o[i * K + k] - m);
    for (let k = 0; k < K; k++) out[i * K + k] /= z;
  }
  return out;
}
const logit = (P: Vec): Vec => Float64Array.from({ length: P.length / 2 }, (_, i) => Math.log(Math.max(P[2 * i + 1], 1e-300) / Math.max(P[2 * i], 1e-300)));

/** Slope and intercept of a function known to be linear, recovered by evaluating it at the unit vectors. */
function linearIn(f: (Z: Vec) => Vec, d: number, names: string[]): { name: string; value: number }[] {
  const Z = new Float64Array((d + 1) * d);
  for (let j = 0; j < d; j++) Z[(j + 1) * d + j] = 1;
  const v = f(Z);
  return [...names.map((name, j) => ({ name, value: v[j + 1] - v[0] })), { name: 'intercept', value: v[0] }];
}

/** Total impurity decrease per input, normalized to sum to one. */
function importance(trees: TreeNode[], d: number): Float64Array {
  const out = new Float64Array(d);
  const walk = (t: TreeNode) => {
    if (!t.left || !t.right) return;
    out[t.feature] += t.n * t.impurity - t.left.n * t.left.impurity - t.right.n * t.right.impurity;
    walk(t.left);
    walk(t.right);
  };
  trees.forEach(walk);
  const s = out.reduce((a, b) => a + b, 0) || 1;
  return out.map((v) => v / s);
}

function splitsOf(t: TreeNode, b: Bench, shift: Vec, scale: Vec): Detail['splits'] {
  const out: NonNullable<Detail['splits']> = [];
  const walk = (n: TreeNode, box: Domain) => {
    if (!n.left || !n.right) return;
    const at = n.threshold * scale[n.feature] + shift[n.feature];
    if (n.feature === 0) {
      out.push({ axis: 0, at, lo: box.y0, hi: box.y1, depth: n.depth });
      walk(n.left, { ...box, x1: Math.min(box.x1, at) });
      walk(n.right, { ...box, x0: Math.max(box.x0, at) });
    } else {
      out.push({ axis: 1, at, lo: box.x0, hi: box.x1, depth: n.depth });
      walk(n.left, { ...box, y1: Math.min(box.y1, at) });
      walk(n.right, { ...box, y0: Math.max(box.y0, at) });
    }
  };
  walk(t, b.domain);
  return out;
}

function viewTree(t: TreeNode, names: string[], shift: Vec, scale: Vec, depth: number): TreeView {
  const leaf = !t.left || !t.right || depth === 0;
  return {
    n: t.n, value: [...t.value], label: leaf ? (t.left ? 'more questions' : '') : `${names[t.feature]} ≤ ${(t.threshold * scale[t.feature] + shift[t.feature]).toFixed(2)}`,
    ...(leaf ? {} : { left: viewTree(t.left!, names, shift, scale, depth - 1), right: viewTree(t.right!, names, shift, scale, depth - 1) }),
  };
}

export function evaluateMethod(b: Bench, id: MethodId, params: Params, o: { G?: number; test?: boolean; seed?: number; detail?: boolean } = {}): Fitted {
  const { prep: { ds, X, d, idx, transform } } = b;
  const cls = ds.task === 'classification';
  const G = o.G ?? 56;
  const p = { ...defaultsOf(methodOf(id)), ...params };
  const t0 = performance.now();
  const m = fitModel(b, id, p, o.seed ?? 1);
  const fitMs = performance.now() - t0;
  const report = (k: 0 | 1 | 2) => {
    const Z = takeRows(X, d, idx[k]);
    const y = take(ds.y, idx[k]);
    if (cls) return classificationReport(y, m.proba!(Z), ds.classes);
    return regressionReport(y, m.predict!(Z), m.sd?.(Z).total);
  };
  const train = report(0);
  const t1 = performance.now();
  const val = report(1);
  const predictMs = performance.now() - t1;
  const means = new Float64Array(ds.d);
  for (const i of idx[0]) for (let j = 0; j < ds.d; j++) means[j] += ds.X[i * ds.d + j] / idx[0].length;
  const size = cls ? G : 200;
  const grid = transform(cls ? domainGrid(ds.d, b.domain, G, means) : lineGrid(ds.d, b.domain, size, means));
  const s = cls ? undefined : m.sd?.(grid);
  return {
    id, params: p, G: size, field: Float32Array.from(cls ? m.proba!(grid) : m.predict!(grid)), sd: s && Float32Array.from(s.total), epistemic: s && Float32Array.from(s.epistemic),
    train, val, test: o.test ? report(2) : undefined, complexity: m.complexity, probabilistic: m.probabilistic, fitMs, predictMs, detail: o.detail ? m.detail(b, grid) : {},
  };
}

/** One number per report, oriented so that lower is better: error rate or RMSE. */
export const errorOf = (r: ClassificationReport | RegressionReport): number => ('accuracy' in r ? 1 - r.accuracy : r.rmse);

export interface SweepPoint { value: number; train: number; trainCi: number; val: number; valCi: number }

/** Training and validation error against one hyperparameter, averaged over freshly drawn datasets. */
export function complexityCurve(data: DataConfig, id: MethodId, params: Params, key: string, repeats: number, tick?: (d: number) => void): SweepPoint[] {
  const h = methodOf(id).hypers.find((q) => q.key === key)!;
  const values = h.sweep ?? [];
  const fresh = data.kind !== 'custom' && data.kind !== 'csv';
  const benches = Array.from({ length: repeats }, (_, r) => makeBench(fresh ? { ...data, seed: data.seed + 100 * r } : { ...data, seed: data.seed + r }));
  let done = 0;
  return values.map((value) => {
    const e = benches.map((b, r) => {
      const n = b.ytr.length;
      const f = evaluateMethod(b, id, { ...params, [key]: key === 'k' ? Math.min(value, n) : value }, { G: 2, seed: 1 + r });
      tick?.(++done / (values.length * repeats));
      return [errorOf(f.train), errorOf(f.val)];
    });
    const a = meanStd(e.map((v) => v[0]));
    const v = meanStd(e.map((q) => q[1]));
    return { value, train: a.mean, trainCi: a.ci95, val: v.mean, valCi: v.ci95 };
  });
}

