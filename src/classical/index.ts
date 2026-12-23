/**
 * Classical machine learning, implemented directly from the textbook
 * definitions. Each `fit` returns a model whose `predict` works on row-major
 * inputs, so the same code draws decision fields and computes metrics.
 */
import { RNG } from '../engine/rng';
import {
  backSub, cholLogDet, cholSolve, cholesky, covariance, eigSym, forwardSub, gram, inverseSPD, matTVec, matVec, sqDist, type Vec,
} from '../engine/linalg';
import { softmaxRow } from '../engine/tensor';

export interface Classifier {
  /** Row-major [n, K] class probabilities, or scores normalized to sum to one. */
  proba(X: Vec): Vec;
  complexity: string;
  /** True when `proba` is a genuine probability model rather than a monotone score. */
  probabilistic: boolean;
}
export interface Regressor {
  predict(X: Vec): Vec;
  /** Predictive standard deviation, where the model defines one. */
  std?(X: Vec): { total: Vec; epistemic: Vec };
  complexity: string;
}

const rows = (X: Vec, d: number) => X.length / d;

// ---- linear models -------------------------------------------------------

export function polyFeatures(X: Vec, d: number, degree: number): { X: Vec; d: number; exps: number[][] } {
  const exps: number[][] = [];
  const rec = (j: number, left: number, cur: number[]) => {
    if (j === d) {
      exps.push(cur);
      return;
    }
    for (let e = 0; e <= left; e++) rec(j + 1, left - e, [...cur, e]);
  };
  rec(0, degree, []);
  exps.sort((a, b) => a.reduce((s, v) => s + v, 0) - b.reduce((s, v) => s + v, 0));
  const n = rows(X, d);
  const D = exps.length;
  const out = new Float64Array(n * D);
  for (let i = 0; i < n; i++)
    for (let k = 0; k < D; k++) {
      let v = 1;
      for (let j = 0; j < d; j++) v *= X[i * d + j] ** exps[k][j];
      out[i * D + k] = v;
    }
  return { X: out, d: D, exps };
}

/** Least squares with an optional ridge penalty; the first column (the intercept) is not penalized. */
export function ridgeSolve(P: Vec, D: number, y: ArrayLike<number>, lambda: number): Vec {
  const n = rows(P, D);
  const A = gram(P, n, D);
  for (let j = 1; j < D; j++) A[j * D + j] += lambda;
  return cholSolve(cholesky(A, D).L, D, matTVec(P, n, D, y));
}

export function fitPolynomialRegression(X: Vec, d: number, y: Vec, degree: number, lambda = 0): Regressor & { w: Vec } {
  // Inputs are scaled into [-1, 1] on the training range so high powers stay well conditioned.
  let m = 0;
  for (let i = 0; i < X.length; i++) m = Math.max(m, Math.abs(X[i]));
  const s = m || 1;
  const map = (Z: Vec) => polyFeatures(Z.map((v) => v / s), d, degree);
  const P = map(X);
  const w = ridgeSolve(P.X, P.d, y, lambda);
  return {
    w,
    predict: (Z) => matVec(map(Z).X, rows(Z, d), P.d, w),
    complexity: `${P.d} coefficients`,
  };
}

export function fitLogistic(X: Vec, d: number, y: Vec, K: number, degree = 1, l2 = 1e-3): Classifier & { W: Vec; D: number; iterations: number } {
  let m = 0;
  for (let i = 0; i < X.length; i++) m = Math.max(m, Math.abs(X[i]));
  const s = m || 1;
  const map = (Z: Vec) => polyFeatures(Z.map((v) => v / s), d, degree);
  const P = map(X);
  const D = P.d;
  const n = rows(X, d);
  // K−1 free class vectors for a binary problem, K otherwise (the penalty makes it identifiable).
  const C = K === 2 ? 1 : K;
  const W = new Float64Array(D * C);
  const M = D * C;
  let it = 0;
  const probs = (Z: Vec, nz: number): Vec => {
    const out = new Float64Array(nz * K);
    for (let i = 0; i < nz; i++) {
      for (let c = 0; c < C; c++) {
        let t = 0;
        for (let j = 0; j < D; j++) t += Z[i * D + j] * W[j * C + c];
        out[i * K + (C === 1 ? 1 : c)] = t;
      }
      softmaxRow(out, i * K, K, out);
    }
    return out;
  };
  const objective = () => {
    const p = probs(P.X, n);
    let f = 0;
    for (let i = 0; i < n; i++) f -= Math.log(Math.max(p[i * K + y[i]], 1e-300));
    for (let j = 1; j < D; j++) for (let c = 0; c < C; c++) f += 0.5 * l2 * n * W[j * C + c] ** 2;
    return f;
  };
  // Newton's method with a backtracking step.
  let f = objective();
  for (; it < 60; it++) {
    const p = probs(P.X, n);
    const g = new Float64Array(M);
    const H = new Float64Array(M * M);
    for (let i = 0; i < n; i++)
      for (let c = 0; c < C; c++) {
        const kc = C === 1 ? 1 : c;
        const pc = p[i * K + kc];
        const r = pc - (y[i] === kc ? 1 : 0);
        for (let a = 0; a < D; a++) {
          const xa = P.X[i * D + a];
          g[a * C + c] += r * xa;
          for (let e = 0; e < C; e++) {
            const w = pc * ((c === e ? 1 : 0) - p[i * K + (C === 1 ? 1 : e)]);
            for (let b = 0; b < D; b++) H[(a * C + c) * M + b * C + e] += w * xa * P.X[i * D + b];
          }
        }
      }
    for (let a = 0; a < D; a++)
      for (let c = 0; c < C; c++) {
        const q = a * C + c;
        if (a > 0) g[q] += l2 * n * W[q];
        H[q * M + q] += a > 0 ? l2 * n : 1e-9 * n;
      }
    const step = cholSolve(cholesky(H, M).L, M, g);
    const gnorm = Math.sqrt(g.reduce((t, v) => t + v * v, 0));
    if (gnorm < 1e-9 * n) break;
    const W0 = W.slice();
    let t = 1;
    let f1 = f;
    for (let h = 0; h < 30; h++, t /= 2) {
      for (let q = 0; q < M; q++) W[q] = W0[q] - t * step[q];
      f1 = objective();
      if (f1 <= f) break;
    }
    const done = f - f1 < 1e-12 * Math.abs(f);
    f = f1;
    if (done) break;
  }
  return {
    W, D, iterations: it, probabilistic: true, complexity: `${M} weights, ${it + 1} Newton steps`,
    proba: (Z) => probs(map(Z).X, rows(Z, d)),
  };
}

// ---- neighbours and Bayes ------------------------------------------------

export function kNearest(X: Vec, d: number, q: ArrayLike<number>, qi: number, k: number): { idx: number[]; dist: number[] } {
  const n = rows(X, d);
  const idx: number[] = [];
  const dist: number[] = [];
  for (let i = 0; i < n; i++) {
    const s = sqDist(X, i, q, qi, d);
    if (idx.length === k && s >= dist[k - 1]) continue;
    let p = idx.length;
    while (p > 0 && dist[p - 1] > s) p--;
    idx.splice(p, 0, i);
    dist.splice(p, 0, s);
    if (idx.length > k) {
      idx.pop();
      dist.pop();
    }
  }
  return { idx, dist: dist.map(Math.sqrt) };
}

export function fitKnnClassifier(X: Vec, d: number, y: Vec, K: number, k: number): Classifier {
  const kk = Math.min(k, y.length);
  return {
    probabilistic: false, complexity: `stores ${y.length} examples`,
    proba: (Z) => {
      const n = rows(Z, d);
      const out = new Float64Array(n * K);
      for (let i = 0; i < n; i++) for (const j of kNearest(X, d, Z, i, kk).idx) out[i * K + y[j]] += 1 / kk;
      return out;
    },
  };
}
export function fitKnnRegressor(X: Vec, d: number, y: Vec, k: number): Regressor {
  const kk = Math.min(k, y.length);
  return {
    complexity: `stores ${y.length} examples`,
    predict: (Z) => {
      const n = rows(Z, d);
      const out = new Float64Array(n);
      for (let i = 0; i < n; i++) for (const j of kNearest(X, d, Z, i, kk).idx) out[i] += y[j] / kk;
      return out;
    },
  };
}

export function fitGaussianNB(X: Vec, d: number, y: Vec, K: number): Classifier & { mean: Vec; variance: Vec; prior: Vec } {
  const n = y.length;
  const cnt = new Float64Array(K);
  const mean = new Float64Array(K * d);
  const va = new Float64Array(K * d);
  for (let i = 0; i < n; i++) {
    cnt[y[i]]++;
    for (let j = 0; j < d; j++) mean[y[i] * d + j] += X[i * d + j];
  }
  for (let k = 0; k < K; k++) for (let j = 0; j < d; j++) mean[k * d + j] /= Math.max(cnt[k], 1);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) va[y[i] * d + j] += (X[i * d + j] - mean[y[i] * d + j]) ** 2;
  // Same variance floor as scikit-learn: 1e-9 of the largest feature variance. If every feature is constant, any positive floor will do.
  const { cov } = covariance(X, n, d);
  let vmax = 0;
  for (let j = 0; j < d; j++) vmax = Math.max(vmax, cov[j * d + j]);
  for (let k = 0; k < K; k++) for (let j = 0; j < d; j++) va[k * d + j] = va[k * d + j] / Math.max(cnt[k], 1) + 1e-9 * (vmax || 1);
  const prior = cnt.map((c) => c / n);
  return {
    mean, variance: va, prior, probabilistic: true, complexity: `${K * (2 * d + 1) - 1} parameters`,
    proba: (Z) => {
      const m = rows(Z, d);
      const out = new Float64Array(m * K);
      for (let i = 0; i < m; i++) {
        for (let k = 0; k < K; k++) {
          let lp = prior[k] > 0 ? Math.log(prior[k]) : -1e300;
          for (let j = 0; j < d; j++) {
            const v = va[k * d + j];
            lp -= 0.5 * (Math.log(2 * Math.PI * v) + (Z[i * d + j] - mean[k * d + j]) ** 2 / v);
          }
          out[i * K + k] = lp;
        }
        softmaxRow(out, i * K, K, out);
      }
      return out;
    },
  };
}

// ---- trees ---------------------------------------------------------------

export interface TreeNode {
  feature: number;
  threshold: number;
  left: TreeNode | null;
  right: TreeNode | null;
  /** Class distribution, or a single mean for regression. */
  value: Float64Array;
  n: number;
  impurity: number;
  depth: number;
}

export interface TreeOptions {
  maxDepth: number;
  minLeaf: number;
  /** Features tried at each split; all of them by default. */
  maxFeatures?: number;
  rng?: RNG;
}

/** CART. K classes with Gini impurity, or K = 0 for variance-reducing regression splits. */
export function growTree(X: Vec, d: number, y: Vec, K: number, o: TreeOptions, sample?: Int32Array): TreeNode {
  const build = (idx: Int32Array, depth: number): TreeNode => {
    const n = idx.length;
    const value = new Float64Array(Math.max(K, 1));
    let sum = 0;
    let sum2 = 0;
    for (let i = 0; i < n; i++) {
      const v = y[idx[i]];
      if (K) value[v]++;
      sum += v;
      sum2 += v * v;
    }
    let imp: number;
    if (K) {
      let s = 0;
      for (let k = 0; k < K; k++) s += (value[k] /= n) ** 2;
      imp = 1 - s;
    } else {
      value[0] = sum / n;
      imp = Math.max(0, sum2 / n - (sum / n) ** 2);
    }
    const node: TreeNode = { feature: -1, threshold: 0, left: null, right: null, value, n, impurity: imp, depth };
    if (depth >= o.maxDepth || n < 2 * o.minLeaf || imp < 1e-12) return node;

    const feats = Array.from({ length: d }, (_, j) => j);
    if (o.maxFeatures && o.maxFeatures < d && o.rng) o.rng.shuffle(feats).splice(o.maxFeatures);
    let best = -Infinity;
    let bf = -1;
    let bt = 0;
    for (const f of feats) {
      const ord = Array.from(idx).sort((a, b) => X[a * d + f] - X[b * d + f]);
      const L = new Float64Array(Math.max(K, 1));
      const total = K ? value.map((v) => v * n) : new Float64Array([sum]);
      let nl = 0;
      let sl = 0;
      for (let i = 0; i < n - 1; i++) {
        const v = y[ord[i]];
        nl++;
        if (K) L[v]++;
        else sl += v;
        const a = X[ord[i] * d + f];
        const b = X[ord[i + 1] * d + f];
        if (b - a < 1e-12 || nl < o.minLeaf || n - nl < o.minLeaf) continue;
        // Maximizing Σ (class count²)/n over children is the same as minimizing weighted Gini; likewise for variance.
        let g = 0;
        if (K)
          for (let k = 0; k < K; k++) g += (L[k] * L[k]) / nl + (total[k] - L[k]) ** 2 / (n - nl);
        else g = (sl * sl) / nl + (sum - sl) ** 2 / (n - nl);
        if (g > best + 1e-12) {
          best = g;
          bf = f;
          bt = (a + b) / 2;
        }
      }
    }
    if (bf < 0) return node;
    node.feature = bf;
    node.threshold = bt;
    node.left = build(idx.filter((i) => X[i * d + bf] <= bt), depth + 1);
    node.right = build(idx.filter((i) => X[i * d + bf] > bt), depth + 1);
    return node;
  };
  return build(sample ?? Int32Array.from({ length: y.length }, (_, i) => i), 0);
}

export function treeLeaf(t: TreeNode, X: ArrayLike<number>, off: number): TreeNode {
  let n = t;
  while (n.left) n = X[off + n.feature] <= n.threshold ? n.left : n.right!;
  return n;
}
export const countLeaves = (t: TreeNode): number => (t.left ? countLeaves(t.left) + countLeaves(t.right!) : 1);
export const treeDepth = (t: TreeNode): number => (t.left ? 1 + Math.max(treeDepth(t.left), treeDepth(t.right!)) : 0);

export interface ForestOptions extends TreeOptions {
  trees: number;
  seed: number;
}

export function growForest(X: Vec, d: number, y: Vec, K: number, o: ForestOptions): TreeNode[] {
  const rng = new RNG(o.seed);
  const n = y.length;
  return Array.from({ length: o.trees }, () => {
    const boot = Int32Array.from({ length: n }, () => rng.int(n));
    return growTree(X, d, y, K, { ...o, rng, maxFeatures: o.maxFeatures ?? Math.max(1, Math.round(Math.sqrt(d))) }, boot);
  });
}

export function treesClassifier(trees: TreeNode[], d: number, K: number): Classifier {
  const leaves = trees.reduce((s, t) => s + countLeaves(t), 0);
  return {
    probabilistic: false,
    complexity: trees.length === 1 ? `${leaves} leaves, depth ${treeDepth(trees[0])}` : `${trees.length} trees, ${leaves} leaves`,
    proba: (Z) => {
      const n = rows(Z, d);
      const out = new Float64Array(n * K);
      for (const t of trees)
        for (let i = 0; i < n; i++) {
          const v = treeLeaf(t, Z, i * d).value;
          for (let k = 0; k < K; k++) out[i * K + k] += v[k] / trees.length;
        }
      return out;
    },
  };
}
export function treesRegressor(trees: TreeNode[], d: number): Regressor {
  const leaves = trees.reduce((s, t) => s + countLeaves(t), 0);
  return {
    complexity: trees.length === 1 ? `${leaves} leaves, depth ${treeDepth(trees[0])}` : `${trees.length} trees, ${leaves} leaves`,
    predict: (Z) => {
      const n = rows(Z, d);
      const out = new Float64Array(n);
      for (const t of trees) for (let i = 0; i < n; i++) out[i] += treeLeaf(t, Z, i * d).value[0] / trees.length;
      return out;
    },
  };
}

// ---- kernels -------------------------------------------------------------

export type KernelKind = 'linear' | 'poly' | 'rbf' | 'matern32' | 'matern52' | 'periodic' | 'laplace' | 'rq';
export const KERNELS: { value: KernelKind; label: string }[] = [
  { value: 'rbf', label: 'Squared exponential (RBF)' },
  { value: 'matern32', label: 'Matérn 3/2' },
  { value: 'matern52', label: 'Matérn 5/2' },
  { value: 'laplace', label: 'Exponential (Matérn 1/2)' },
  { value: 'rq', label: 'Rational quadratic' },
  { value: 'periodic', label: 'Periodic' },
  { value: 'linear', label: 'Linear' },
  { value: 'poly', label: 'Polynomial' },
];
export interface KernelConfig {
  kind: KernelKind;
  length: number;
  variance: number;
  period?: number;
  degree?: number;
}

export function kernel(c: KernelConfig, A: ArrayLike<number>, i: number, B: ArrayLike<number>, j: number, d: number): number {
  const { kind, length: l, variance: v } = c;
  if (kind === 'linear' || kind === 'poly') {
    let s = 0;
    for (let k = 0; k < d; k++) s += A[i * d + k] * B[j * d + k];
    return kind === 'linear' ? v * (s / (l * l) + 1) : v * (s / (l * l) + 1) ** (c.degree ?? 3);
  }
  const r2 = sqDist(A, i, B, j, d);
  if (kind === 'rbf') return v * Math.exp(-r2 / (2 * l * l));
  const r = Math.sqrt(r2);
  switch (kind) {
    case 'laplace': return v * Math.exp(-r / l);
    case 'matern32': return v * (1 + (Math.sqrt(3) * r) / l) * Math.exp((-Math.sqrt(3) * r) / l);
    case 'matern52': return v * (1 + (Math.sqrt(5) * r) / l + (5 * r2) / (3 * l * l)) * Math.exp((-Math.sqrt(5) * r) / l);
    case 'rq': return v / (1 + r2 / (2 * l * l));
    case 'periodic': {
      const s = Math.sin((Math.PI * r) / (c.period ?? 2));
      return v * Math.exp((-2 * s * s) / (l * l));
    }
  }
}

export function kernelMatrix(c: KernelConfig, A: Vec, B: Vec, d: number): Vec {
  const n = rows(A, d);
  const m = rows(B, d);
  const K = new Float64Array(n * m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) K[i * m + j] = kernel(c, A, i, B, j, d);
  return K;
}

/** Kernel ridge regression: f(x) = Σ αᵢ k(xᵢ, x) with α = (K + λI)⁻¹ y. */
export function fitKernelRidge(X: Vec, d: number, y: Vec, k: KernelConfig, lambda: number): Regressor & { alpha: Vec } {
  const n = y.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += y[i] / n;
  const K = kernelMatrix(k, X, X, d);
  for (let i = 0; i < n; i++) K[i * n + i] += lambda;
  const alpha = cholSolve(cholesky(K, n).L, n, y.map((v) => v - m));
  return {
    alpha, complexity: `${n} dual weights`,
    predict: (Z) => {
      const nz = rows(Z, d);
      const out = new Float64Array(nz).fill(m);
      for (let i = 0; i < nz; i++) for (let j = 0; j < n; j++) out[i] += alpha[j] * kernel(k, Z, i, X, j, d);
      return out;
    },
  };
}

/** One kernel ridge regressor per class on ±1 targets; scores pass through a softmax for display. */
export function fitKernelClassifier(X: Vec, d: number, y: Vec, K: number, k: KernelConfig, lambda: number): Classifier {
  const ms = Array.from({ length: K }, (_, c) => fitKernelRidge(X, d, y.map((v) => (v === c ? 1 : -1)), k, lambda));
  return {
    probabilistic: false, complexity: `${y.length * (K === 2 ? 1 : K)} dual weights`,
    proba: (Z) => {
      const n = rows(Z, d);
      const out = new Float64Array(n * K);
      ms.forEach((m, c) => m.predict(Z).forEach((v, i) => (out[i * K + c] = 2 * v)));
      for (let i = 0; i < n; i++) softmaxRow(out, i * K, K, out);
      return out;
    },
  };
}

// ---- support vector machines ---------------------------------------------

export interface BinarySvm {
  alpha: Vec;
  b: number;
  support: number[];
  decision(Z: Vec): Vec;
  iterations: number;
  dualObjective: number;
}

/** Soft-margin SVM solved in the dual by SMO with second-order working-set selection (Fan, Chen & Lin, 2005). */
export function fitBinarySvm(X: Vec, d: number, s: ArrayLike<number>, C: number, k: KernelConfig, tol = 1e-4): BinarySvm {
  const n = s.length;
  const K = kernelMatrix(k, X, X, d);
  const a = new Float64Array(n);
  const G = new Float64Array(n).fill(-1);
  let it = 0;
  const maxIt = Math.max(100000, 100 * n);
  let up = 0;
  let lo = 0;
  for (; it < maxIt; it++) {
    let i = -1;
    up = -Infinity;
    lo = Infinity;
    for (let t = 0; t < n; t++) {
      const v = -s[t] * G[t];
      if ((s[t] > 0 ? a[t] < C : a[t] > 0) && v > up) {
        up = v;
        i = t;
      }
    }
    let j = -1;
    let best = Infinity;
    for (let t = 0; t < n; t++) {
      if (!(s[t] > 0 ? a[t] > 0 : a[t] < C)) continue;
      const v = -s[t] * G[t];
      if (v < lo) lo = v;
      const b = up - v;
      if (b > 0 && i >= 0) {
        const q = Math.max(K[i * n + i] + K[t * n + t] - 2 * K[i * n + t], 1e-12);
        const o = -(b * b) / q;
        if (o < best) {
          best = o;
          j = t;
        }
      }
    }
    if (i < 0 || j < 0 || up - lo < tol) break;
    const q = Math.max(K[i * n + i] + K[j * n + j] - 2 * K[i * n + j], 1e-12);
    const b = -s[i] * G[i] + s[j] * G[j];
    const ai = a[i];
    const aj = a[j];
    const sum = s[i] * ai + s[j] * aj;
    a[i] = Math.min(C, Math.max(0, ai + (s[i] * b) / q));
    a[j] = Math.min(C, Math.max(0, s[j] * (sum - s[i] * a[i])));
    a[i] = Math.min(C, Math.max(0, s[i] * (sum - s[j] * a[j])));
    const di = a[i] - ai;
    const dj = a[j] - aj;
    for (let t = 0; t < n; t++) G[t] += s[t] * (s[i] * K[i * n + t] * di + s[j] * K[j * n + t] * dj);
  }
  let bs = 0;
  let nf = 0;
  for (let t = 0; t < n; t++)
    if (a[t] > 1e-8 * C && a[t] < C * (1 - 1e-8)) {
      bs += -s[t] * G[t];
      nf++;
    }
  const b = nf ? bs / nf : (up + lo) / 2;
  const support: number[] = [];
  let obj = 0;
  for (let t = 0; t < n; t++) {
    if (a[t] > 1e-8 * C) support.push(t);
    obj += 0.5 * a[t] * (G[t] - 1);
  }
  return {
    alpha: a, b, support, iterations: it, dualObjective: -obj,
    decision: (Z) => {
      const m = rows(Z, d);
      const out = new Float64Array(m).fill(b);
      for (let i = 0; i < m; i++) for (const t of support) out[i] += a[t] * s[t] * kernel(k, Z, i, X, t, d);
      return out;
    },
  };
}

export function fitSvm(X: Vec, d: number, y: Vec, K: number, C: number, k: KernelConfig): Classifier & { machines: BinarySvm[]; support: number[] } {
  const machines = K === 2
    ? [fitBinarySvm(X, d, y.map((v) => (v === 1 ? 1 : -1)), C, k)]
    : Array.from({ length: K }, (_, c) => fitBinarySvm(X, d, y.map((v) => (v === c ? 1 : -1)), C, k));
  const support = [...new Set(machines.flatMap((m) => m.support))];
  return {
    machines, support, probabilistic: false, complexity: `${support.length} support vectors of ${y.length}`,
    proba: (Z) => {
      const n = rows(Z, d);
      const out = new Float64Array(n * K);
      if (K === 2) machines[0].decision(Z).forEach((f, i) => {
        out[i * 2 + 1] = 1 / (1 + Math.exp(-2 * f));
        out[i * 2] = 1 - out[i * 2 + 1];
      });
      else {
        machines.forEach((m, c) => m.decision(Z).forEach((f, i) => (out[i * K + c] = 2 * f)));
        for (let i = 0; i < n; i++) softmaxRow(out, i * K, K, out);
      }
      return out;
    },
  };
}

// ---- Gaussian processes --------------------------------------------------

export interface GpRegressor extends Regressor {
  logMarginal: number;
  /** Posterior mean and full covariance at Z. */
  posterior(Z: Vec): { mean: Vec; cov: Vec };
  std(Z: Vec): { total: Vec; epistemic: Vec };
}

export function fitGP(X: Vec, d: number, y: ArrayLike<number>, k: KernelConfig, noise: number, centre = true): GpRegressor {
  const n = y.length;
  let m = 0;
  if (centre) for (let i = 0; i < n; i++) m += y[i] / n;
  const K = kernelMatrix(k, X, X, d);
  for (let i = 0; i < n; i++) K[i * n + i] += noise * noise;
  const { L } = n ? cholesky(K, n) : { L: new Float64Array(0) };
  const r = Float64Array.from({ length: n }, (_, i) => y[i] - m);
  const alpha = cholSolve(L, n, r);
  let fit = 0;
  for (let i = 0; i < n; i++) fit += r[i] * alpha[i];
  const predict = (Z: Vec) => {
    const nz = rows(Z, d);
    const out = new Float64Array(nz).fill(m);
    for (let i = 0; i < nz; i++) for (let j = 0; j < n; j++) out[i] += alpha[j] * kernel(k, Z, i, X, j, d);
    return out;
  };
  return {
    logMarginal: -0.5 * fit - 0.5 * cholLogDet(L, n) - 0.5 * n * Math.log(2 * Math.PI),
    complexity: `${n}×${n} covariance`,
    predict,
    std: (Z) => {
      const nz = rows(Z, d);
      const total = new Float64Array(nz);
      const epistemic = new Float64Array(nz);
      const ks = new Float64Array(n);
      for (let i = 0; i < nz; i++) {
        for (let j = 0; j < n; j++) ks[j] = kernel(k, Z, i, X, j, d);
        const v = forwardSub(L, n, ks);
        let q = kernel(k, Z, i, Z, i, d);
        for (let j = 0; j < n; j++) q -= v[j] * v[j];
        q = Math.max(q, 0);
        epistemic[i] = Math.sqrt(q);
        total[i] = Math.sqrt(q + noise * noise);
      }
      return { total, epistemic };
    },
    posterior: (Z) => {
      const nz = rows(Z, d);
      const cov = kernelMatrix(k, Z, Z, d);
      const V: Vec[] = [];
      const ks = new Float64Array(n);
      for (let i = 0; i < nz; i++) {
        for (let j = 0; j < n; j++) ks[j] = kernel(k, Z, i, X, j, d);
        V.push(forwardSub(L, n, ks));
      }
      for (let i = 0; i < nz; i++)
        for (let j = 0; j <= i; j++) {
          let s = 0;
          for (let t = 0; t < n; t++) s += V[i][t] * V[j][t];
          cov[i * nz + j] -= s;
          cov[j * nz + i] = cov[i * nz + j];
        }
      return { mean: predict(Z), cov };
    },
  };
}

/** Binary GP classification with a logistic likelihood and the Laplace approximation (Rasmussen & Williams, alg. 3.1–3.2). */
export function fitGpClassifier(X: Vec, d: number, y: Vec, k: KernelConfig): Classifier & { logMarginal: number; latent(Z: Vec): { mean: Vec; variance: Vec } } {
  const n = y.length;
  const K = kernelMatrix(k, X, X, d);
  const f = new Float64Array(n);
  const sg = (v: number) => 1 / (1 + Math.exp(-v));
  let L: Vec = new Float64Array(n * n);
  let sw = new Float64Array(n);
  let grad = new Float64Array(n);
  let lml = 0;
  for (let it = 0; it < 60; it++) {
    const pi = f.map(sg);
    const w = pi.map((p) => p * (1 - p));
    sw = w.map(Math.sqrt);
    grad = pi.map((p, i) => y[i] - p);
    const B = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) B[i * n + j] = sw[i] * K[i * n + j] * sw[j] + (i === j ? 1 : 0);
    L = cholesky(B, n).L;
    const b = f.map((v, i) => w[i] * v + grad[i]);
    const Kb = matVec(K, n, n, b);
    const t = cholSolve(L, n, Kb.map((v, i) => sw[i] * v));
    const a = b.map((v, i) => v - sw[i] * t[i]);
    const nf = matVec(K, n, n, a);
    let diff = 0;
    let af = 0;
    let ll = 0;
    for (let i = 0; i < n; i++) {
      diff = Math.max(diff, Math.abs(nf[i] - f[i]));
      f[i] = nf[i];
      af += a[i] * nf[i];
      ll += -Math.log1p(Math.exp(-(2 * y[i] - 1) * nf[i]));
    }
    lml = -0.5 * af + ll - 0.5 * cholLogDet(L, n);
    if (diff < 1e-8) break;
  }
  grad = f.map((v, i) => y[i] - sg(v));
  const latent = (Z: Vec) => {
    const m = rows(Z, d);
    const mean = new Float64Array(m);
    const variance = new Float64Array(m);
    const ks = new Float64Array(n);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        ks[j] = kernel(k, Z, i, X, j, d);
        mean[i] += ks[j] * grad[j];
      }
      const v = forwardSub(L, n, ks.map((q, j) => q * sw[j]));
      variance[i] = Math.max(0, kernel(k, Z, i, Z, i, d) - v.reduce((s, q) => s + q * q, 0));
    }
    return { mean, variance };
  };
  return {
    latent, logMarginal: lml, probabilistic: true, complexity: `${n}×${n} covariance`,
    proba: (Z) => {
      const { mean, variance } = latent(Z);
      const out = new Float64Array(mean.length * 2);
      // MacKay's approximation to the logistic–Gaussian integral.
      for (let i = 0; i < mean.length; i++) {
        const p = sg(mean[i] / Math.sqrt(1 + (Math.PI * variance[i]) / 8));
        out[2 * i] = 1 - p;
        out[2 * i + 1] = p;
      }
      return out;
    },
  };
}

// ---- unsupervised --------------------------------------------------------

export interface KMeansStep {
  centres: Vec;
  assign: Int32Array;
  inertia: number;
}

/** Lloyd's algorithm from k-means++ seeds; every iteration is returned so it can be replayed. */
export function kmeans(X: Vec, d: number, k: number, seed: number, maxIt = 100): KMeansStep[] {
  const n = rows(X, d);
  const r = new RNG(seed);
  const C = new Float64Array(k * d);
  const first = r.int(n);
  C.set(X.subarray(first * d, (first + 1) * d), 0);
  const D = new Float64Array(n).fill(Infinity);
  for (let c = 1; c < k; c++) {
    for (let i = 0; i < n; i++) D[i] = Math.min(D[i], sqDist(X, i, C, c - 1, d));
    const j = r.categorical(D);
    C.set(X.subarray(j * d, (j + 1) * d), c * d);
  }
  const steps: KMeansStep[] = [];
  for (let it = 0; it < maxIt; it++) {
    const assign = new Int32Array(n);
    let inertia = 0;
    for (let i = 0; i < n; i++) {
      let b = Infinity;
      for (let c = 0; c < k; c++) {
        const s = sqDist(X, i, C, c, d);
        if (s < b) {
          b = s;
          assign[i] = c;
        }
      }
      inertia += b;
    }
    steps.push({ centres: C.slice(), assign, inertia });
    const cnt = new Float64Array(k);
    const N = new Float64Array(k * d);
    for (let i = 0; i < n; i++) {
      cnt[assign[i]]++;
      for (let j = 0; j < d; j++) N[assign[i] * d + j] += X[i * d + j];
    }
    let moved = 0;
    for (let c = 0; c < k; c++)
      for (let j = 0; j < d; j++) {
        const v = cnt[c] ? N[c * d + j] / cnt[c] : C[c * d + j];
        moved = Math.max(moved, Math.abs(v - C[c * d + j]));
        C[c * d + j] = v;
      }
    if (moved < 1e-9) break;
  }
  return steps;
}

export interface Pca {
  mean: Vec;
  /** Principal axes in columns, d×d. */
  components: Vec;
  variance: Vec;
  ratio: Vec;
  transform(Z: Vec, k: number): Vec;
}

export function pca(X: Vec, d: number): Pca {
  const n = rows(X, d);
  const { mean, cov } = covariance(X, n, d, 1);
  const e = eigSym(cov, d);
  const variance = e.values.map((v) => Math.max(v, 0));
  const total = variance.reduce((s, v) => s + v, 0) || 1;
  return {
    mean, components: e.vectors, variance, ratio: variance.map((v) => v / total),
    transform: (Z, k) => {
      const m = rows(Z, d);
      const out = new Float64Array(m * k);
      for (let i = 0; i < m; i++)
        for (let c = 0; c < k; c++) {
          let s = 0;
          for (let j = 0; j < d; j++) s += (Z[i * d + j] - mean[j]) * e.vectors[j * d + c];
          out[i * k + c] = s;
        }
      return out;
    },
  };
}

export interface FisherLda extends Classifier {
  /** Direction that maximizes between-class over within-class scatter. */
  direction: Vec;
  means: Vec;
  pooled: Vec;
  separation: number;
}

/** Fisher's discriminant with a shared covariance; the direction solves S_w⁻¹ S_b w = λ w. */
export function fitFisher(X: Vec, d: number, y: Vec, K: number): FisherLda {
  const n = y.length;
  const cnt = new Float64Array(K);
  const means = new Float64Array(K * d);
  const grand = new Float64Array(d);
  for (let i = 0; i < n; i++) {
    cnt[y[i]]++;
    for (let j = 0; j < d; j++) {
      means[y[i] * d + j] += X[i * d + j];
      grand[j] += X[i * d + j] / n;
    }
  }
  for (let k = 0; k < K; k++) for (let j = 0; j < d; j++) means[k * d + j] /= Math.max(1, cnt[k]);
  const Sw = new Float64Array(d * d);
  for (let i = 0; i < n; i++)
    for (let a = 0; a < d; a++)
      for (let b = 0; b < d; b++) Sw[a * d + b] += (X[i * d + a] - means[y[i] * d + a]) * (X[i * d + b] - means[y[i] * d + b]);
  const Sb = new Float64Array(d * d);
  for (let k = 0; k < K; k++)
    for (let a = 0; a < d; a++)
      for (let b = 0; b < d; b++) Sb[a * d + b] += cnt[k] * (means[k * d + a] - grand[a]) * (means[k * d + b] - grand[b]);
  // Whiten with the Cholesky factor of S_w, then take the leading eigenvector.
  const { L } = cholesky(Sw, d);
  const M = new Float64Array(d * d);
  const cols: Vec[] = [];
  for (let b = 0; b < d; b++) cols.push(forwardSub(L, d, Float64Array.from({ length: d }, (_, a) => Sb[a * d + b])));
  for (let a = 0; a < d; a++) {
    const row = forwardSub(L, d, Float64Array.from({ length: d }, (_, b) => cols[b][a]));
    for (let b = 0; b < d; b++) M[b * d + a] = row[b];
  }
  const e = eigSym(M, d);
  let w = backSub(L, d, Float64Array.from({ length: d }, (_, a) => e.vectors[a * d]));
  const nw = Math.hypot(...w);
  w = w.map((v) => v / nw);
  // Maximum-likelihood divisor n, as in the naive Bayes and mixture models here (some texts use n − K).
  const pooled = Sw.map((v) => v / n);
  const P = inverseSPD(pooled, d);
  return {
    direction: w, means, pooled, separation: e.values[0], probabilistic: true,
    complexity: `${K * d + (d * (d + 1)) / 2 + K - 1} parameters`,
    proba: (Z) => {
      const m = rows(Z, d);
      const out = new Float64Array(m * K);
      for (let i = 0; i < m; i++) {
        for (let k = 0; k < K; k++) {
          let q = 0;
          for (let a = 0; a < d; a++)
            for (let b = 0; b < d; b++) q += (Z[i * d + a] - means[k * d + a]) * P[a * d + b] * (Z[i * d + b] - means[k * d + b]);
          out[i * K + k] = Math.log(Math.max(cnt[k] / n, 1e-300)) - 0.5 * q;
        }
        softmaxRow(out, i * K, K, out);
      }
      return out;
    },
  };
}

export interface GmmState {
  weights: Vec;
  means: Vec;
  covs: Vec; // k × d × d
  resp: Vec; // n × k
  logLik: number; // mean per point
}

export function gmmLogPdf(X: Vec, d: number, s: Pick<GmmState, 'weights' | 'means' | 'covs'>): Vec {
  const n = rows(X, d);
  const k = s.weights.length;
  const out = new Float64Array(n * k);
  for (let c = 0; c < k; c++) {
    const { L } = cholesky(s.covs.slice(c * d * d, (c + 1) * d * d), d);
    const base = Math.log(s.weights[c]) - 0.5 * (d * Math.log(2 * Math.PI) + cholLogDet(L, d));
    const r = new Float64Array(d);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) r[j] = X[i * d + j] - s.means[c * d + j];
      const z = forwardSub(L, d, r);
      let q = 0;
      for (let j = 0; j < d; j++) q += z[j] * z[j];
      out[i * k + c] = base - 0.5 * q;
    }
  }
  return out;
}

export function gmmInit(X: Vec, d: number, k: number, seed: number): GmmState {
  const n = rows(X, d);
  const r = new RNG(seed);
  const p = r.permutation(n);
  const means = new Float64Array(k * d);
  for (let c = 0; c < k; c++) means.set(X.subarray(p[c % n] * d, (p[c % n] + 1) * d), c * d);
  const { cov } = covariance(X, n, d);
  const covs = new Float64Array(k * d * d);
  for (let c = 0; c < k; c++) for (let j = 0; j < d; j++) covs[c * d * d + j * d + j] = Math.max(cov[j * d + j] / k, 1e-3);
  return gmmE(X, d, { weights: new Float64Array(k).fill(1 / k), means, covs, resp: new Float64Array(n * k), logLik: -Infinity });
}

/** E-step: responsibilities and the log-likelihood of the current parameters. */
export function gmmE(X: Vec, d: number, s: GmmState): GmmState {
  const k = s.weights.length;
  const n = rows(X, d);
  const lp = gmmLogPdf(X, d, s);
  const resp = new Float64Array(n * k);
  let ll = 0;
  for (let i = 0; i < n; i++) {
    let mx = -Infinity;
    for (let c = 0; c < k; c++) mx = Math.max(mx, lp[i * k + c]);
    let z = 0;
    for (let c = 0; c < k; c++) z += resp[i * k + c] = Math.exp(lp[i * k + c] - mx);
    for (let c = 0; c < k; c++) resp[i * k + c] /= z;
    ll += Math.log(z) + mx;
  }
  return { ...s, resp, logLik: ll / n };
}

/** M-step: weighted means, covariances and mixing proportions. */
export function gmmM(X: Vec, d: number, s: GmmState, reg = 1e-6): GmmState {
  const k = s.weights.length;
  const n = rows(X, d);
  const weights = new Float64Array(k);
  const means = new Float64Array(k * d);
  const covs = new Float64Array(k * d * d);
  for (let c = 0; c < k; c++) {
    let nk = 1e-12;
    for (let i = 0; i < n; i++) nk += s.resp[i * k + c];
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) means[c * d + j] += (s.resp[i * k + c] * X[i * d + j]) / nk;
    for (let i = 0; i < n; i++)
      for (let a = 0; a < d; a++)
        for (let b = 0; b < d; b++)
          covs[c * d * d + a * d + b] += (s.resp[i * k + c] * (X[i * d + a] - means[c * d + a]) * (X[i * d + b] - means[c * d + b])) / nk;
    for (let j = 0; j < d; j++) covs[c * d * d + j * d + j] += reg;
    weights[c] = nk / n;
  }
  return { ...s, weights, means, covs };
}

export function fitGmm(X: Vec, d: number, k: number, seed: number, maxIt = 200, tol = 1e-7): GmmState[] {
  const states = [gmmInit(X, d, k, seed)];
  for (let i = 0; i < maxIt; i++) {
    const s = gmmE(X, d, gmmM(X, d, states[states.length - 1]));
    states.push(s);
    if (Math.abs(s.logLik - states[states.length - 2].logLik) < tol) break;
  }
  return states;
}

/** A mixture per class, combined with Bayes' rule. */
export function fitGmmClassifier(X: Vec, d: number, y: Vec, K: number, comps: number, seed: number): Classifier & { perClass: GmmState[] } {
  const per: GmmState[] = [];
  const prior = new Float64Array(K);
  for (let c = 0; c < K; c++) {
    const idx: number[] = [];
    for (let i = 0; i < y.length; i++) if (y[i] === c) idx.push(i);
    prior[c] = idx.length / y.length;
    const Z = new Float64Array(idx.length * d);
    idx.forEach((i, r) => Z.set(X.subarray(i * d, (i + 1) * d), r * d));
    per.push(fitGmm(Z, d, Math.min(comps, Math.max(1, idx.length)), seed, 200, 1e-7).at(-1)!);
  }
  return {
    perClass: per, probabilistic: true, complexity: `${K} × ${comps} Gaussians`,
    proba: (Z) => {
      const n = rows(Z, d);
      const out = new Float64Array(n * K);
      per.forEach((s, c) => {
        const k = s.weights.length;
        const lp = gmmLogPdf(Z, d, s);
        for (let i = 0; i < n; i++) {
          let mx = -Infinity;
          for (let j = 0; j < k; j++) mx = Math.max(mx, lp[i * k + j]);
          let z = 0;
          for (let j = 0; j < k; j++) z += Math.exp(lp[i * k + j] - mx);
          out[i * K + c] = Math.log(z) + mx + Math.log(Math.max(prior[c], 1e-300));
        }
      });
      for (let i = 0; i < n; i++) softmaxRow(out, i * K, K, out);
      return out;
    },
  };
}
