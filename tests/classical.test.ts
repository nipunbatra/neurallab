import { describe, expect, it } from 'vitest';
import * as C from '../src/classical';
import { classificationReport, prCurve, regressionReport, rocCurve } from '../src/engine/metrics';
import { cholesky, eigSym, svd } from '../src/engine/linalg';
import { close, fixture } from './helpers';

const f = fixture('classical');
const X = Float64Array.from(f.X.data);
const y = Float64Array.from(f.y);
const Q = Float64Array.from(f.Q.data);
const x1 = Float64Array.from(f.x1.data);
const y1 = Float64Array.from(f.y1);
const q1 = Float64Array.from(f.q1.data);
const keep = Array.from(y).flatMap((v, i) => (v < 2 ? [i] : []));
const Xb = Float64Array.from(keep.flatMap((i) => [X[2 * i], X[2 * i + 1]]));
const yb = Float64Array.from(keep.map((i) => y[i]));

describe('classical methods against scikit-learn', () => {
  it('polynomial least squares (numpy.polyfit)', () => close(C.fitPolynomialRegression(x1, 1, y1, 5).predict(q1), f.poly, 1e-8));
  it('logistic regression, two and three classes', () => {
    close(C.fitLogistic(Xb, 2, yb, 2, 1, 1e-2).proba(Q), f.logisticBinary.data, 1e-6);
    close(C.fitLogistic(X, 2, y, 3, 1, 1e-2).proba(Q), f.logisticMulti.data, 1e-6);
  });
  it('Gaussian naive Bayes', () => close(C.fitGaussianNB(X, 2, y, 3).proba(Q), f.gnb.data, 1e-9));
  it('k-nearest neighbours', () => close(C.fitKnnClassifier(X, 2, y, 3, 5).proba(Q), f.knn.data, 1e-12));
  it('decision trees', () => {
    const t = C.growTree(X, 2, y, 3, { maxDepth: 3, minLeaf: 1 });
    expect(C.countLeaves(t)).toBe(f.tree.leaves);
    close(C.treesClassifier([t], 2, 3).proba(Q), f.tree.p.data, 1e-12);
    const r = C.growTree(x1, 1, y1, 0, { maxDepth: 3, minLeaf: 1 });
    close(C.treesRegressor([r], 1).predict(q1), f.treeReg, 1e-12);
  });
  it('support vector machines: decision values and support counts', () => {
    const lin = C.fitBinarySvm(Xb, 2, yb.map((v) => (v ? 1 : -1)), 1.5, { kind: 'linear', length: 1, variance: 1 }, 1e-9);
    close(lin.decision(Q), f.svmLinear.f, 1e-5);
    expect(lin.support.length).toBe(f.svmLinear.nsv);
    const rbf = C.fitBinarySvm(Xb, 2, yb.map((v) => (v ? 1 : -1)), 1.5, { kind: 'rbf', length: 1, variance: 1 }, 1e-9);
    close(rbf.decision(Q), f.svmRbf.f, 1e-5);
    expect(rbf.support.length).toBe(f.svmRbf.nsv);
  });
  it('kernel ridge regression', () => close(C.fitKernelRidge(x1, 1, y1, { kind: 'rbf', length: 0.8, variance: 1 }, 0.1).predict(q1), f.kernelRidge, 1e-9));
  it('Gaussian process regression: mean, deviation, marginal likelihood', () => {
    for (const [name, kind] of [['gpRbf', 'rbf'], ['gpMatern', 'matern52']] as const) {
      const g = C.fitGP(x1, 1, y1, { kind, length: 0.9, variance: 1.7 }, 0.2);
      close(g.predict(q1), f[name].mean, 1e-8);
      close(g.std(q1).total, f[name].sd, 1e-7);
      close([g.logMarginal], [f[name].lml], 1e-9);
      const p = g.posterior(q1);
      close(Float64Array.from(q1, (_, i) => Math.sqrt(p.cov[i * 17 + i] + 0.04)), f[name].sd, 1e-7);
    }
  });
  it('Gaussian process classification: Laplace evidence and class probabilities', () => {
    const g = C.fitGpClassifier(Xb, 2, yb, { kind: 'rbf', length: 1.1, variance: 2 });
    close([g.logMarginal], [f.gpc.lml], 1e-6);
    // Different approximations of the same integral (MacKay here, Williams–Barber there).
    close(g.proba(Q).filter((_, i) => i % 2 === 1), f.gpc.p, 0.02);
  });
  it('PCA', () => {
    const p = C.pca(X, 2);
    close(p.variance, f.pca.var, 1e-10);
    close(p.ratio, f.pca.ratio, 1e-10);
    close([p.components[0], p.components[2]].map(Math.abs), f.pca.comp.data.slice(0, 2), 1e-10);
  });
  it('linear discriminant analysis', () => close(C.fitFisher(X, 2, y, 3).proba(Q), f.lda.data, 1e-9));
  it('Fisher direction beats every other direction on the separation criterion', () => {
    const m = C.fitFisher(Xb, 2, yb, 2);
    const J = (w: number[]) => {
      const p = [[], []] as number[][];
      for (let i = 0; i < yb.length; i++) p[yb[i]].push(Xb[2 * i] * w[0] + Xb[2 * i + 1] * w[1]);
      const mu = p.map((a) => a.reduce((s, v) => s + v, 0) / a.length);
      const g = (mu[0] * p[0].length + mu[1] * p[1].length) / yb.length;
      const within = p.reduce((s, a, k) => s + a.reduce((t, v) => t + (v - mu[k]) ** 2, 0), 0);
      return p.reduce((s, a, k) => s + a.length * (mu[k] - g) ** 2, 0) / within;
    };
    const best = J([...m.direction]);
    expect(best).toBeCloseTo(m.separation, 8);
    for (let a = 0; a < Math.PI; a += 0.01) expect(J([Math.cos(a), Math.sin(a)])).toBeLessThanOrEqual(best + 1e-12);
  });
  it('EM never lowers the likelihood and reaches the reference optimum', () => {
    const runs = [1, 2, 3, 4, 5].map((s) => C.fitGmm(X, 2, 3, s, 2000, 1e-13));
    for (const r of runs) for (let i = 1; i < r.length; i++) expect(r[i].logLik).toBeGreaterThanOrEqual(r[i - 1].logLik - 1e-6);
    const ll = Math.max(...runs.map((r) => r.at(-1)!.logLik));
    expect(ll).toBeGreaterThanOrEqual(f.gmm.ll - 1e-4);
  });
  it('k-means: inertia never rises and the best of several starts matches', () => {
    const runs = Array.from({ length: 12 }, (_, s) => C.kmeans(X, 2, 3, s));
    for (const r of runs) for (let i = 1; i < r.length; i++) expect(r[i].inertia).toBeLessThanOrEqual(r[i - 1].inertia + 1e-9);
    expect(Math.min(...runs.map((r) => r.at(-1)!.inertia))).toBeCloseTo(f.kmeans, 6);
  });
  it('a random forest is the average of its trees and repeats for a seed', () => {
    const o = { maxDepth: 5, minLeaf: 1, trees: 7, seed: 4 };
    const p = C.treesClassifier(C.growForest(X, 2, y, 3, o), 2, 3).proba(Q);
    close(p, C.treesClassifier(C.growForest(X, 2, y, 3, o), 2, 3).proba(Q), 1e-15);
    const each = C.growForest(X, 2, y, 3, o).map((t) => C.treesClassifier([t], 2, 3).proba(Q));
    close(p, p.map((_, i) => each.reduce((s, e) => s + e[i] / 7, 0)), 1e-12);
  });
});

describe('metrics against scikit-learn', () => {
  const m = f.metrics;
  it('classification report', () => {
    const r = classificationReport(m.y, m.P.data, 3);
    close([r.accuracy, r.balancedAccuracy, r.nll], [m.acc, m.bal, m.nll], 1e-10);
    close(r.perClass.map((c) => c.precision), m.prec, 1e-12);
    close(r.perClass.map((c) => c.recall), m.rec, 1e-12);
    close(r.perClass.map((c) => c.f1), m.f1, 1e-12);
    expect(r.confusion).toEqual(m.cm);
  });
  it('ROC area and average precision, ties included', () => {
    close([rocCurve(m.y, m.P.data, 3, 1).auc, prCurve(m.y, m.P.data, 3, 1).auc], [m.auc1, m.ap1], 1e-12);
  });
  it('regression report', () => {
    const r = regressionReport(y1, y1.map((v) => v * 0.8 + 0.1));
    close([r.r2, r.mae, r.rmse], [m.r2, m.mae, m.rmse], 1e-12);
  });
});

describe('linear algebra', () => {
  const A = Float64Array.from(f.svd.A.data);
  it('singular values match LAPACK and the factors rebuild the matrix', () => {
    for (const [n, k, M] of [[7, 4, A], [4, 7, Float64Array.from({ length: 28 }, (_, i) => A[(i % 7) * 4 + Math.floor(i / 7)])]] as const) {
      const s = svd(M, n, k);
      close(s.S, f.svd.S, 1e-10);
      const R = new Float64Array(28);
      for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) for (let r = 0; r < s.r; r++) R[i * k + j] += s.U[i * s.r + r] * s.S[r] * s.V[j * s.r + r];
      close(R, M, 1e-10);
    }
  });
  it('Cholesky and symmetric eigenvectors rebuild their input', () => {
    const G = Float64Array.of(4, 1, 0.5, 1, 3, -0.2, 0.5, -0.2, 2);
    const { L } = cholesky(G, 3);
    const e = eigSym(G, 3);
    const a = new Float64Array(9);
    const b = new Float64Array(9);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) {
      a[i * 3 + j] += L[i * 3 + k] * L[j * 3 + k];
      b[i * 3 + j] += e.vectors[i * 3 + k] * e.values[k] * e.vectors[j * 3 + k];
    }
    close(a, G, 1e-12);
    close(b, G, 1e-12);
  });
});
