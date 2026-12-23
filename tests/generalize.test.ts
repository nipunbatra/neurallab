import { describe, expect, it } from 'vitest';
import { RNG } from '../src/engine/rng';
import { cholesky, gram, matTVec } from '../src/engine/linalg';
import { cholSolve } from '../src/engine/linalg';
import { biasVariance, doubleDescent, leastSquares, legendre, shiftCurve } from '../src/generalize/jobs';
import { defaultConfig, Session } from '../src/nn/session';

describe('least squares', () => {
  const r = new RNG(4);
  const mk = (n: number, p: number) => ({ A: Float64Array.from({ length: n * p }, () => r.normal()), y: Float64Array.from({ length: n }, () => r.normal()) });
  it('matches the normal equations when overdetermined, with and without ridge', () => {
    const { A, y } = mk(20, 6);
    for (const l of [0, 0.7]) {
      const w = leastSquares(A, 20, 6, y, l);
      // Every coefficient is penalized here, so the reference is (AᵀA + λI)⁻¹Aᵀy in full.
      const G = gram(A, 20, 6);
      for (let j = 0; j < 6; j++) G[j * 6 + j] += l;
      cholSolve(cholesky(G, 6).L, 6, matTVec(A, 20, 6, y)).forEach((v, j) => expect(w[j]).toBeCloseTo(v, 8));
    }
  });
  it('interpolates with the smallest norm when underdetermined', () => {
    const { A, y } = mk(8, 20);
    const w = leastSquares(A, 8, 20, y);
    for (let i = 0; i < 8; i++) { let s = 0; for (let j = 0; j < 20; j++) s += A[i * 20 + j] * w[j]; expect(s).toBeCloseTo(y[i], 9); }
    // Any other interpolator is w plus a null-space vector, and w is orthogonal to the null space.
    const z = Float64Array.from({ length: 20 }, () => r.normal());
    const Az = Float64Array.from({ length: 8 }, (_, i) => { let s = 0; for (let j = 0; j < 20; j++) s += A[i * 20 + j] * z[j]; return s; });
    const back = leastSquares(A, 8, 20, Az);
    let d = 0;
    for (let j = 0; j < 20; j++) d += w[j] * (z[j] - back[j]);
    expect(d).toBeCloseTo(0, 9);
  });
  it('Legendre recurrence', () => {
    const o = new Float64Array(5);
    legendre(0.3, 4, o, 0);
    expect(o[2]).toBeCloseTo((3 * 0.09 - 1) / 2, 12);
    expect(o[4]).toBeCloseTo((35 * 0.3 ** 4 - 30 * 0.09 + 3) / 8, 12);
  });
});

describe('bias and variance', () => {
  for (const family of ['poly', 'tree', 'knn'] as const)
    it(`${family}: bias, variance and noise add up to the error on fresh noisy answers`, () => {
      const b = biasVariance({ truth: 'sinusoid', family, n: 40, noise: 0.4, repeats: 60, seed: 1, lambda: 0 });
      b.complexity.forEach((_, k) => expect((b.bias2[k] + b.variance[k] + b.noise2) / b.expected[k] - 1).toBeLessThan(0.03));
      // Measured on its own draws, not computed from the parts.
      expect(b.expected[0]).not.toBeCloseTo(b.bias2[0] + b.variance[0] + b.noise2, 9);
      const last = b.complexity.length - 1;
      expect(b.bias2[0]).toBeGreaterThan(10 * Math.min(...b.bias2));
      expect(b.variance[last]).toBeGreaterThan(b.variance[0]);
      expect(b.train[last]).toBeLessThan(b.train[0]);
    });
  it('a constant model has variance close to Var(y)/n', () => {
    const b = biasVariance({ truth: 'line', family: 'poly', n: 50, noise: 0.5, repeats: 400, seed: 3, lambda: 0 });
    const vy = 0.36 * 3 + 0.25; // Var(0.6x) for x uniform on [−3, 3], plus the noise
    expect(b.variance[0] / (vy / 50)).toBeGreaterThan(0.8);
    expect(b.variance[0] / (vy / 50)).toBeLessThan(1.2);
  });
});

describe('double descent', () => {
  const run = (lambda: number, features: 'relu' | 'fourier' | 'subset') => {
    const counts = [10, 30, 40, 50, 100, 400];
    const all = [1, 2, 3, 4, 5, 6].map((seed) => doubleDescent({ features, n: 40, d: 12, noise: 0.4, lambda, counts, seed }));
    const med = (k: number) => all.map((o) => o.test[k]).sort((a, b) => a - b)[3];
    return { t: counts.map((_, k) => med(k)), all };
  };
  for (const f of ['relu', 'fourier', 'subset'] as const)
    it(`${f}: test error peaks at p = n without ridge and the peak shrinks with it`, () => {
      const a = run(0, f);
      expect(a.t[2]).toBeGreaterThan(3 * a.t[0]);
      expect(a.t[2]).toBeGreaterThan(3 * a.t[5]);
      for (const o of a.all) for (const k of [4, 5]) expect(o.train[k]).toBeLessThan(1e-12);
      const b = run(1, f);
      expect(b.t[2]).toBeLessThan(a.t[2] / 3);
    });
});

describe('shift', () => {
  const cfg = { ...defaultConfig, train: { ...defaultConfig.train, epochs: 60 } };
  it('no shift reproduces the ordinary test score, and a large shift lowers it', () => {
    const o = shiftCurve({ config: cfg, shift: 'rotate', amounts: [0, 0.5, 1] });
    const s = new Session(cfg);
    while (!s.done) s.stepEpoch();
    expect(o.metric[0]).toBeCloseTo(s.evaluate(2).metric, 12);
    expect(o.loss[0]).toBeCloseTo(s.evaluate(2).loss, 12);
    expect(o.metric[2]).toBeLessThan(o.metric[0] - 0.05);
  });
});

describe('augmentation', () => {
  it('changes training, keeps evaluation clean, and is reproducible', () => {
    const run = (augment?: number) => { const s = new Session({ ...defaultConfig, train: { ...defaultConfig.train, epochs: 3, augment } }); while (!s.done) s.stepEpoch(); return s.history.map((h) => h.train); };
    expect(run(0.3)).toEqual(run(0.3));
    expect(run(0)).toEqual(run(undefined));
    expect(run(0.3).at(-1)).not.toBe(run(0).at(-1));
    expect(run(0.3)[0]).toBe(run(0)[0]);
  });
});
