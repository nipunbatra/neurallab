import { describe, expect, it } from 'vitest';
import { SURFACES, compile, curvature, runPath, stepsTo } from '../src/optim/surface';
import { computeSlice, filterNormalize, leading, trainPath } from '../src/optim/landscape';
import { defaultOptimizer, type OptimizerKind } from '../src/nn/optim';
import { defaultConfig, Session } from '../src/nn/session';

const kinds: OptimizerKind[] = ['sgd', 'momentum', 'nesterov', 'rmsprop', 'adam', 'adamw'];

describe('surfaces', () => {
  for (const s of SURFACES) {
    it(`${s.label}: listed minima are stationary and have the listed value`, () => {
      const f = compile(s.expr);
      for (const [x, y] of s.minima) {
        const g = f.grad(x, y);
        expect(Math.hypot(...g)).toBeLessThan(2e-3);
        expect(f.f(x, y)).toBeCloseTo(s.fmin, 6);
        expect(curvature(f, x, y).eig[1]).toBeGreaterThan(0);
      }
    });
    it(`${s.label}: default learning rates improve the objective for every optimizer`, () => {
      const f = compile(s.expr);
      for (const kind of kinds) {
        const p = runPath(f, { optimizer: { ...defaultOptimizer, kind, lr: s.lr[kind]! }, schedule: 'constant', steps: 300, start: s.start, noise: 0, seed: 1, clip: 0 });
        expect(p.diverged, kind).toBe(false);
        expect(p.f.at(-1)!, kind).toBeLessThan(p.f[0]);
      }
    });
  }
  it('gradient descent on a quadratic diverges above 2/L and converges below it', () => {
    const f = compile('(x^2 + 30*y^2)/2');
    const L = curvature(f, 1, 1).eig[0];
    expect(L).toBeCloseTo(30, 5);
    const go = (lr: number) => runPath(f, { optimizer: { ...defaultOptimizer, kind: 'sgd', lr }, schedule: 'constant', steps: 400, start: [1, 1], noise: 0, seed: 1, clip: 0 });
    expect(go(1.9 / L).f.at(-1)!).toBeLessThan(1e-6);
    const bad = go(2.1 / L);
    expect(bad.diverged || bad.f.at(-1)! > bad.f[0]).toBe(true);
    // x contracts by exactly (1 − lr) each step.
    expect(go(0.05).x[10]).toBeCloseTo(0.95 ** 10, 12);
  });
  it('stepsTo needs the value to stay below the target', () => {
    const p = { f: Float64Array.from([5, 1, 3, 1, 0.5]), diverged: false } as never;
    expect(stepsTo(p, 1)).toBe(3);
  });
  it('rejects unknown names', () => { expect(() => compile('x + z')).toThrow(/only x and y/); });
});

describe('network loss slices', () => {
  const cfg = { ...defaultConfig, data: { ...defaultConfig.data, n: 120 }, train: { ...defaultConfig.train, epochs: 25 } };
  const opt = { ...defaultOptimizer, lr: 0.02 };
  it('the origin is the trained network, and the path ends there', () => {
    for (const directions of ['trajectory', 'random', 'randomFilter', 'endpoints'] as const) {
      const s = computeSlice({ config: cfg, optimizers: [opt, { ...opt, kind: 'sgd', lr: 0.2 }], epochs: 25, directions, grid: 7, seed: 1, radius: 1 });
      expect(s.centreLoss).toBeCloseTo(s.paths[0].loss.at(-1)!, 10);
      expect(Math.abs(s.paths[0].a.at(-1)!) + Math.abs(s.paths[0].b.at(-1)!)).toBeLessThan(1e-9);
      expect(s.loss.every(Number.isFinite)).toBe(true);
      expect(s.paths[0].inPlane).toBeLessThanOrEqual(1 + 1e-9);
      if (directions === 'trajectory') { expect(Math.abs(s.cosine)).toBeLessThan(1e-8); expect(s.norms[0]).toBeCloseTo(1, 10); expect(s.explained![0] + s.explained![1]).toBeGreaterThan(0.7); }
      if (directions === 'endpoints') { expect(s.paths[0].a[0]).toBeCloseTo(1, 9); expect(Math.abs(s.cosine)).toBeLessThan(1e-9); }
    }
  });
  it('agrees with the path for networks with batch normalization too', () => {
    const bn = { ...cfg, net: { ...cfg.net, norm: 'batch' as const } };
    for (const directions of ['trajectory', 'endpoints'] as const) {
      const s = computeSlice({ config: bn, optimizers: [opt], epochs: 25, directions, grid: 9, seed: 1, radius: 1 });
      expect(s.centreLoss).toBeCloseTo(s.paths[0].loss.at(-1)!, 10);
      expect(s.description).toMatch(/measured again/);
      // The recalibrated loss is close to the one training reported with its running averages.
      const t = trainPath(bn, opt, 25);
      expect(Math.abs(s.centreLoss - t.loss.at(-1)!)).toBeLessThan(0.05);
    }
  });
  it('all optimizers start from identical weights', () => {
    const [a, b] = [trainPath(cfg, opt, 3), trainPath(cfg, { ...opt, kind: 'rmsprop' }, 3)];
    expect([...a.points[0]]).toEqual([...b.points[0]]);
    expect([...a.points.at(-1)!]).not.toEqual([...b.points.at(-1)!]);
  });
  it('filter normalization matches the norm of each unit', () => {
    const m = new Session(cfg).trainer.model;
    const d = filterNormalize(m.flatten().map((_, i) => Math.sin(i + 1)), m);
    const W = [...m.params.values()][0];
    const units = W.tensor.shape[1];
    for (let u = 0; u < units; u++) {
      let a = 0, b = 0;
      for (let i = u; i < W.tensor.size; i += units) { a += d[i] ** 2; b += W.tensor.data[i] ** 2; }
      expect(a).toBeCloseTo(b, 10);
    }
  });
  it('leading directions recover a planted plane', () => {
    const P = Array.from({ length: 12 }, (_, i) => Float64Array.from([3 * Math.cos(i), Math.sin(i), 0, 0]));
    const L = leading(P);
    expect(L.ratio[0] + L.ratio[1]).toBeCloseTo(1, 10);
    expect(Math.abs(L.d[0][2]) + Math.abs(L.d[1][3])).toBeLessThan(1e-9);
  });
});
