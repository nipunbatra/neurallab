import { describe, expect, it } from 'vitest';
import { METHODS, complexityCurve, errorOf, evaluateMethod, makeBench } from '../src/classical/catalog';
import { defaultData } from '../src/data/tabular';

describe('method catalogue', () => {
  const bench = makeBench({ ...defaultData, n: 300 });
  const reg = makeBench({ ...defaultData, kind: 'sinusoid', n: 300, dims: 2 });
  const multi = makeBench({ ...defaultData, kind: 'clusters', classes: 4, n: 300 });
  for (const m of METHODS) {
    for (const [name, b] of [['moons', bench], ['sinusoid', reg], ['four classes', multi]] as const) {
      if (!m.tasks.includes(b.prep.ds.task)) continue;
      it(`${m.label} fits ${name}`, () => {
        const f = evaluateMethod(b, m.id, m.id === 'mlp' ? { epochs: 40 } : {}, { G: 24, detail: true });
        expect(f.field.every(Number.isFinite)).toBe(true);
        if (b.prep.ds.task === 'classification') {
          const K = b.prep.ds.classes;
          for (let i = 0; i < 24 * 24; i++) { let s = 0; for (let k = 0; k < K; k++) s += f.field[i * K + k]; expect(s).toBeCloseTo(1, 5); }
          expect(errorOf(f.val)).toBeLessThan(0.25);
        } else expect(errorOf(f.val)).toBeLessThan(1.1);
      });
    }
  }
  it('flexible methods beat a straight line on moons, and support vectors index the original rows', () => {
    const e = (id: 'logistic' | 'svmRbf' | 'knn' | 'gp') => errorOf(evaluateMethod(bench, id, {}, { G: 4 }).val);
    expect(Math.min(e('svmRbf'), e('knn'), e('gp'))).toBeLessThan(e('logistic'));
    const s = evaluateMethod(bench, 'svmRbf', {}, { G: 4, detail: true }).detail.support!;
    expect(s.every((i) => bench.prep.ds.split[i] === 0)).toBe(true);
  });
  it('training error of a tree falls with depth, and the sweep never looks at test rows', () => {
    const c = complexityCurve({ ...defaultData, kind: 'overlap', n: 240 }, 'tree', { leaf: 1 }, 'depth', 3);
    for (let i = 1; i < c.length; i++) expect(c[i].train).toBeLessThanOrEqual(c[i - 1].train + 1e-12);
    expect(c.at(-1)!.val).toBeGreaterThan(c.at(-1)!.train);
  });
  it('linear coefficients are recovered from the fitted function', () => {
    const b = makeBench({ ...defaultData, kind: 'line', n: 200, noise: 0 });
    const w = evaluateMethod(b, 'linear', {}, { detail: true }).detail.weights!;
    expect(w[0].value / b.prep.scaler.scale[0]).toBeCloseTo(0.6, 6);
  });
});
