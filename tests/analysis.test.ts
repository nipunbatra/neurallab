import { describe, expect, it } from 'vitest';
import { atThreshold, intervalCoverage, outcomes, regions, riskCoverage, subgroups, summarize, type Outcome } from '../src/eval/analysis';
import { RNG } from '../src/engine/rng';
import { Session, defaultConfig } from '../src/nn/session';

describe('evaluation breakdowns', () => {
  const s = new Session({ ...defaultConfig, data: { ...defaultConfig.data, noise: 0.4, labelNoise: 0.1, outliers: 0.1 }, train: { ...defaultConfig.train, epochs: 20 } });
  while (!s.done) s.stepEpoch();
  const r = s.report(1);
  const o = outcomes(r, 2);
  const ds = s.info.dataset;
  it('threshold 0.5 reproduces the report', () => {
    const t = atThreshold(r.y, r.P!, 0.5);
    expect(t.accuracy).toBeCloseTo(r.classification!.accuracy, 12);
    expect(t.precision).toBeCloseTo(r.classification!.perClass[1].precision, 12);
    expect(t.recall).toBeCloseTo(r.classification!.perClass[1].recall, 12);
    expect(atThreshold(r.y, r.P!, 0).recall).toBe(1);
    expect(atThreshold(r.y, r.P!, 1.01).tp).toBe(0);
  });
  it('every grouping partitions the split and averages back to the overall error', () => {
    const all = o.reduce((a, q) => a + q.err, 0) / o.length;
    for (const by of ['class', 'origin', 'confidence', 'x0', 'x1']) {
      const g = subgroups(ds, o, by);
      const n = g.reduce((a, b) => a + b.n, 0);
      if (by !== 'origin') expect(n, by).toBe(o.length);
      if (by !== 'origin') expect(g.reduce((a, b) => a + b.n * (b.n ? b.score : 0), 0) / n, by).toBeCloseTo(all, 12);
    }
    const g = regions(ds, o, { x0: -4, x1: 4, y0: -4, y1: 4 }, 5);
    expect(g.count.reduce((a, b) => a + b, 0)).toBe(o.length);
  });
  it('Wilson interval matches a published value', () => {
    // 10 successes in 50 trials: 0.1124 to 0.3304 (Wilson score, 95%).
    const b = summarize('', Array.from({ length: 50 }, (_, i) => ({ row: i, y: 0, pred: 0, conf: 1, err: i < 10 ? 1 : 0 })), true);
    expect(b.lo).toBeCloseTo(0.1124, 4);
    expect(b.hi).toBeCloseTo(0.3304, 4);
  });
  it('risk-coverage ends at the overall error and rewards an ideal ranking', () => {
    const c = riskCoverage(o, (q) => q.conf);
    expect(c.risk.at(-1)).toBeCloseTo(1 - r.classification!.accuracy, 12);
    const ideal = riskCoverage(o, (q) => -q.err);
    expect(ideal.area).toBeLessThanOrEqual(c.area);
  });
  it('interval coverage is close to nominal for a correct Gaussian', () => {
    const g = new RNG(2);
    const sd = Float64Array.from({ length: 20000 }, () => g.uniform(0.1, 2));
    const y = sd.map((v) => g.normal(0, v));
    const k = intervalCoverage(y, new Float64Array(20000), sd);
    k.nominal.forEach((p, i) => expect(Math.abs(k.actual[i] - p)).toBeLessThan(0.012));
  });
  it('regression outcomes carry the absolute residual', () => {
    const q: Outcome[] = outcomes({ split: 1, idx: Int32Array.of(4), y: Float64Array.of(1), pred: Float64Array.of(3) }, 0);
    expect(q[0].err).toBe(2);
  });
});
