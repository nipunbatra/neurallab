import { describe, expect, it } from 'vitest';
import { gmmE, gmmM } from '../src/classical';
import { RNG } from '../src/engine/rng';
import { betaBernoulli, betaCdf, betaLogPdf, betaQuantile, gaussianMean, normalLogPdf } from '../src/prob/conjugate';
import { basisSize, fitBlr, type Basis } from '../src/prob/blr';
import { evidenceSurface, getHyper, gpFit, gpGradient, gpOptimise, hypers, normals, placementScores, sampleGaussian, setHyper, type GpSpec } from '../src/prob/gp';
import { bestMixture, mixtureData, mixtureStart, runEm } from '../src/prob/mixture';
import { TARGETS, densityGrid, makeTarget } from '../src/prob/targets';
import { autocorrelation, effectiveSampleSize, leapfrog, monteCarloError, move, splitRhat } from '../src/prob/mcmc';
import { Vi, covOf, elbo, elboGrad, forwardKl, fromCov, type Gauss2 } from '../src/prob/vi';
import { UncertaintyTask, blrPredict, combine, gapData, gpPredict } from '../src/prob/uncertainty';
import { close, fixture } from './helpers';

describe('conjugate updates', () => {
  const f = fixture('prob-conjugate');
  it('matches scipy.stats.beta', () => {
    for (const c of f.beta) {
      close(c.x.map((x: number) => betaLogPdf(x, c.a, c.b)), c.logpdf, 1e-11);
      close(c.x.map((x: number) => betaCdf(x, c.a, c.b)), c.cdf, 1e-12);
      close([0.025, 0.5, 0.975].map((p) => betaQuantile(p, c.a, c.b)), c.q, 1e-11);
    }
  });
  it('adds counts to the prior and scores the sequence', () => {
    const p = betaBernoulli(2, 3, 7, 4);
    expect([p.a, p.b]).toEqual([9, 7]);
    expect(p.mode).toBeCloseTo(8 / 14, 14);
    // Uniform prior: p(sequence) = h! t! / (n + 1)!
    expect(betaBernoulli(1, 1, 2, 1).logEvidence).toBeCloseTo(Math.log(2 / 24), 12);
  });
  it('Gaussian mean: evidence equals the joint density, and posterior ∝ prior × likelihood', () => {
    const { m0, s0, sigma, y, logEvidence } = f.mean;
    const p = gaussianMean(m0, s0, sigma, y);
    expect(p.logEvidence).toBeCloseTo(logEvidence, 10);
    for (const mu of [-0.3, 0.8, 2]) {
      const joint = normalLogPdf(mu, m0, s0) + y.reduce((s: number, v: number) => s + normalLogPdf(v, mu, sigma), 0);
      expect(joint - p.logEvidence).toBeCloseTo(normalLogPdf(mu, p.mean, p.sd), 9);
    }
  });
});

describe('Bayesian linear regression', () => {
  const f = fixture('prob-blr');
  const bases: Record<string, Basis> = { line: { kind: 'line', size: 1, lo: -4, hi: 4 }, poly: { kind: 'poly', size: 5, lo: -4, hi: 4 }, rbf: { kind: 'rbf', size: 7, width: 0.9, lo: -4, hi: 4 } };
  for (const c of f.cases)
    it(`${c.kind}: weights, predictions and evidence match the joint-Gaussian form`, () => {
      const p = fitBlr(bases[c.kind], f.x, f.y, f.priorSd, f.sigma);
      close(p.mean, c.w, 1e-8);
      const q = p.predict(f.z);
      close(q.mean, c.mean, 1e-8);
      close(q.epistemic, c.var, 1e-8);
      expect(p.logEvidence).toBeCloseTo(c.logEvidence, 8);
    });
  it('samples have the posterior mean and covariance', () => {
    const p = fitBlr(bases.line, f.x, f.y, f.priorSd, f.sigma);
    const r = new RNG(3);
    const S = Array.from({ length: 40000 }, () => p.sample(r));
    const m = [0, 1].map((j) => S.reduce((a, w) => a + w[j], 0) / S.length);
    expect(Math.abs(m[0] - p.mean[0])).toBeLessThan(5 * Math.sqrt(p.cov[0] / S.length));
    const c01 = S.reduce((a, w) => a + (w[0] - m[0]) * (w[1] - m[1]), 0) / S.length;
    expect(Math.abs(c01 - p.cov[1])).toBeLessThan(0.03 * Math.sqrt(p.cov[0] * p.cov[3]));
  });
  it('with no data returns the prior', () => {
    const p = fitBlr(bases.rbf, [], [], 1.4, 0.25);
    expect(p.logEvidence).toBeCloseTo(0, 12);
    expect(p.cov[0]).toBeCloseTo(1.96, 12);
    expect(basisSize(bases.rbf)).toBe(8);
  });
});

describe('Gaussian processes', () => {
  const f = fixture('prob-gp');
  const order: Record<string, string[]> = {
    rbf: ['a.variance', 'a.length', 'noise'], matern32: ['a.variance', 'a.length', 'noise'], matern52: ['a.variance', 'a.length', 'noise'], rq: ['a.variance', 'a.length', 'noise'],
    periodic: ['a.variance', 'a.length', 'a.period', 'noise'], add: ['a.variance', 'a.length', 'b.variance', 'b.length', 'b.period', 'noise'], mul: ['a.variance', 'a.length', 'b.length', 'b.period', 'noise'], linear: ['a.variance', 'noise'],
  };
  for (const c of f.cases)
    it(`${c.name}: predictions, evidence and gradient match scikit-learn`, () => {
      const g = gpFit(c.spec, f.x, 1, f.y);
      const p = g.predict(f.z);
      close(p.mean, c.mean, 1e-7);
      close(p.variance.map((v) => v + c.spec.noise ** 2), c.totalVar, 1e-7);
      expect(g.logMarginal).toBeCloseTo(c.lml, 7);
      const q = gpGradient(c.spec, f.x, 1, f.y);
      // scikit-learn differentiates by log σ², this library by log σ.
      close(order[c.name].map((k) => q.grad[q.keys.indexOf(k)]), c.grad.map((v: number, i: number) => (order[c.name][i] === 'noise' ? 2 * v : v)), 1e-6);
    });
  it('every hyperparameter gradient matches finite differences', () => {
    for (const c of f.cases) {
      const q = gpGradient(c.spec, f.x, 1, f.y);
      const h = 1e-5;
      const num = hypers(c.spec).map(({ key }) => {
        const at = (u: number) => gpFit(setHyper(c.spec, key, getHyper(c.spec, key) * Math.exp(u)), f.x, 1, f.y).logMarginal;
        return (at(h) - at(-h)) / (2 * h);
      });
      close(q.grad, num, 1e-5);
    }
  });
  it('the fit climbs monotonically to the optimum scikit-learn finds', () => {
    const s: GpSpec = { a: { kind: 'rbf', length: 1, variance: 1, period: 2 }, op: 'none', b: { kind: 'rbf', length: 1, variance: 1, period: 2 }, noise: 0.3 };
    const { path } = gpOptimise(s, f.x, 1, f.y);
    for (let i = 1; i < path.length; i++) expect(path[i].value).toBeGreaterThanOrEqual(path[i - 1].value);
    expect(path.at(-1)!.value).toBeCloseTo(f.best, 4);
    const surf = evidenceSurface(s, f.x, 1, f.y, [1, 2], [0.3]);
    expect(surf[0]).toBeCloseTo(path[0].value, 12);
  });
  it('interpolates noiseless data and returns to the prior far away', () => {
    const s: GpSpec = { a: { kind: 'matern52', length: 1, variance: 2, period: 2 }, op: 'none', b: { kind: 'rbf', length: 1, variance: 1, period: 2 }, noise: 1e-4 };
    const p = gpFit(s, [0, 1, 2], 1, [1, -1, 0.5]).predict([1, 60]);
    expect(p.mean[0]).toBeCloseTo(-1, 6);
    expect(p.variance[1]).toBeCloseTo(2, 10);
  });
  it('joint samples have the requested covariance', () => {
    const r = new RNG(1);
    const cov = Float64Array.from([1, 0.8, 0.8, 1]);
    let xy = 0;
    for (let i = 0; i < 20000; i++) { const v = sampleGaussian(new Float64Array(2), cov, normals(r, 2)); xy += (v[0] * v[1]) / 20000; }
    expect(xy).toBeCloseTo(0.8, 1);
  });
  it('greedy placement matches explicit conditional variances for both rules', () => {
    const q = fixture('prob-sensors');
    const part = { kind: 'rbf' as const, length: q.length, variance: q.variance, period: 2 };
    const s: GpSpec = { a: part, op: 'none', b: part, noise: q.noise };
    for (const rule of ['variance', 'mutual'] as const) {
      const placed: number[] = [];
      const got: number[] = [];
      let last = 0;
      for (let k = 0; k < 5; k++) {
        const sc = placementScores(s, placed, q.cand, 2, rule);
        if (rule === 'variance') got.forEach((i) => (sc[i] = -Infinity));
        let b = 0;
        sc.forEach((v, i) => { if (+v.toFixed(10) > +sc[b].toFixed(10)) b = i; });
        got.push(b);
        placed.push(q.cand[2 * b], q.cand[2 * b + 1]);
        last = sc[b];
      }
      expect(got).toEqual(q.rules[rule].order);
      expect(last).toBeCloseTo(q.rules[rule].last, 9);
    }
  });
});

describe('mixtures', () => {
  it('EM never lowers the likelihood, from good, crowded and identical starts', () => {
    const { X } = mixtureData(240, 1, 4);
    for (const kind of ['points', 'crowded', 'identical'] as const) {
      let s = mixtureStart(X, 3, 2, kind);
      for (let i = 0; i < 60; i++) {
        const t = gmmE(X, 2, gmmM(X, 2, s, 0));
        expect(t.logLik).toBeGreaterThanOrEqual(s.logLik - 1e-10);
        s = t;
      }
    }
  });
  it('identical components stay identical forever', () => {
    const { X } = mixtureData(100, 1, 4);
    const s = runEm(X, mixtureStart(X, 3, 2, 'identical'));
    close(s.means.subarray(0, 2), s.means.subarray(2, 4), 1e-9);
  });
  it('BIC and likelihood match scikit-learn', () => {
    const f = fixture('prob-mixture');
    const b = bestMixture(Float64Array.from(f.X), 2, 5, 1);
    expect(b.state.logLik).toBeCloseTo(f.score, 6);
    expect(b.bic).toBeCloseTo(f.bic, 3);
  });
});

describe('targets', () => {
  for (const t of TARGETS) {
    const target = makeTarget({ kind: t.value, shape: t.start });
    it(`${t.value}: normalised, with matching gradient, sampler and moments`, () => {
      const G = 400;
      const D = { x0: -9, x1: 9, y0: -9, y1: 14 };
      const f = densityGrid(target, G, D);
      expect((f.reduce((a, b) => a + b, 0) * (D.x1 - D.x0) * (D.y1 - D.y0)) / (G * G)).toBeCloseTo(1, 4);
      const g = new Float64Array(2);
      target.grad(0.7, -0.9, g);
      const h = 1e-6;
      expect(g[0]).toBeCloseTo((target.logp(0.7 + h, -0.9) - target.logp(0.7 - h, -0.9)) / (2 * h), 5);
      expect(g[1]).toBeCloseTo((target.logp(0.7, -0.9 + h) - target.logp(0.7, -0.9 - h)) / (2 * h), 5);
      const r = new RNG(5);
      const n = 60000;
      const m = [0, 0, 0, 0, 0];
      for (let i = 0; i < n; i++) { const [x, y] = target.sample(r); m[0] += x / n; m[1] += y / n; m[2] += (x * x) / n; m[3] += (x * y) / n; m[4] += (y * y) / n; }
      expect(Math.abs(m[0])).toBeLessThan(0.05);
      expect(Math.abs(m[1])).toBeLessThan(0.05);
      target.cov.forEach((v, i) => expect(Math.abs(m[2 + i] - v)).toBeLessThan(0.05 * Math.max(1, v)));
    });
  }
});

describe('Monte Carlo', () => {
  it('diagnostics match an independent NumPy implementation', () => {
    for (const c of fixture('prob-chains')) {
      expect(effectiveSampleSize(c.chains) / c.ess).toBeCloseTo(1, 8);
      expect(splitRhat(c.chains)).toBeCloseTo(c.rhat, 10);
    }
  });
  it('ESS of an AR(1) chain approaches n(1 − φ)/(1 + φ)', () => {
    const r = new RNG(2);
    const n = 60000;
    const v = new Float64Array(n);
    for (let i = 1; i < n; i++) v[i] = 0.7 * v[i - 1] + r.normal();
    expect(effectiveSampleSize([v]) / ((n * 0.3) / 1.7)).toBeCloseTo(1, 1);
    expect(autocorrelation(v, 3)[2]).toBeCloseTo(0.49, 1);
  });
  it('leapfrog energy error is second order in the step size, and the path is reversible', () => {
    const t = makeTarget({ kind: 'banana', shape: 0.5 });
    const err = (eps: number) => Math.abs(leapfrog(t, [0.4, 0.3], [0.9, -0.5], eps, Math.round(1.6 / eps)).dH);
    const order = Math.log2(err(0.02) / err(0.01));
    expect(order).toBeGreaterThan(1.9);
    expect(order).toBeLessThan(2.1);
    const f = leapfrog(t, [0.4, 0.3], [0.9, -0.5], 0.1, 20);
    const b = leapfrog(t, f.path.at(-1)!, [-f.p[0], -f.p[1]], 0.1, 20);
    close(b.path.at(-1)!, [0.4, 0.3], 1e-10);
  });
  it('all samplers recover the exact moments', () => {
    const run = (kind: 'gaussian' | 'banana', c: Parameters<typeof move>[1], n: number) => {
      const t = makeTarget({ kind, shape: kind === 'gaussian' ? 0.8 : 0.4 });
      const r = new RNG(8);
      let x: [number, number] = [0, 0];
      const m = [0, 0, 0];
      for (let i = 0; i < n; i++) { x = move(t, c, x, r).x; m[0] += (x[0] * x[0]) / n; m[1] += (x[0] * x[1]) / n; m[2] += (x[1] * x[1]) / n; }
      t.cov.forEach((v, i) => expect(Math.abs(m[i] - v)).toBeLessThan(0.1));
    };
    const base = { scale: 1.2, eps: 0.25, steps: 9 };
    run('gaussian', { kind: 'mh', ...base }, 200000);
    run('gaussian', { kind: 'hmc', ...base }, 40000);
    run('gaussian', { kind: 'gibbs', ...base }, 60000);
    run('banana', { kind: 'hmc', ...base }, 40000);
    expect(() => run('banana', { kind: 'gibbs', ...base }, 1)).toThrow(/Gaussian target/);
  });
  it('integration error follows √(p(1 − p)/n)', () => {
    const p = Math.PI / 4;
    const e = monteCarloError((r) => r.uniform(-1, 1) ** 2 + r.uniform(-1, 1) ** 2 < 1, p, [100, 1600], 400, 1);
    for (const q of e) expect(q.rmse / Math.sqrt((p * (1 - p)) / q.n)).toBeCloseTo(1, 0);
    expect(e[0].rmse / e[1].rmse).toBeGreaterThan(3.3);
    expect(e[0].rmse / e[1].rmse).toBeLessThan(4.7);
  });
});

describe('variational inference', () => {
  const eps = normals(new RNG(4), 400);
  it('pathwise gradient equals the derivative of the ELBO with the same draws', () => {
    const t = makeTarget({ kind: 'banana', shape: 0.5 });
    const q: Gauss2 = { m: [0.3, -0.4], a: -0.2, b: 0.35, c: 0.1 };
    const g = elboGrad(t, q, eps, 'full');
    const h = 1e-6;
    const bump = (i: number, d: number): Gauss2 => (i < 2 ? { ...q, m: q.m.map((v, j) => (j === i ? v + d : v)) as [number, number] } : { ...q, [(['a', 'b', 'c'] as const)[i - 2]]: [q.a, q.b, q.c][i - 2] + d });
    for (let i = 0; i < 5; i++) expect(g[i]).toBeCloseTo((elbo(t, bump(i, h), eps) - elbo(t, bump(i, -h), eps)) / (2 * h), 5);
  });
  it('full rank recovers a Gaussian, and mean field finds the known shrunken variance', () => {
    const t = makeTarget({ kind: 'gaussian', shape: 0.9 });
    const fit = (family: 'full' | 'meanfield') => { const v = new Vi(t, { family, lr: 0.02, samples: 64, seed: 1, start: [1, -1], startSd: 0.5 }); v.advance(2500); return v; };
    const full = fit('full');
    covOf(full.q).forEach((v, i) => expect(Math.abs(v - t.cov[i])).toBeLessThan(0.12));
    expect(Math.abs(full.history.at(-1)!)).toBeLessThan(0.03);
    const mf = fit('meanfield');
    // The reverse-KL optimum is 1/Λᵢᵢ = σ²(1 − ρ²), and its KL is −½ log(1 − ρ²).
    expect(covOf(mf.q)[0]).toBeCloseTo(t.cov[0] * (1 - 0.81), 1);
    expect(mf.history.at(-1)!).toBeCloseTo(0.5 * Math.log(1 - 0.81), 1);
  });
  it('the ELBO stays below the log evidence, which is zero', () => {
    const wide = normals(new RNG(6), 40000);
    for (const t of TARGETS) for (const family of ['full', 'meanfield'] as const) {
      const target = makeTarget({ kind: t.value, shape: t.start });
      const v = new Vi(target, { family, lr: 0.05, samples: 16, seed: 2, start: [0.5, 0.5], startSd: 0.7 });
      v.advance(400);
      expect(elbo(target, v.q, wide)).toBeLessThan(0.02);
      expect(elbo(target, forwardKl(target, family), wide)).toBeLessThan(0.02);
    }
    const c = covOf(fromCov([0, 0], [2, 0.7, 1]));
    close(c, [2, 0.7, 1], 1e-12);
  });
});

describe('uncertainty', () => {
  const d = gapData({ n: 60, noise: 0.2, varying: false, gapLo: -1, gapHi: 1.5, seed: 3 });
  it('leaves the gap empty and grows epistemic variance inside it', () => {
    expect(d.x.some((v) => v > -1 && v < 1.5)).toBe(false);
    const grid = Float64Array.from([-2.5, 0.25]);
    for (const p of [gpPredict(d, grid), blrPredict(d, grid)]) {
      expect(p.epistemic[1]).toBeGreaterThan(3 * p.epistemic[0]);
      expect(p.aleatoric[0]).toBe(p.aleatoric[1]);
      expect(Math.sqrt(p.aleatoric[0])).toBeGreaterThan(0.12);
      expect(Math.sqrt(p.aleatoric[0])).toBeLessThan(0.3);
    }
  });
  it('variance decomposition is exact for a mixture of Gaussians', () => {
    const c = combine([[0], [2]], [[1], [3]]);
    expect([c.mean[0], c.aleatoric[0], c.epistemic[0]]).toEqual([1, 2, 1]);
  });
  it('ensemble training is reproducible and lowers the loss', () => {
    const run = () => { const t = new UncertaintyTask(d, { members: 2, hidden: 16, rate: 0.1, epochs: 30, seed: 1 }); const a = t.loss(); while (!t.step()); return { a, b: t.loss(), e: t.ensemble(Float64Array.from([0])), m: t.mcDropout(Float64Array.from([0]), 5, 1) }; };
    const p = run();
    const q = run();
    expect(p.b.ensemble).toBeLessThan(p.a.ensemble);
    expect(p.b.dropout).toBeLessThan(p.a.dropout);
    expect(q.e.mean[0]).toBe(p.e.mean[0]);
    expect(p.m.epistemic[0]).toBeGreaterThan(0);
  });
});
