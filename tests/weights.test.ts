import { describe, expect, it } from 'vitest';
import { RNG } from '../src/engine/rng';
import { Tensor, noGrad, numericalGradient } from '../src/engine/tensor';
import { buildMlp } from '../src/nn/layers';
import { Model, type ModelState } from '../src/nn/model';
import { Session, defaultConfig, type LabConfig } from '../src/nn/session';
import { lossTensor } from '../src/nn/trainer';
import { AdaptTask, LoraModel, shiftRaw } from '../src/weights/adapt';
import { align, distance, hungarian, permute, unitGroups } from '../src/weights/align';
import { average, barrier, combineStates, compatibility, compress, interpolate, lowRank, mapState, perturb, prune, quantize, randomDirection, spectrum, taskArithmetic, weightKeys, type Described } from '../src/weights/ops';
import { PlanTask, type PlanConfig } from '../src/weights/plans';
import { close, fixture, maxError } from './helpers';

const X = new Tensor(Float64Array.from({ length: 60 }, ((r) => () => r.normal())(new RNG(1))), [20, 3]);
const net = (o: Partial<Parameters<typeof buildMlp>[0]> = {}) => buildMlp({ inputDim: 3, hidden: [8, 8, 5], outputDim: 2, activation: 'relu', ...o });
const out = (g: ReturnType<typeof net>, s: ModelState) => noGrad(() => Model.fromState(g, s).forward(X)).data;
const jitterBuffers = (s: ModelState) => { for (const [k, b] of Object.entries(s.buffers)) b.forEach((_, i) => (b[i] = k.endsWith('var') ? 0.5 + i / 7 : i / 5)); return s; };

describe('assignment', () => {
  it('matches brute force on every small random problem', () => {
    const r = new RNG(3);
    const perms = (n: number): number[][] => (n === 0 ? [[]] : perms(n - 1).flatMap((p) => Array.from({ length: n }, (_, i) => [...p.slice(0, i), n - 1, ...p.slice(i)])));
    for (let n = 1; n <= 6; n++) {
      const all = perms(n);
      for (let t = 0; t < 12; t++) {
        const C = Float64Array.from({ length: n * n }, () => r.normal());
        const best = Math.min(...all.map((p) => p.reduce((s, j, i) => s + C[i * n + j], 0)));
        const p = hungarian(C, n);
        expect(new Set(p).size).toBe(n);
        expect(p.reduce((s, j, i) => s + C[i * n + j], 0)).toBeCloseTo(best, 12);
      }
    }
  });
  it('matches scipy.optimize.linear_sum_assignment', () => {
    for (const c of fixture('weights-assignment')) expect(hungarian(c.cost, c.n).reduce((s, j, i) => s + c.cost[i * c.n + j], 0)).toBeCloseTo(c.best, 10);
  });
});

describe('permutation symmetry', () => {
  const variants = { plain: {}, batch: { norm: 'batch' as const }, layer: { norm: 'layer' as const }, residual: { residual: true }, tanh: { activation: 'tanh' as const } };
  for (const [name, o] of Object.entries(variants))
    it(`${name}: reordering hidden units leaves every output unchanged`, () => {
      const g = net(o);
      const s = jitterBuffers(new Model(g, 2).getState());
      const r = new RNG(5);
      let q = s;
      const groups = unitGroups(g)!;
      expect(groups.length).toBe(name === 'residual' ? 2 : 3);
      for (const u of groups) q = permute(q, u, r.permutation(u.size), name === 'tanh' ? Array.from({ length: u.size }, () => (r.next() < 0.5 ? -1 : 1)) : undefined);
      expect(distance(s, q)).toBeGreaterThan(0.5);
      close(out(g, q), out(g, s), 1e-12);
    });
  it('alignment undoes a random shuffle exactly', () => {
    for (const act of ['relu', 'tanh'] as const) {
      const g = net({ activation: act });
      const s = new Model(g, 2).getState();
      const r = new RNG(6);
      let q = s;
      for (const u of unitGroups(g)!) q = permute(q, u, r.permutation(u.size), act === 'tanh' ? Array.from({ length: u.size }, () => (r.next() < 0.5 ? -1 : 1)) : undefined);
      const a = align(g, s, q, act === 'tanh')!;
      expect(a.distBefore).toBeGreaterThan(1);
      expect(a.distAfter).toBeLessThan(1e-12);
    }
  });
  it('alignment of unrelated networks never increases the distance and keeps the function', () => {
    const g = net();
    const a = new Model(g, 2).getState();
    const b = new Model(g, 9).getState();
    const q = align(g, a, b)!;
    expect(q.distAfter).toBeLessThan(q.distBefore);
    close(out(g, q.state), out(g, b), 1e-12);
    // The reported permutation reproduces the aligned state from the original.
    let again = b;
    unitGroups(g)!.forEach((u, i) => (again = permute(again, u, q.perms[i].perm, q.perms[i].sign)));
    expect(distance(again, q.state)).toBe(0);
  });
});

describe('merging', () => {
  const g = net();
  const a = new Model(g, 1).getState();
  const b = new Model(g, 2).getState();
  const flat = (s: ModelState) => Object.values(s.params).flatMap((p) => p.data);
  it('interpolation returns its endpoints exactly', () => {
    expect(flat(interpolate(a, b, 0))).toEqual(flat(a));
    expect(flat(interpolate(a, b, 1))).toEqual(flat(b));
    close(flat(interpolate(a, b, 0.5)), flat(average([a, b])), 1e-15);
  });
  it('task arithmetic with one task and scale one returns that model', () => {
    close(flat(taskArithmetic(a, [b], [1])), flat(b), 1e-14);
    close(flat(taskArithmetic(a, [b, b], [0.5, 0.5])), flat(b), 1e-14);
    expect(flat(taskArithmetic(a, [b], [0]))).toEqual(flat(a));
  });
  it('barrier is zero on a straight path and measures the bump otherwise', () => {
    expect(barrier([0, 0.5, 1], [1, 2, 3]).height).toBe(0);
    expect(barrier([0, 0.5, 1], [1, 4, 3])).toEqual({ height: 2, at: 0.5 });
  });
  it('explains each incompatibility', () => {
    const d = (o: Partial<Described>): Described => ({ name: 'A', graph: g, state: a, inputs: ['x₁', 'x₂', 'x₃'], scaler: { kind: 'standard', shift: [0, 0, 0], scale: [1, 1, 1] }, classes: 2, task: 'classification', data: 'Moons', ...o });
    expect(compatibility(d({}), d({ name: 'B', state: b }))).toEqual([]);
    const wide = net({ hidden: [8, 9, 5] });
    const issues = compatibility(d({}), d({ name: 'B', graph: wide, state: new Model(wide, 1).getState() }));
    expect(issues.filter((i) => i.level === 'block').map((i) => i.text).join(' ')).toMatch(/h2\/W is 8×8 in A and 8×9 in B/);
    const t = net({ activation: 'tanh' });
    expect(compatibility(d({}), d({ graph: t }))[0].text).toMatch(/activation/);
    expect(compatibility(d({}), d({ inputs: ['x₁', 'x₂', 'x₁²'] }))[0].level).toBe('block');
    expect(compatibility(d({}), d({ scaler: { kind: 'standard', shift: [0.1, 0, 0], scale: [1, 1, 1] } }))[0].level).toBe('warn');
    expect(compatibility(d({}), d({ classes: 3 }))[0].text).toMatch(/2 classes and A between 3/);
    const short = net({ hidden: [8, 8] });
    expect(compatibility(d({}), d({ graph: short, state: new Model(short, 1).getState() }))[0].text).toMatch(/h3\/W/);
  });
});

describe('perturbation and compression', () => {
  const g = net();
  const s = new Model(g, 4).getState();
  it('filter-normalised directions match each unit’s own norm', () => {
    const d = randomDirection(s, new RNG(1), true);
    const nrm = (p: { data: number[]; shape: number[] }, u: number) => Math.sqrt(p.data.reduce((t, v, i) => t + (i % p.shape[1] === u ? v * v : 0), 0));
    for (const k of weightKeys(s)) for (let u = 0; u < s.params[k].shape[1]; u++) expect(nrm(d.params[k], u)).toBeCloseTo(nrm(s.params[k], u), 12);
    expect(distance(perturb(s, randomDirection(s, new RNG(1), false), 0.5), s)).toBeCloseTo(0.5 * Math.sqrt(Object.values(s.params).reduce((t, p) => t + p.data.reduce((q, v) => q + v * v, 0), 0)), 10);
  });
  it('pruning removes exactly the requested share, smallest first', () => {
    for (const scope of ['global', 'layer'] as const) for (const share of [0, 0.3, 0.75, 1]) {
      const p = prune(s, share, scope);
      const want = scope === 'global' ? Math.round(share * p.total) : p.perLayer.reduce((t, l) => t + Math.round(share * l.total), 0);
      expect(p.zeros).toBe(want);
    }
    const p = prune(s, 0.5, 'global');
    const kept = weightKeys(s).flatMap((k) => p.state.params[k].data.filter((v) => v !== 0).map(Math.abs));
    const lost = weightKeys(s).flatMap((k) => s.params[k].data.filter((_, i) => p.state.params[k].data[i] === 0).map(Math.abs));
    expect(Math.min(...kept)).toBeGreaterThanOrEqual(Math.max(...lost));
    expect(p.state.params['h1/b'].data).toEqual(s.params['h1/b'].data);
  });
  it('quantization error is at most half a step and the size estimate counts bits', () => {
    for (const bits of [2, 4, 8]) for (const scope of ['tensor', 'channel'] as const) {
      const q = quantize(s, bits, scope);
      expect(q.maxError).toBeLessThanOrEqual(q.maxStep / 2 + 1e-15);
      for (const k of weightKeys(s)) if (scope === 'tensor') expect(new Set(q.state.params[k].data).size).toBeLessThanOrEqual(2 ** bits - 1);
    }
    const n = weightKeys(s).map((k) => s.params[k].data.length);
    expect(quantize(s, 4, 'tensor').bytes).toBe(n.reduce((t, v) => t + Math.ceil(v / 2) + 4, 0) + 4 * (8 + 8 + 5 + 2));
    expect(quantize(s, 8, 'channel').maxStep).toBeLessThanOrEqual(quantize(s, 8, 'tensor').maxStep);
  });
  it('low-rank error equals the discarded singular values', () => {
    const r = new RNG(7);
    const W = Float64Array.from({ length: 9 * 6 }, () => r.normal());
    for (let k = 0; k <= 6; k++) {
      const q = lowRank(W, 9, 6, k);
      expect(q.error).toBeCloseTo(Math.sqrt(q.S.slice(k).reduce((t, v) => t + v * v, 0)), 10);
    }
    expect(maxError(compress(s, 99).state.params['h2/W'].data, s.params['h2/W'].data)).toBeLessThan(1e-12);
    const id = spectrum('I', { shape: [4, 4], data: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] });
    expect([id.effectiveRank, id.stableRank].map((v) => +v.toFixed(10))).toEqual([4, 4]);
  });
  it('combineStates and mapState never alter their inputs', () => {
    const before = JSON.stringify(s);
    combineStates([s, s], [0.5, 0.5]); mapState(s, (d) => d.fill(0)); prune(s, 0.9, 'global'); quantize(s, 2, 'tensor');
    expect(JSON.stringify(s)).toBe(before);
  });
});

describe('training plans', () => {
  const config: LabConfig = { ...defaultConfig, data: { ...defaultConfig.data, n: 120 }, train: { ...defaultConfig.train, epochs: 20 } };
  const run = (plan: PlanConfig['plan'], count = 3) => { const t = new PlanTask({ config, plan, count, shared: 0.25 }); while (!t.step()); return t.models; };
  it('seeds reproduce ordinary sessions exactly', () => {
    const m = run('seeds')[1];
    const s = new Session(m.config);
    while (!s.done) s.stepEpoch();
    expect(distance(m.state, s.trainer.model.getState())).toBe(0);
  });
  it('branches start together and drift apart; snapshots end at the last epoch', () => {
    const [base, x, y] = run('branch');
    expect(base.epoch).toBe(5);
    expect(distance(x.state, y.state)).toBeGreaterThan(1e-3);
    expect(run('halves').map((m) => m.name)).toEqual(['Base', 'Left specialist', 'Right specialist']);
    expect(run('path', 4).map((m) => m.epoch)).toEqual([10, 13, 17, 20]);
  });
  it('matching hidden units removes most of the barrier between two seeds of a wide network', () => {
    const c: LabConfig = { ...config, data: { ...config.data, n: 300 }, net: { ...config.net, hidden: [32, 32] }, train: { ...config.train, epochs: 100 } };
    const t = new PlanTask({ config: c, plan: 'seeds', count: 2, shared: 0 });
    while (!t.step());
    const s = new Session(c);
    const [p, q] = t.models;
    const ts = Array.from({ length: 11 }, (_, i) => i / 10);
    const height = (b: ModelState) => barrier(ts, ts.map((u) => { s.trainer.model.setState(interpolate(p.state, b, u)); return s.evaluate(1).loss; })).height;
    const raw = height(q.state);
    expect(raw).toBeGreaterThan(0.3);
    expect(height(align(s.info.graph, p.state, q.state, true)!.state)).toBeLessThan(0.2 * raw);
  });
});

describe('low-rank adaptation', () => {
  const g = net({ activation: 'tanh' });
  const s = new Model(g, 3).getState();
  const y = Float64Array.from({ length: 20 }, (_, i) => i % 2);
  it('starts as the original network, and rank zero changes nothing', () => {
    for (const rank of [0, 3]) {
      const l = new LoraModel(Model.fromState(g, s), rank, 1);
      l.bind();
      expect(Array.from(l.model.forward(X).data)).toEqual(Array.from(out(g, s)));
      expect(l.trainable).toBe(rank === 0 ? 0 : 3 * (3 + 8) + 3 * (8 + 8) + 3 * (8 + 5) + 2 * (5 + 2));
    }
  });
  it('gradients of both factors match finite differences', () => {
    const l = new LoraModel(Model.fromState(g, s), 2, 1);
    const r = new RNG(2);
    for (const f of l.factors) f.B.data.forEach((_, i) => (f.B.data[i] = 0.3 * r.normal()));
    const loss = () => { l.bind(); return lossTensor('crossEntropy', l.model.forward(X), y); };
    loss().backward();
    for (const f of l.factors) for (const t of [f.A, f.B]) close(t.grad!, numericalGradient(() => noGrad(() => loss().item()), t), 1e-6);
    // The merged weights compute the same outputs as the factored form.
    noGrad(() => l.bind());
    const direct = noGrad(() => l.model.forward(X)).data;
    close(out(g, l.merged()), direct, 1e-12);
  });
  it('every method improves on the shifted task, and freezing keeps the other layers', () => {
    const config: LabConfig = { ...defaultConfig, data: { ...defaultConfig.data, n: 200 }, train: { ...defaultConfig.train, epochs: 60 } };
    const base = new Session(config);
    while (!base.done) base.stepEpoch();
    const state = base.trainer.model.getState();
    const t = new AdaptTask({ config, state, shift: 'rotate', amount: 60, rank: 1, lr: 0.01, epochs: 40, methods: ['full', 'first', 'last', 'lora'], seed: 1 });
    while (!t.step());
    const snap = t.snapshot(() => []);
    for (const m of snap.methods) expect(m.target.loss).toBeLessThan(snap.before.target.loss);
    const by = (m: string) => snap.methods.find((q) => q.method === m)!;
    expect(by('full').trainable).toBe(snap.total);
    const last = t.runners.find((r) => r.method === 'last')!.state();
    expect(last.params['h1/W'].data).toEqual(state.params['h1/W'].data);
    expect(last.params['out/W'].data).not.toEqual(state.params['out/W'].data);
    const lora = t.runners.find((r) => r.method === 'lora')!.state();
    const d = Float64Array.from(lora.params['h2/W'].data, (v, i) => v - state.params['h2/W'].data[i]);
    expect(lowRank(d, 6, 4, 1).error).toBeLessThan(1e-12);
  });
  it('rotation preserves distances from the origin', () => {
    const q = shiftRaw(Float64Array.from([3, 4]), 2, 'rotate', 90);
    close(q, [-4, 3], 1e-14);
  });
});
