import { describe, expect, it } from 'vitest';
import { mseLoss, noGrad, numericalGradient, Tensor } from '../src/engine/tensor';
import { RNG } from '../src/engine/rng';
import { Forecaster, orthogonal, type CellKind } from '../src/seq/forecaster';
import { defaultForecast, ForecastLab } from '../src/seq/forecast-lab';
import { accuracy, argmaxRows, blockModel, GraphNet, karate, labelledNodes, labelPropagation, layout, neighbours, normalizedAdjacency, spreadOfNodes } from '../src/seq/graph';
import { defaultGraph, GraphLab } from '../src/seq/graph-lab';
import { chronologicalSplit, fitScaler, makeSeries, persistence, seasonalNaive, spread, targetRange } from '../src/seq/series';
import { close, fixture } from './helpers';

const CELLS: CellKind[] = ['rnn', 'gru', 'lstm', 'conv', 'mlp'];
const net = (cell: CellKind, o = {}) => new Forecaster({ cell, units: 5, window: 14, delta: true, gain: 1, seed: 3, ...o });
const noise = (n: number, seed = 1) => { const r = new RNG(seed); return Float64Array.from({ length: n }, () => r.normal()); };

describe('recurrent cells against PyTorch', () => {
  const f = fixture('sequences-rnn');
  it.each(['rnn', 'gru', 'lstm'] as const)('%s: states, predictions, loss and gradients', (cell) => {
    const q = f[cell];
    const [B, L] = q.x.shape;
    const m = new Forecaster({ cell, units: 4, window: L, delta: false, gain: 1, seed: 0 });
    for (const [k, p] of m.params) { expect(p.tensor.shape).toEqual(q.params[k].shape); p.tensor.data.set(q.params[k].data); }
    const x = new Tensor(Float64Array.from(q.x.data), [B, L], true);
    const t = m.forward(x);
    close(t.y.data, q.pred.data, 1e-10);
    t.h.forEach((h, s) => { for (let b = 0; b < B; b++) close(h.data.slice(b * 4, (b + 1) * 4), q.states.data.slice((b * L + s) * 4, (b * L + s + 1) * 4), 1e-10); });
    const loss = mseLoss(t.y, q.y);
    expect(loss.item()).toBeCloseTo(q.loss, 10);
    loss.backward();
    for (const [k, p] of m.params) close(p.tensor.grad!, q.grads[k].data, 1e-9);
    close(x.grad!, q.dx.data, 1e-9);
  });
});

describe('forecasters', () => {
  it.each(CELLS)('%s: gradients match finite differences', (cell) => {
    const m = net(cell);
    const x = new Tensor(noise(2 * 14), [2, 14]);
    const f = () => mseLoss(m.forward(x).y, [0.3, -0.8]);
    f().backward();
    for (const [, p] of m.params) close(p.tensor.grad!, noGrad(() => numericalGradient(() => f().item(), p.tensor)), 1e-6);
  });
  it.each(CELLS)('%s: the plain-loop prediction equals the autodiff forward pass', (cell) => {
    const m = net(cell);
    const x = noise(3 * 14, 2);
    close(m.predict(x, 3), m.forward(new Tensor(x, [3, 14])).y.data, 1e-12);
  });
  it('a rollout feeds predictions back, and its first step is the one-step prediction', () => {
    const m = net('gru');
    const x = noise(14, 5);
    const r = m.rollout(x, 1, 3);
    expect(r[0]).toBeCloseTo(m.predict(x, 1)[0], 12);
    expect(r[1]).toBeCloseTo(m.predict(Float64Array.from([...x.slice(1), r[0]]), 1)[0], 12);
    expect(r[2]).toBeCloseTo(m.predict(Float64Array.from([...x.slice(2), r[0], r[1]]), 1)[0], 12);
  });
  it('sensitivity matches a finite difference and leaves the training gradients alone', () => {
    const m = net('lstm');
    const x = noise(14, 7);
    const g = m.params.get('U')!.tensor;
    g.grad = new Float64Array(g.size).fill(7);
    const s = m.sensitivity(x, 1);
    expect(g.grad!.every((v) => v === 7)).toBe(true);
    for (const i of [0, 6, 13]) {
      const up = x.slice(); up[i] += 1e-5;
      const down = x.slice(); down[i] -= 1e-5;
      expect(s.input[i]).toBeCloseTo(Math.abs(m.predict(up, 1)[0] - m.predict(down, 1)[0]) / 2e-5, 6);
    }
    expect(s.state).toHaveLength(14);
  });
  it('small recurrent weights make the gradient vanish faster than orthogonal ones', () => {
    const ratio = (gain: number) => { const s = net('rnn', { gain, units: 12, window: 24, delta: false }).sensitivity(noise(24 * 8), 8).state!; return s[0] / s[23]; };
    expect(ratio(0.5)).toBeLessThan(1e-5);
    expect(ratio(1)).toBeGreaterThan(100 * ratio(0.5));
  });
  it('the recurrent start is orthogonal', () => {
    const n = 6;
    const q = orthogonal(n, new RNG(4));
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { let d = 0; for (let k = 0; k < n; k++) d += q[i * n + k] * q[j * n + k]; expect(d).toBeCloseTo(i === j ? 1 : 0, 10); }
  });
});

describe('no future leaks into training', () => {
  it('splits by time and fits the scaler on the training part only', () => {
    const s = chronologicalSplit(1000);
    expect(s).toEqual({ train: 700, val: 850, n: 1000 });
    expect(targetRange(s, 'train', 32)).toEqual([32, 700]);
    expect(targetRange(s, 'test', 32)).toEqual([850, 1000]);
    const v = makeSeries('trend', 1000, 0.05, 1).values;
    const changed = v.slice();
    changed.fill(1e6, 700);
    expect(fitScaler(changed, 700)).toEqual(fitScaler(v, 700));
  });
  it('training is untouched by anything after the training part', () => {
    const make = (tail: number) => {
      const base = makeSeries('sines', 400, 0.05, 1);
      const values = base.values.slice();
      for (let i = 280; i < 400; i++) values[i] += tail;
      const l = new ForecastLab({ ...defaultForecast, series: 'power', window: 16, units: 6, horizon: 8, batch: 8 }, { ...base, values });
      for (let i = 0; i < 12; i++) l.step();
      return l.model.params.get('U')!.tensor.data;
    };
    expect(Array.from(make(0))).toEqual(Array.from(make(50)));
  });
  it('baselines and even spacing do what they say', () => {
    const v = [1, 2, 3, 4, 5, 6];
    expect(Array.from(persistence(v, 4, 3))).toEqual([4, 4, 4]);
    expect(Array.from(seasonalNaive(v, 4, 5, 3))).toEqual([2, 3, 4, 2, 3]);
    expect(spread(10, 20, 3)).toEqual([10, 14, 19]);
    expect(spread(0, 2, 5)).toEqual([0, 1]);
  });
});

describe('training a forecaster', () => {
  it('beats both baselines on the sine mix and repeats exactly for one seed', () => {
    const run = (seed: number) => { const l = new ForecastLab({ ...defaultForecast, cell: 'gru', units: 10, window: 24, steps: 250, horizon: 24, seed }); while (!l.step()); return l.snapshot(true); };
    const a = run(1);
    expect(a.valLoss).toBeLessThan(0.6 * a.fixed!.lastMse);
    expect(a.one.model).toBeLessThan(Math.min(a.one.last, a.one.season));
    expect(a.errors.model.at(-1)!).toBeLessThan(a.errors.last.at(-1)!);
    expect(run(1).valLoss).toBe(a.valLoss);
    expect(run(2).valLoss).not.toBe(a.valLoss);
  });
});

describe('the test part of a series', () => {
  it('stays out of every number until it is opened', () => {
    const base = makeSeries('sines', 600, 0.05, 1);
    const make = (tail: number) => {
      const values = base.values.slice();
      for (let i = 510; i < 600; i++) values[i] += tail;
      const l = new ForecastLab({ ...defaultForecast, series: 'power', window: 16, units: 6, horizon: 20, batch: 8, steps: 20 }, { ...base, values });
      while (!l.step());
      l.call('origin', [599]);
      return l;
    };
    const [a, b] = [make(0), make(50)];
    const strip = (l: ForecastLab) => JSON.stringify(l.snapshot(false));
    expect(a.snapshot(false).test).toBeNull();
    expect(strip(a)).toBe(strip(b));
    expect(a.snapshot(false).view.origin + a.snapshot(false).view.horizon).toBeLessThanOrEqual(510);
    a.call('test', []); b.call('test', []);
    expect(a.snapshot(false).test!.one.model).toBeLessThan(b.snapshot(false).test!.one.model);
    expect(a.snapshot(false).one).toEqual(b.snapshot(false).one);
  });
});

describe('graphs', () => {
  const g = karate();
  const f = fixture('sequences-gcn');
  it('the karate club matches networkx: edges, sides and normalized adjacency', () => {
    const key = (e: number[][]) => e.map(([i, j]) => i * 34 + j).sort((a, b) => a - b);
    expect(key(g.edges)).toEqual(key(f.edges));
    expect(Array.from(g.labels)).toEqual(f.labels);
    close(normalizedAdjacency(g), f.adjacency.data, 1e-11);
  });
  it('a two-layer graph network matches PyTorch: logits, loss and gradients', () => {
    const m = new GraphNet(g, normalizedAdjacency(g), { layers: 2, hidden: 5, skip: false, seed: 1 });
    for (const p of m.targets) p.tensor.data.set(f.params[p.key].data);
    const { logits } = m.forward();
    close(logits.data, f.logits.data, 1e-9);
    const loss = m.loss(logits, f.mask);
    expect(loss.item()).toBeCloseTo(f.loss, 9);
    loss.backward();
    for (const p of m.targets) close(p.tensor.grad!, f.grads[p.key].data, 1e-9);
  });
  it('one node is exactly the weighted sum of its neighbourhood', () => {
    const l = new GraphLab(defaultGraph);
    for (let i = 0; i < 5; i++) l.step();
    const s = l.snapshot(true);
    const top = s.layers.at(-1)!;
    const i = 8;
    const near = [i, ...neighbours(g)[i]];
    for (let k = 0; k < 2; k++) {
      const sum = near.reduce((q, j) => q + s.fixed!.adjacency[i * 34 + j] * top.messages[j * 2 + k], top.bias[k]);
      expect(sum).toBeCloseTo(top.out[i * 2 + k], 12);
    }
  });
  it('an edge-blind network cannot be reached by a change at another node, a graph network can', () => {
    const b = blockModel({ groups: 2, size: 8, pin: 0.5, pout: 0.1, signal: 1, seed: 2 });
    const near = neighbours(b)[0][0];
    const out = (mix: Float64Array | null, bump: number) => { const x = b.x.slice(); x[near * b.d] += bump; return new GraphNet({ ...b, x }, mix, { layers: 1, hidden: 4, skip: false, seed: 1 }).forward().logits.data[0]; };
    expect(out(null, 1)).toBe(out(null, 0));
    expect(out(normalizedAdjacency(b), 1)).not.toBe(out(normalizedAdjacency(b), 0));
  });
  it('label propagation keeps the given labels and averages neighbours elsewhere', () => {
    const mask = labelledNodes(g, 2, 1);
    expect(mask.filter(Boolean)).toHaveLength(4);
    const p = labelPropagation(g, mask);
    const near = neighbours(g);
    for (let i = 0; i < 34; i++) {
      if (mask[i]) expect(p[i * 2 + g.labels[i]]).toBe(1);
      else expect(p[i * 2]).toBeCloseTo(near[i].reduce((s, j) => s + p[j * 2], 0) / near[i].length, 6);
    }
    expect(accuracy(argmaxRows(p, 34, 2), g, mask)).toBeGreaterThan(0.7);
  });
  it('the layout is finite, repeatable and puts linked nodes closer together', () => {
    const p = layout(g);
    expect(p).toEqual(layout(g));
    const d = (i: number, j: number) => Math.hypot(p[2 * i] - p[2 * j], p[2 * i + 1] - p[2 * j + 1]);
    let all = 0;
    for (let i = 0; i < 34; i++) for (let j = 0; j < i; j++) all += d(i, j) / 561;
    expect(g.edges.reduce((s, [i, j]) => s + d(i, j), 0) / 78).toBeLessThan(0.75 * all);
  });
  it('the graph network beats the edge-blind one, and repeated averaging makes nodes alike', () => {
    let gcn = 0;
    let mlp = 0;
    for (let seed = 1; seed <= 3; seed++) {
      const l = new GraphLab({ ...defaultGraph, graph: 'blocks', seed });
      while (!l.step());
      const s = l.snapshot(seed === 1);
      gcn += s.accuracy.gcn / 3;
      mlp += s.accuracy.mlp / 3;
      if (s.fixed) expect(s.fixed.smoothing[24]).toBeLessThan(0.01 * s.fixed.smoothing[0]);
    }
    expect(gcn).toBeGreaterThan(0.9);
    expect(gcn).toBeGreaterThan(mlp + 0.2);
    expect(spreadOfNodes([1, 0, 2, 0], 2)).toBeCloseTo(0, 12);
    expect(spreadOfNodes([1, 0, 0, 1], 2)).toBeCloseTo(1, 12);
  });
});
