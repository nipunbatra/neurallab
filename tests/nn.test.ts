import { describe, expect, it } from 'vitest';
import { RNG } from '../src/engine/rng';
import { Tensor, noGrad, numericalGradient } from '../src/engine/tensor';
import { LAYERS, analyzeGraph, buildMlp, makeNode, type GraphSpec, type NodeSpec } from '../src/nn/layers';
import { Model } from '../src/nn/model';
import { Optimizer, clipGradients, defaultOptimizer, scheduleFactor, type OptimizerKind } from '../src/nn/optim';
import { Trainer, defaultTrain, lossTensor } from '../src/nn/trainer';
import { T, close, fixture, maxError, type Arr } from './helpers';

const single = (shape: number[], ...nodes: NodeSpec[]): GraphSpec => ({
  nodes: [makeNode('input', 'x', [], { shape }), ...nodes], output: nodes[nodes.length - 1].id,
});
const load = (m: Model, node: string, p: Record<string, Arr>) => {
  for (const [k, v] of Object.entries(p)) m.p(node, k).data.set(v.data);
};

describe('models against PyTorch', () => {
  it('MLP: outputs, loss, gradients and three Adam steps', () => {
    const f = fixture('mlp');
    const g: GraphSpec = {
      output: 'o',
      nodes: [
        makeNode('input', 'x', [], { shape: [2] }), makeNode('dense', 'a', ['x'], { units: 5, activation: 'tanh' }),
        makeNode('dense', 'b', ['a'], { units: 4, activation: 'relu' }), makeNode('dense', 'o', ['b'], { units: 3, activation: 'linear' }),
      ],
    };
    const keys = ['a/W', 'a/b', 'b/W', 'b/b', 'o/W', 'o/b'];
    const m = new Model(g);
    keys.forEach((k, i) => m.params.get(k)!.tensor.data.set(f.init[i].data));
    const out = m.forward(T(f.X));
    close(out.data, f.out.data, 1e-12);
    const l = lossTensor('crossEntropy', out, f.y);
    l.backward();
    close([l.item()], [f.loss], 1e-12);
    keys.forEach((k, i) => close(m.params.get(k)!.tensor.grad!, f.grads[i].data, 1e-12));
    const tr = new Trainer(m, 'crossEntropy', { X: Float64Array.from(f.X.data), y: Float64Array.from(f.y), n: 12, shape: [2] },
      { ...defaultTrain, batchSize: 12, optimizer: { ...defaultOptimizer, lr: 0.05 } });
    close([0, 1, 2].map(() => tr.stepBatch().loss), f.adamLosses, 1e-12);
    keys.forEach((k, i) => close(m.params.get(k)!.tensor.data, f.final[i].data, 1e-10));
  });

  it('batch norm uses batch statistics in training and running averages in evaluation', () => {
    const { bn } = fixture('norm');
    const m = new Model(single([5], makeNode('batchnorm', 'n', ['x'])));
    load(m, 'n', { gamma: bn.g, beta: bn.b });
    close(m.forward(T(bn.x), { training: true }).data, bn.y.data);
    close(m.buffers.get('n/mean')!, bn.mean.data);
    close(m.buffers.get('n/var')!, bn.var.data);
    close(m.forward(T(bn.x)).data, bn.yeval.data);
  });

  it.each(['rnn', 'gru', 'lstm'] as const)('%s: full sequence and gradients through time', (cell) => {
    const f = fixture('recurrent')[cell];
    const m = new Model(single([6, 3], makeNode('rnn', 'r', ['x'], { cell, units: 4, returnSequences: true })));
    load(m, 'r', { W: f.W, U: f.U, b: f.b, c: f.c });
    const x = T(f.x, true);
    const y = m.forward(x);
    close(y.data, f.seq.data);
    y.slice(1, 5, 6).square().sum().backward();
    close(x.grad!, f.gx.data);
    close(m.p('r', 'W').grad!, f.gW.data);
    close(m.p('r', 'U').grad!, f.gU.data);
  });

  it('causal multi-head attention: outputs, weights and gradient', () => {
    const f = fixture('attention');
    const m = new Model(single([5, 6], makeNode('attention', 'a', ['x'], { heads: 2, causal: true })));
    const { x: fx, y: fy, attn, gx, ...p } = f;
    load(m, 'a', p);
    const x = T(fx, true);
    let A: Tensor | null = null;
    const y = m.forward(x, { hook: (_, s, t) => { if (s === 'attn') A = t; } });
    close(y.data, fy.data);
    close(A!.data, attn.data);
    y.square().sum().backward();
    close(x.grad!, gx.data);
  });

  it('pre-norm transformer block', () => {
    const f = fixture('transformer');
    const m = new Model(single([5, 6], makeNode('transformer', 't', ['x'], { heads: 2, ff: 10, causal: true, activation: 'gelu' })));
    load(m, 't', f.p);
    const x = T(f.x, true);
    const y = m.forward(x);
    close(y.data, f.y.data);
    y.square().sum().backward();
    close(x.grad!, f.gx.data);
  });
});

describe('optimizer update equations against PyTorch', () => {
  const f = fixture('optimizers');
  it.each(['sgd', 'momentum', 'nesterov', 'rmsprop', 'adam', 'adamw'] as OptimizerKind[])('%s, eight steps with weight decay', (kind) => {
    const o = new Optimizer({ ...defaultOptimizer, kind, lr: 0.1, beta2: 0.99, weightDecay: 0.03 });
    const w = Float64Array.from(f.w0.data);
    for (let s = 0; s < 8; s++) {
      const before = w.slice();
      o.step([{ key: 'w', data: w, grad: Float64Array.from(f.G.data.slice(s * 6, s * 6 + 6)), decay: true }]);
      close(w, f.traj[kind].data.slice(s * 6, s * 6 + 6), 1e-10);
      close(o.lastUpdate.get('w')!, w.map((v, i) => v - before[i]), 1e-12);
    }
  });
  it('clips by global norm and by value', () => {
    const g = [Float64Array.of(3, 0), Float64Array.of(0, 4)];
    expect(clipGradients(g, 'norm', 1)).toBe(5);
    expect(Math.hypot(...g[0], ...g[1])).toBeCloseTo(1, 5);
    const h = Float64Array.of(3, -0.2);
    clipGradients([h], 'value', 1);
    expect([...h]).toEqual([1, -0.2]);
  });
  it('schedules start and end where they should', () => {
    expect(scheduleFactor('cosine', 0, 10)).toBe(1);
    expect(scheduleFactor('cosine', 10, 10)).toBeCloseTo(0);
    expect(scheduleFactor('exponential', 10, 10)).toBeCloseTo(0.01);
    expect(scheduleFactor('warmupCosine', 1, 10)).toBeCloseTo(1);
    expect(scheduleFactor('step', 4.1, 10)).toBe(0.25);
  });
});

describe('graph analysis', () => {
  it('counts MLP parameters: Σ (in + 1)·out', () => {
    const a = analyzeGraph(buildMlp({ inputDim: 2, hidden: [8, 5], outputDim: 3, activation: 'relu' }));
    expect(a.totalParams).toBe(3 * 8 + 9 * 5 + 6 * 3);
    expect(a.totalMacs).toBe(2 * 8 + 8 * 5 + 5 * 3);
  });
  it('reproduces known counts for convolution, recurrent and transformer layers', () => {
    const count = (shape: number[], n: NodeSpec) => analyzeGraph(single(shape, n)).totalParams;
    expect(count([28, 28, 1], makeNode('conv2d', 'c', ['x'], { filters: 32, kernel: 3 }))).toBe(320);
    expect(count([10, 8], makeNode('rnn', 'r', ['x'], { cell: 'gru', units: 16 }))).toBe(3 * (8 * 16 + 16 * 16 + 32));
    expect(count([10, 8], makeNode('rnn', 'r', ['x'], { cell: 'lstm', units: 16 }))).toBe(4 * (8 * 16 + 16 * 16 + 32));
    expect(count([10, 32], makeNode('transformer', 't', ['x'], { heads: 4, ff: 64 }))).toBe(4 * (32 * 32 + 32) + (32 * 64 + 64) + (64 * 32 + 32) + 4 * 32);
  });
  it('separates frozen from trainable parameters', () => {
    const g = buildMlp({ inputDim: 2, hidden: [4], outputDim: 1, activation: 'relu' });
    g.nodes[1].frozen = true;
    const a = analyzeGraph(g);
    expect([a.frozenParams, a.trainableParams]).toEqual([12, 5]);
  });
  it('reports shape problems in words', () => {
    const bad: GraphSpec = {
      output: 'a',
      nodes: [makeNode('input', 'x', [], { shape: [4] }), makeNode('dense', 'd', ['x'], { units: 3 }), makeNode('add', 'a', ['x', 'd'])],
    };
    expect(analyzeGraph(bad).errors[0].message).toMatch(/matching shapes, got \[4\] and \[3\]/);
    expect(analyzeGraph(single([4], makeNode('conv2d', 'c', ['x']))).errors[0].message).toMatch(/needs an image/);
    expect(analyzeGraph(single([5, 6], makeNode('attention', 'a', ['x'], { heads: 4 }))).errors[0].message).toMatch(/split evenly/);
  });
  it('detects cycles', () => {
    const g = single([4], makeNode('add', 'a', ['x', 'b']), makeNode('dense', 'b', ['a'], { units: 4 }));
    expect(analyzeGraph(g).errors.some((e) => /cycle/.test(e.message))).toBe(true);
  });
  it('predicts the shape every layer actually produces', () => {
    const cases: [number[], NodeSpec][] = [
      [[7, 7, 2], makeNode('conv2d', 'n', ['x'], { filters: 3, kernel: 3, stride: 2, padding: 'same' })],
      [[7, 7, 2], makeNode('conv2d', 'n', ['x'], { filters: 3, kernel: 5, stride: 1, padding: 'valid' })],
      [[6, 6, 2], makeNode('maxpool', 'n', ['x'])], [[6, 6, 2], makeNode('avgpool', 'n', ['x'], { size: 3, stride: 1 })],
      [[6, 6, 2], makeNode('globalavgpool', 'n', ['x'])], [[6, 6, 2], makeNode('flatten', 'n', ['x'])],
      [[5, 4], makeNode('rnn', 'n', ['x'], { cell: 'lstm', units: 3 })], [[5, 4], makeNode('rnn', 'n', ['x'], { cell: 'gru', units: 3, returnSequences: true })],
      [[5, 4], makeNode('attention', 'n', ['x'])], [[5, 4], makeNode('transformer', 'n', ['x'], { ff: 8 })],
      [[5, 4], makeNode('posenc', 'n', ['x'])], [[5, 4], makeNode('posenc', 'n', ['x'], { posKind: 'sinusoidal' })],
      [[5, 4], makeNode('seqpool', 'n', ['x'])], [[5, 4], makeNode('dense', 'n', ['x'], { units: 7 })],
      [[5], makeNode('embedding', 'n', ['x'], { vocab: 4, dim: 6 })], [[5], makeNode('batchnorm', 'n', ['x'])], [[5], makeNode('layernorm', 'n', ['x'])],
    ];
    for (const [shape, n] of cases) {
      const m = new Model(single(shape, n), 1);
      const s = shape.reduce((p, d) => p * d, 1);
      const r = new RNG(2);
      const x = new Tensor(Float64Array.from({ length: 2 * s }, () => (n.type === 'embedding' ? r.int(4) : r.normal())), [2, ...shape]);
      expect(m.forward(x).shape, LAYERS[n.type].label).toEqual([2, ...m.info.nodes.n.shape!]);
    }
  });
});

describe('whole-model gradients', () => {
  it('match finite differences for a network with normalization, residual paths and L1', () => {
    const g = buildMlp({ inputDim: 3, hidden: [5, 5, 5], outputDim: 2, activation: 'gelu', norm: 'layer', residual: true });
    const m = new Model(g, 5);
    const r = new RNG(1);
    const X = Float64Array.from({ length: 24 }, () => r.normal());
    const y = Float64Array.from({ length: 8 }, () => r.int(2));
    const tr = new Trainer(m, 'crossEntropy', { X, y, n: 8, shape: [3] }, { ...defaultTrain, batchSize: 8, l1: 0.01 });
    const idx = Int32Array.from([0, 1, 2, 3, 4, 5, 6, 7]);
    tr.computeGradients(idx);
    const f = () => noGrad(() => {
      let l = lossTensor('crossEntropy', m.forward(new Tensor(X, [8, 3])), y).item();
      for (const p of m.trainable) if (p.kind === 'weight') l += 0.01 * p.tensor.data.reduce((s, v) => s + Math.abs(v), 0);
      return l;
    });
    for (const p of m.trainable) {
      const a = p.tensor.grad!.slice();
      expect(maxError(a, numericalGradient(f, p.tensor)), p.key).toBeLessThan(1e-7);
    }
  });
});

describe('initialization', () => {
  const sd = (v: Float64Array) => Math.sqrt(v.reduce((s, x) => s + x * x, 0) / v.length);
  it.each([['glorotUniform', Math.sqrt(2 / 300)], ['glorotNormal', Math.sqrt(2 / 300)], ['heNormal', Math.sqrt(2 / 200)], ['heUniform', Math.sqrt(2 / 200)], ['lecunNormal', Math.sqrt(1 / 200)]] as const)(
    '%s has the prescribed spread', (init, want) => {
      const m = new Model(single([200], makeNode('dense', 'd', ['x'], { units: 100, init })), 3);
      expect(sd(m.p('d', 'W').data) / want).toBeCloseTo(1, 1);
    });
  it('orthogonal columns are orthonormal', () => {
    const m = new Model(single([12], makeNode('dense', 'd', ['x'], { units: 5, init: 'orthogonal' })), 3);
    const W = m.p('d', 'W');
    close(W.transpose().matmul(W).data, Float64Array.from({ length: 25 }, (_, i) => (i % 6 === 0 ? 1 : 0)), 1e-10);
  });
});
