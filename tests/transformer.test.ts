import { describe, expect, it } from 'vitest';
import { RNG } from '../src/engine/rng';
import { Tensor, noGrad, numericalGradient, softmaxCrossEntropy } from '../src/engine/tensor';
import { Model } from '../src/nn/model';
import { FastTransformer } from '../src/seq/fast';
import { transformerGraph, type ArchConfig } from '../src/seq/model';
import { filterLogits, kl } from '../src/seq/sampling';
import { bigramLoss, makeTask } from '../src/seq/tasks';
import { trace, type Probe } from '../src/seq/trace';
import { defaultTransformer } from '../src/seq/transformer-defaults';
import { TransformerLab } from '../src/seq/transformer-lab';
import { makeKernel } from '../src/seq/wasm';
import { close, fixture } from './helpers';

const base: ArchConfig = { layers: 2, dim: 8, heads: 2, ff: 12, positions: 'learned', normFirst: true, activation: 'gelu', dropout: 0, causal: true };
const V = 7;
const T = 5;
const B = 3;
const data = (seed = 1) => {
  const r = new RNG(seed);
  return { x: Int32Array.from({ length: B * T }, () => r.int(V)), y: Int32Array.from({ length: B * T }, () => (r.next() < 0.25 ? -1 : r.int(V))) };
};
const refLoss = (m: Model, x: Int32Array, y: Int32Array, b = B, t = T) => softmaxCrossEntropy(m.forward(new Tensor(Float64Array.from(x), [b, t])), y);

describe('matrix kernel', () => {
  it('matches a plain triple loop for awkward sizes and swapped strides', () => {
    const { gemm, f32 } = makeKernel(20000)!;
    const r = new RNG(3);
    for (const [n, k, m] of [[1, 1, 1], [3, 5, 7], [6, 4, 21], [9, 13, 16], [2, 3, 50]]) {
      for (const swap of [false, true]) {
        const bo = n * k, co = bo + k * m;
        for (let i = 0; i < co + n * m; i++) f32[i] = r.normal();
        const want = new Float64Array(n * m);
        for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
          want[i * m + j] = f32[co + i * m + j];
          for (let p = 0; p < k; p++) want[i * m + j] += f32[swap ? p * n + i : i * k + p] * f32[bo + p * m + j];
        }
        gemm(0, swap ? 4 : k * 4, swap ? n * 4 : 4, bo * 4, m * 4, co * 4, m * 4, n, k, m);
        for (let i = 0; i < n * m; i++) expect(Math.abs(f32[co + i] - want[i])).toBeLessThan(1e-5);
      }
    }
  });
});

describe('hand-written training pass', () => {
  const variants: [string, Partial<ArchConfig>][] = [
    ['pre-norm, gelu, learned positions', {}],
    ['post-norm, relu, sinusoidal positions', { normFirst: false, activation: 'relu', positions: 'sinusoidal' }],
    ['one head, tanh, no positions', { heads: 1, activation: 'tanh', positions: 'none', layers: 1 }],
    ['no causal mask, silu, post-norm', { causal: false, activation: 'silu', normFirst: false, layers: 3 }],
  ];
  it.each(variants)('gives the reference loss and gradients: %s', (_, over) => {
    const a = { ...base, ...over };
    const { x, y } = data();
    const m = new Model(transformerGraph(a, V, T), 5);
    const loss = refLoss(m, x, y);
    loss.backward();
    const want = new Map([...m.params].map(([k, p]) => [k, p.tensor.grad!.slice()]));
    m.zeroGrad();
    const fast = FastTransformer.create(m, a, V, T, B)!;
    expect(fast).not.toBeNull();
    const got = fast.run(x, y, B, T, { grad: true });
    expect(got.loss).toBeCloseTo(loss.item(), 5);
    for (const [k, p] of m.params) {
      const w = want.get(k)!;
      const scale = Math.max(1e-3, ...w.map(Math.abs));
      let e = 0;
      for (let i = 0; i < w.length; i++) e = Math.max(e, Math.abs(p.tensor.grad![i] - w[i]) / scale);
      expect(e, k).toBeLessThan(2e-4);
    }
  });
});

describe('against PyTorch', () => {
  const f = fixture('transformer-lm');
  it.each(['pre', 'post'] as const)('%s-norm language model: logits, loss and gradients', (kind) => {
    const q = f[kind];
    const a: ArchConfig = { layers: 2, dim: f.D, heads: f.H, ff: f.FF, positions: 'learned', normFirst: kind === 'pre', activation: 'gelu', dropout: 0, causal: true };
    const m = new Model(transformerGraph(a, f.V, f.T), 0);
    m.setState({ params: q.params, buffers: {} });
    const logits = m.forward(new Tensor(Float64Array.from(q.x), [f.B, f.T]));
    close(logits.data, q.logits.data, 1e-9);
    const loss = softmaxCrossEntropy(logits, q.y);
    expect(loss.item()).toBeCloseTo(q.loss, 9);
    loss.backward();
    for (const [k, p] of m.params) close(p.tensor.grad!, q.grads[k].data, 1e-8);
    const r = FastTransformer.create(m, a, f.V, f.T, f.B)!.run(Int32Array.from(q.x), Int32Array.from(q.y), f.B, f.T, { grad: true });
    expect(r.loss).toBeCloseTo(q.loss, 5);
    for (const [k, p] of m.params) close(p.tensor.grad!, q.grads[k].data, 1e-5);
  });
});

describe('gradients against finite differences', () => {
  it('holds for a sample of every kind of parameter', () => {
    const a = { ...base, layers: 1, ff: 6 };
    const { x, y } = data(4);
    const m = new Model(transformerGraph(a, V, T), 2);
    refLoss(m, x, y).backward();
    for (const key of ['embed/E', 'positions/P', 'block1/Wq', 'block1/bk', 'block1/Wo', 'block1/gamma1', 'block1/W1', 'block1/b2', 'norm/beta', 'logits/W']) {
      const t = m.params.get(key)!.tensor;
      const n = noGrad(() => numericalGradient(() => refLoss(m, x, y).item(), t));
      close(t.grad!, n, 1e-6);
    }
  });
});

describe('masking and interventions', () => {
  const a = base;
  const m = new Model(transformerGraph(a, V, T), 9);
  const probe = (p: Partial<Probe>): Probe => ({ tokens: [1, 2, 3, 4, 5], edited: null, heads: [], ffs: [], zero: null, ...p });
  const row = (p: Float32Array, t: number) => Array.from(p.slice(t * V, (t + 1) * V));
  it('a future token cannot change an earlier prediction', () => {
    const t = trace(m, a, V, probe({ edited: [1, 2, 3, 0, 5] }));
    for (let i = 0; i < 3; i++) expect(row(t.probs, i)).toEqual(row(t.baseProbs, i));
    expect(kl(row(t.baseProbs, 3), row(t.probs, 3))).toBeGreaterThan(1e-6);
    const open = { ...a, causal: false };
    const mo = new Model(transformerGraph(open, V, T), 9);
    const u = trace(mo, open, V, probe({ edited: [1, 2, 3, 0, 5] }));
    expect(kl(row(u.baseProbs, 0), row(u.probs, 0))).toBeGreaterThan(1e-9);
  });
  it('attention rows sum to one and give nothing to masked positions', () => {
    const { attn } = trace(m, a, V, probe({})).layers[1];
    for (let h = 0; h < a.heads; h++) for (let i = 0; i < T; i++) {
      let s = 0;
      for (let j = 0; j < T; j++) {
        s += attn[(h * T + i) * T + j];
        if (j > i) expect(attn[(h * T + i) * T + j]).toBe(0);
      }
      expect(s).toBeCloseTo(1, 5);
    }
  });
  it('silencing every head equals removing attention, and the fast pass agrees', () => {
    const all = Array.from({ length: a.layers * a.heads }, (_, i) => `${Math.floor(i / a.heads)}:${i % a.heads}`);
    const t = trace(m, a, V, probe({ heads: all }));
    for (const l of t.layers) expect(Math.max(...l.headOut.map(Math.abs))).toBe(0);
    const one = trace(m, a, V, probe({ heads: ['0:1'] }));
    const fast = FastTransformer.create(m, a, V, T, 1)!;
    fast.run(Int32Array.from([1, 2, 3, 4, 5]), null, 1, T, { headGain: [1, 0, 1, 1] });
    close(fast.logitsAt(4), one.logits.slice(4 * V), 1e-5);
    fast.run(Int32Array.from([1, 2, 3, 4, 5]), null, 1, T);
    expect(Math.abs(fast.logitsAt(4)[0] - one.logits[4 * V])).toBeGreaterThan(1e-6);
  });
  it('zeroing the residual stream at a position leaves earlier positions alone', () => {
    const t = trace(m, a, V, probe({ zero: { stage: 1, pos: 2 } }));
    expect(row(t.probs, 1)).toEqual(row(t.baseProbs, 1));
    expect(Math.max(...t.layers[0].out.slice(2 * a.dim, 3 * a.dim).map(Math.abs))).toBe(0);
    expect(kl(row(t.baseProbs, 4), row(t.probs, 4))).toBeGreaterThan(0);
  });
  it('the last stage of the logit lens is the prediction itself', () => {
    const t = trace(m, a, V, probe({}));
    close(t.lens.slice(-T * V), t.probs, 1e-6);
    expect(t.stages).toHaveLength(2 * a.layers + 1);
  });
});

describe('sampling filters', () => {
  const logits = Float64Array.from([2, 1, 0, -1, 3]);
  it('temperature reshapes the distribution and zero is greedy', () => {
    const f = filterLogits(logits, { temperature: 1, topK: 0, topP: 1 });
    expect(f.order).toEqual([4, 0, 1, 2, 3]);
    const z = logits.reduce((s, v) => s + Math.exp(v), 0);
    expect(f.after[0]).toBeCloseTo(Math.exp(3) / z, 12);
    expect(filterLogits(logits, { temperature: 0.5, topK: 0, topP: 1 }).after[0]).toBeGreaterThan(f.after[0]);
    expect(filterLogits(logits, { temperature: 0, topK: 0, topP: 1 }).after).toEqual([1, 0, 0, 0, 0]);
  });
  it('top-k keeps k tokens and top-p the smallest set reaching p', () => {
    const k = filterLogits(logits, { temperature: 1, topK: 2, topP: 1 });
    expect(k.after.filter((v) => v > 0)).toHaveLength(2);
    expect(k.after.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12);
    const p = filterLogits(logits, { temperature: 1, topK: 0, topP: 0.8 });
    const kept = p.removedBy.filter((r) => !r).length;
    const cum = (n: number) => p.before.slice(0, n).reduce((s, v) => s + v, 0);
    expect(cum(kept)).toBeGreaterThanOrEqual(0.8);
    expect(cum(kept - 1)).toBeLessThan(0.8);
    expect(filterLogits(logits, { temperature: 1, topK: 0, topP: 0.01 }).after[0]).toBe(1);
  });
});

describe('tasks and training', () => {
  it('held-out sequences and sums never appear in training batches', () => {
    for (const task of ['reverse', 'add'] as const) {
      const t = makeTask({ ...defaultTransformer, task, length: 3, modulus: 7 });
      const key = (b: { x: Int32Array; T: number }, i: number) => b.x.slice(i * b.T, i * b.T + (task === 'add' ? 4 : 3)).join();
      const held = new Set(t.validation.flatMap((b) => Array.from({ length: b.B }, (_, i) => key(b, i))));
      const r = new RNG(1);
      for (let n = 0; n < 40; n++) { const b = t.train(32, r); for (let i = 0; i < b.B; i++) expect(held.has(key(b, i))).toBe(false); }
    }
  });
  it('the baselines are what they claim to be', () => {
    const t = makeTask(defaultTransformer);
    expect(t.uniform).toBeCloseTo(Math.log(t.vocab.tokens.length), 12);
    // With one deterministic successor per token, a bigram table is nearly perfect.
    expect(bigramLoss(3, Array.from({ length: 3000 }, (_, i) => [i % 3, (i + 1) % 3] as [number, number]), [[0, 1], [1, 2]])).toBeLessThan(0.001);
    expect(t.bigram).toBeLessThan(t.uniform);
  });
  it('learns to reverse, repeats exactly for one seed, and changes with another', () => {
    const cfg = { ...defaultTransformer, task: 'reverse' as const, length: 4, layers: 1, dim: 24, heads: 2, ff: 48, dropout: 0.05, batch: 16, lr: 0.004 };
    const run = (seed: number) => { const l = new TransformerLab({ ...cfg, seed }); while (l.step_ < 250) l.step(); return l; };
    const a = run(1), b = run(1), c = run(2);
    expect(a.fast).not.toBeNull();
    expect(a.check).toBeLessThan(1e-5);
    expect(a.validate()).toEqual(b.validate());
    expect(c.validate().loss).not.toBe(a.validate().loss);
    expect(a.validate().exact).toBeGreaterThan(0.95);
    const g = { prompt: '1234|', n: 4, temperature: 1, topK: 3, topP: 0.9, seed: 5, heads: [] };
    expect(a.generate(g)).toEqual(a.generate(g));
    // The answer cannot be produced once every head is silenced.
    expect(a.validate(new Float64Array(2)).exact).toBeLessThan(0.05);
  });
  it('the fallback engine follows the same trajectory as the fast one', () => {
    const cfg = { ...defaultTransformer, task: 'copy' as const, length: 3, layers: 1, dim: 16, heads: 2, ff: 24, dropout: 0, batch: 8 };
    const fast = new TransformerLab(cfg);
    const slow = new TransformerLab(cfg, { fast: false });
    for (let i = 0; i < 40; i++) { const x = fast.trainStep(); expect(Math.abs(x - slow.trainStep())).toBeLessThan(1e-3); }
    expect(slow.snapshot().engine).toContain('reference');
  });
});
