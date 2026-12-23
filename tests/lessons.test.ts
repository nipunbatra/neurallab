import { describe, expect, it } from 'vitest';
import { Tensor, noGrad } from '../src/engine/tensor';
import { RNG } from '../src/engine/rng';
import { LENGTH, letterData } from '../src/architecture/tasks';
import { ASK_LENGTH, gradientNoise, learnLetters, lookupData, trainFlow } from '../src/lessons/jobs';
import { makeNode, type GraphSpec } from '../src/nn/layers';
import { Model } from '../src/nn/model';
import { runSession } from '../src/nn/jobs';
import { defaultConfig, type LabConfig } from '../src/nn/session';

const cfg = (data: Partial<LabConfig['data']>, net: Partial<LabConfig['net']>, epochs: number, lr: number, kind: 'adam' | 'sgd' = 'adam'): LabConfig => ({
  ...defaultConfig, data: { ...defaultConfig.data, ...data }, net: { ...defaultConfig.net, ...net }, train: { ...defaultConfig.train, epochs, optimizer: { ...defaultConfig.train.optimizer, kind, lr } },
});

describe('lesson experiments', () => {
  it('measures batch noise that matches the sampling formula, with and without the finite-sample factor', () => {
    const r = gradientNoise({ config: cfg({ kind: 'moons', n: 400, noise: 0.25 }, { hidden: [8] }, 5, 0.05, 'sgd'), warmup: 3, sizes: [4, 16, 64, 240], draws: 600 });
    for (let i = 0; i < 3; i++) expect(Math.abs(r.error[i] / r.theory[i] - 1)).toBeLessThan(0.08);
    expect(r.error[3]).toBeLessThan(1e-9);
    expect(r.theory[3]).toBeLessThan(1e-9);
    expect(r.downhill[3]).toBe(1);
  });

  it('writes a look-up task whose answers are correct and balanced', () => {
    const { X, y } = lookupData(500, 3);
    let caps = 0;
    for (let i = 0; i < 500; i++) {
      const row = X.subarray(i * ASK_LENGTH, (i + 1) * ASK_LENGTH);
      const q = row[8] - 16;
      expect(q).toBeGreaterThanOrEqual(0);
      const hit = [...row.subarray(0, 8)].filter((t) => t % 8 === q);
      expect(hit).toHaveLength(1);
      expect(hit[0] >= 8 ? 1 : 0).toBe(y[i]);
      caps += y[i];
    }
    expect(caps / 500).toBeGreaterThan(0.42);
    expect(caps / 500).toBeLessThan(0.58);
  });

  it('cannot order letters without positions, exactly', () => {
    const graph: GraphSpec = { nodes: [makeNode('input', 'x', [], { shape: [LENGTH] }), makeNode('embedding', 'e', ['x'], { vocab: 8, dim: 16 }), makeNode('transformer', 't', ['e'], { heads: 2, ff: 32, causal: false }), makeNode('seqpool', 'p', ['t'], { pool: 'mean' }), makeNode('dense', 'out', ['p'], { units: 1, activation: 'linear' })], output: 'out' };
    const r = learnLetters({ graph, examples: 300, epochs: 2, lr: 0.01, seed: 1 });
    const m = Model.fromState(graph, r.state);
    const { X } = letterData(20, 5);
    const Y = new Float64Array(X.length);
    for (let i = 0; i < 20; i++) new RNG(i).permutation(LENGTH).forEach((j, t) => { Y[i * LENGTH + t] = X[i * LENGTH + j]; });
    const run = (v: Float64Array) => noGrad(() => m.forward(new Tensor(v, [20, LENGTH])).data);
    const a = run(X);
    const b = run(Y);
    a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(1e-9));
  });

  it('moves noise towards the data', () => {
    const r = trainFlow({ target: 'moons', steps: 500, width: 32, seed: 1, samples: 400, frames: 10 });
    expect(r.distance.samples).toBeLessThan(r.distance.noise / 2);
    expect(r.at[0]).toBe(0);
    expect(r.at[r.at.length - 1]).toBe(1);
    expect(r.frames[0]).toHaveLength(800);
  });

  it('separates XOR with a product feature but not with a line', () => {
    const base = cfg({ kind: 'xor', n: 300, noise: 0.1 }, { hidden: [] }, 80, 0.03);
    const line = runSession({ kind: 'session', config: { ...base, features: ['x1', 'x2'] } });
    const product = runSession({ kind: 'session', config: { ...base, features: ['x1', 'x2', 'x1x2'] } });
    expect(line.final.valMetric).toBeLessThan(0.8);
    expect(product.final.valMetric).toBeGreaterThan(0.95);
  });
});
