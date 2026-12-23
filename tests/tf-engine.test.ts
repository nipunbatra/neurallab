import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import * as tf from '@tensorflow/tfjs-core';
import '@tensorflow/tfjs-backend-cpu';
import '@tensorflow/tfjs-backend-wasm';
import { RNG } from '../src/engine/rng';
import { ACTIVATIONS, makeNode, type GraphSpec, type NodeSpec } from '../src/nn/layers';
import { Model } from '../src/nn/model';
import { OPTIMIZERS, defaultOptimizer } from '../src/nn/optim';
import { TfTrainer, unsupportedNodes } from '../src/nn/tf/trainer';
import { Trainer, defaultTrain, type LossKind, type TrainConfig } from '../src/nn/trainer';

const relErr = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  expect(a.length).toBe(b.length);
  let d = 0;
  let m = 1e-12;
  for (let i = 0; i < a.length; i++) { d = Math.max(d, Math.abs(a[i] - b[i])); m = Math.max(m, Math.abs(b[i])); }
  return d / m;
};
const chain = (shape: number[], ...nodes: Omit<NodeSpec, 'id' | 'inputs'>[]): GraphSpec => {
  const out: NodeSpec[] = [makeNode('input', 'x', [], { shape })];
  nodes.forEach((n, i) => out.push(makeNode(n.type, `n${i}`, [out[out.length - 1].id], n)));
  return { nodes: out, output: out[out.length - 1].id };
};
const make = (g: GraphSpec, loss: LossKind, cfg: Partial<TrainConfig> = {}, n = 24, classes = 3) => {
  const r = new RNG(5);
  const shape = g.nodes[0].shape!;
  const s = shape.reduce((a, b) => a * b, 1);
  const X = Float64Array.from({ length: n * s }, () => r.normal());
  const y = Float64Array.from({ length: n }, () => (loss === 'crossEntropy' ? r.int(classes) : loss === 'binaryCrossEntropy' ? r.int(2) : r.normal(0, 2)));
  const c: TrainConfig = { ...defaultTrain, batchSize: 8, epochs: 4, ...cfg };
  const ref = new Trainer(new Model(g, 3), loss, { X, y, n, shape }, c);
  const fast = new TfTrainer(g, 3, loss, { X: Float32Array.from(X), y, n, shape }, c);
  return { ref, fast, X };
};
/** Runs both trainers side by side and returns the worst relative error in weights and running statistics. */
const follow = async (g: GraphSpec, loss: LossKind, cfg: Partial<TrainConfig> = {}, steps = 7) => {
  const { ref, fast } = make(g, loss, cfg);
  for (let i = 0; i < steps; i++) { ref.stepBatch(); fast.stepBatch(); }
  const host = await fast.sync();
  let e = relErr(host.flatten(), ref.model.flatten());
  for (const [k, b] of host.buffers) e = Math.max(e, relErr(b, ref.model.buffers.get(k)!));
  expect([fast.epoch, fast.step, fast.cursor]).toEqual([ref.epoch, ref.step, ref.cursor]);
  fast.dispose();
  return e;
};

const convNet = chain(
  [7, 7, 2], { type: 'conv2d', filters: 4, kernel: 3, stride: 1, padding: 'same', activation: 'tanh' }, { type: 'maxpool', size: 2, stride: 2, padding: 'same' },
  { type: 'conv2d', filters: 5, kernel: 2, stride: 2, padding: 'valid', activation: 'linear', useBias: false }, { type: 'batchnorm' }, { type: 'activation', activation: 'relu' }, { type: 'flatten' }, { type: 'dense', units: 3, activation: 'linear' },
);

describe.each(['cpu', 'wasm'])('%s backend against the reference engine', (backend) => {
  beforeAll(async () => { expect(await tf.setBackend(backend)).toBe(true); await tf.ready(); });
  afterAll(() => { expect(tf.getBackend()).toBe(backend); });

  it('computes the same outputs and gradients for a convolutional network', async () => {
    const { ref, fast, X } = make(convNet, 'crossEntropy');
    expect(relErr(await fast.predict(Float32Array.from(X), 7), ref.predict(X))).toBeLessThan(1e-5);
    const rows = Int32Array.from({ length: 9 }, (_, i) => i * 2);
    const l = ref.computeGradients(rows);
    const g = await fast.gradients(rows);
    expect(Math.abs(l - g.loss)).toBeLessThan(1e-5);
    for (const [k, v] of g.grads) expect(relErr(v, ref.model.params.get(k)!.tensor.grad!)).toBeLessThan(2e-5);
    fast.dispose();
  });

  it('is not changed by looking at gradients, and frees everything it allocates', async () => {
    const g = chain([6], { type: 'dense', units: 8, activation: 'tanh' }, { type: 'dropout', rate: 0.4 }, { type: 'batchnorm' }, { type: 'dense', units: 3, activation: 'linear' });
    const before = tf.memory().numTensors;
    const a = make(g, 'crossEntropy').fast, b = make(g, 'crossEntropy').fast;
    for (let i = 0; i < 3; i++) { await a.gradients(Int32Array.of(0, 1, 2)); await a.gradients(Int32Array.of(0, 1, 2), false); a.stepBatch(); b.stepBatch(); }
    expect([...(await a.sync()).flatten()]).toEqual([...(await b.sync()).flatten()]);
    expect(await a.predict(new Float32Array(0))).toHaveLength(0);
    a.dispose(); b.dispose();
    expect(tf.memory().numTensors).toBe(before);
  });

  it.each([[3, 1, 'same'], [3, 2, 'same'], [2, 1, 'same'], [5, 1, 'valid'], [3, 2, 'valid'], [2, 3, 'valid'], [4, 3, 'same']] as const)(
    'convolution gradients with kernel %i, stride %i, %s padding', async (kernel, stride, padding) => {
      const g = chain([8, 9, 2], { type: 'conv2d', filters: 3, kernel: 3, stride: 1, padding: 'same', activation: 'tanh' }, { type: 'conv2d', filters: 3, kernel, stride, padding, activation: 'linear' }, { type: 'globalavgpool' });
      const { ref, fast } = make(g, 'crossEntropy');
      const rows = Int32Array.from([0, 3, 4, 9]);
      ref.computeGradients(rows);
      const got = await fast.gradients(rows);
      for (const [k, v] of got.grads) expect(relErr(v, ref.model.params.get(k)!.tensor.grad!)).toBeLessThan(2e-5);
      fast.dispose();
    });

  it('follows every optimizer, with decay, clipping, L1 and a schedule', async () => {
    for (const { value: kind } of OPTIMIZERS) {
      const optimizer = { ...defaultOptimizer, kind, lr: 0.01, weightDecay: 0.05 };
      expect(await follow(convNet, 'crossEntropy', { optimizer })).toBeLessThan(1e-4);
      expect(await follow(convNet, 'crossEntropy', { optimizer, clip: 'norm', clipLimit: 0.3, l1: 0.002, schedule: 'cosine' })).toBeLessThan(1e-4);
      // Without decay: a clipped gradient and a decay term can cancel, and Adam then amplifies the last float32 digit.
      expect(await follow(convNet, 'crossEntropy', { optimizer: { ...optimizer, weightDecay: 0 }, clip: 'value', clipLimit: 0.01 })).toBeLessThan(1e-4);
    }
  });

  it('follows every loss', async () => {
    const net = (units: number) => chain([4], { type: 'dense', units: 6, activation: 'tanh' }, { type: 'dense', units, activation: 'linear' });
    expect(await follow(net(3), 'crossEntropy')).toBeLessThan(1e-5);
    expect(await follow(net(1), 'binaryCrossEntropy')).toBeLessThan(1e-5);
    expect(await follow(net(1), 'mse')).toBeLessThan(1e-5);
    expect(await follow(net(1), 'huber')).toBeLessThan(1e-5);
    expect(await follow(net(2), 'gaussianNLL')).toBeLessThan(1e-5);
  });

  it('follows every activation', async () => {
    for (const { value: activation } of ACTIVATIONS)
      expect(await follow(chain([3], { type: 'dense', units: 5, activation }, { type: 'dense', units: 3, activation: 'linear' }), 'crossEntropy')).toBeLessThan(1e-4);
  });

  it('follows dropout masks, layer norm, average pooling, skips and concatenation', async () => {
    const g: GraphSpec = {
      output: 'o', nodes: [
        makeNode('input', 'x', [], { shape: [6, 6, 1] }), makeNode('conv2d', 'a', ['x'], { filters: 4, activation: 'silu' }), makeNode('conv2d', 'b', ['a'], { filters: 4, useBias: false }),
        makeNode('add', 's', ['a', 'b']), makeNode('avgpool', 'p', ['s'], { size: 3, stride: 2, padding: 'same' }), makeNode('layernorm', 'l', ['p']),
        makeNode('conv2d', 'c', ['l'], { filters: 2, kernel: 1, activation: 'elu' }), makeNode('concat', 'j', ['l', 'c']), makeNode('flatten', 'f', ['j']),
        makeNode('dropout', 'd', ['f'], { rate: 0.4 }), makeNode('dense', 'o', ['d'], { units: 3, activation: 'linear' }),
      ],
    };
    expect(await follow(g, 'crossEntropy')).toBeLessThan(1e-4);
  });

  it('keeps frozen layers and their optimizer memory still', async () => {
    const { ref, fast } = make(convNet, 'crossEntropy');
    for (let i = 0; i < 2; i++) { ref.stepBatch(); fast.stepBatch(); }
    ref.model.setFrozen('n0', true);
    fast.setFrozen('n0', true);
    for (let i = 0; i < 3; i++) { ref.stepBatch(); fast.stepBatch(); }
    ref.model.setFrozen('n0', false);
    fast.setFrozen('n0', false);
    for (let i = 0; i < 2; i++) { ref.stepBatch(); fast.stepBatch(); }
    expect(relErr((await fast.sync()).flatten(), ref.model.flatten())).toBeLessThan(1e-4);
    fast.dispose();
  });

  it('hands a run over to the reference engine and back', async () => {
    const { ref, fast } = make(convNet, 'crossEntropy');
    for (let i = 0; i < 4; i++) { ref.stepBatch(); fast.stepBatch(); }
    const other = make(convNet, 'crossEntropy');
    other.ref.setState(await fast.getState());
    other.fast.setState(ref.getState());
    for (let i = 0; i < 3; i++) { ref.stepBatch(); other.ref.stepBatch(); other.fast.stepBatch(); }
    expect(relErr(other.ref.model.flatten(), ref.model.flatten())).toBeLessThan(1e-4);
    expect(relErr((await other.fast.sync()).flatten(), ref.model.flatten())).toBeLessThan(1e-4);
    fast.dispose();
    other.fast.dispose();
  });

  it('reports the epoch loss of the reference engine and leaks no tensors', async () => {
    const before = tf.memory().numTensors;
    const { ref, fast, X } = make(convNet, 'crossEntropy', { clip: 'norm' });
    expect(Math.abs((await fast.stepEpoch()).loss - ref.stepEpoch().loss)).toBeLessThan(1e-5);
    const n = tf.memory().numTensors;
    for (let i = 0; i < 3; i++) await fast.stepEpoch();
    await fast.sync();
    await fast.predict(Float32Array.from(X));
    await fast.settle();
    fast.push();
    expect(tf.memory().numTensors).toBe(n);
    fast.dispose();
    expect(tf.memory().numTensors).toBe(before);
  });
});

it('names the layers it cannot run', () => {
  const g = chain([4, 3], { type: 'rnn', cell: 'gru', units: 4 }, { type: 'dense', units: 2 });
  expect(unsupportedNodes(g)).toEqual(['rnn']);
  expect(() => new TfTrainer(g, 0, 'mse', { X: new Float32Array(12), y: [0, 0], n: 1, shape: [4, 3] }, defaultTrain)).toThrow(/cannot run these layers: rnn/);
});
