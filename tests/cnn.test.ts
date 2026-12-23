import { gunzipSync } from 'node:zlib';
import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import * as tf from '@tensorflow/tfjs-core';
import { FILTERS, centreDigit, dab, filterImage, resizeFilter, shiftImage } from '../src/cnn/images';
import { buildCnn, convStep, defaultNet, fieldSize, matchingWidth, plan, receptiveField, type CnnNet, type Volume } from '../src/cnn/net';
import { defaultCnnConfig, type CnnSnap } from '../src/cnn/config';
import { CnnTask } from '../src/cnn/task';
import { parseDigits, type Digits } from '../src/data/digits';
import { RNG } from '../src/engine/rng';
import { Tensor } from '../src/engine/tensor';
import { analyzeGraph } from '../src/nn/layers';
import { Model } from '../src/nn/model';
import { verifyBackend } from '../src/nn/tf/backend';
import type { BackendReport } from '../src/nn/tf/types';

const wide: CnnNet = { ...defaultNet, norm: true, blocks: [{ filters: 3, kernel: 5, stride: 2, padding: 'same', pool: 'avg' }, { filters: 4, kernel: 3, stride: 1, padding: 'valid', pool: 'none' }] };

describe('network geometry', () => {
  it('counts parameters and matches the dense network to them', () => {
    const p = plan(defaultNet, 28);
    expect(p.info.totalParams).toBe(9 * 8 + 8 + 9 * 8 * 16 + 16 + 784 * 10 + 10);
    expect(p.denseInfo.totalParams).toBe(785 * p.width + (p.width + 1) * 10);
    for (const target of [900, 5000, 9098, 40000]) {
      const count = (h: number) => 785 * h + (h + 1) * 10;
      const w = matchingWidth(target, 784);
      for (const other of [w - 1, w + 1]) if (other > 0) expect(Math.abs(count(w) - target)).toBeLessThanOrEqual(Math.abs(count(other) - target));
    }
    expect(plan(defaultNet, 28, 64).width).toBe(64);
  });

  it('reports a kernel that does not fit instead of throwing', () => {
    const p = plan({ ...defaultNet, blocks: [...defaultNet.blocks, ...defaultNet.blocks].map((b) => ({ ...b, kernel: 5, padding: 'valid' as const })).slice(0, 3) }, 14);
    expect(p.info.ok).toBe(false);
    expect(p.info.errors.length).toBeGreaterThan(0);
  });

  it('gives textbook receptive field sizes', () => {
    const g = buildCnn(defaultNet, 28);
    expect(['conv1', 'pool1', 'conv2', 'pool2'].map((id) => fieldSize(g, id))).toEqual([3, 4, 8, 10]);
    expect(receptiveField(g, 'out', 0, 0)).toEqual({ r0: 0, r1: 27, c0: 0, c1: 27 });
  });

  it.each([['default', defaultNet], ['strided, valid, average pooling', wide]])('receptive field equals the pixels that change the output (%s)', (_, net) => {
    const size = 14;
    const g = buildCnn({ ...net, activation: 'tanh', blocks: net.blocks.map((b) => ({ ...b, pool: b.pool === 'max' ? 'avg' as const : b.pool })) }, size);
    const m = new Model(g, 4);
    const r = new RNG(1);
    const base = Float64Array.from({ length: size * size }, () => r.normal());
    const run = (x: Float64Array) => {
      const v: Record<string, Tensor> = {};
      m.forward(new Tensor(x, [1, size, size, 1]), { hook: (id, site, t) => { if (site === 'out') v[id] = t; } });
      return v;
    };
    const ref = run(base);
    const at: [string, number, number][] = g.nodes.filter((n) => /conv|pool|act|norm/.test(n.id)).flatMap((n) => {
      const [h, w] = analyzeGraph(g).nodes[n.id].shape!;
      return [[n.id, 0, w - 1], [n.id, h >> 1, w >> 1]] as [string, number, number][];
    });
    const seen = at.map(() => new Set<number>());
    for (let i = 0; i < base.length; i++) {
      const x = base.slice();
      x[i] += 0.5;
      const v = run(x);
      at.forEach(([id, row, col], k) => {
        const [, , W, C] = ref[id].shape;
        for (let c = 0; c < C; c++) if (Math.abs(v[id].data[(row * W + col) * C + c] - ref[id].data[(row * W + col) * C + c]) > 1e-13) seen[k].add(i);
      });
    }
    at.forEach(([id, row, col], k) => {
      const f = receptiveField(g, id, row, col);
      const want: number[] = [];
      for (let y = Math.max(0, f.r0); y <= Math.min(size - 1, f.r1); y++) for (let x = Math.max(0, f.c0); x <= Math.min(size - 1, f.c1); x++) want.push(y * size + x);
      expect([...seen[k]].sort((a, b) => a - b)).toEqual(want);
    });
  });

  it.each([['same', 1], ['same', 2], ['valid', 1], ['valid', 2]] as const)('worked convolution matches the network with %s padding and stride %i', (padding, stride) => {
    const g = buildCnn({ ...defaultNet, blocks: [{ filters: 3, kernel: 3, stride: 1, padding: 'same', pool: 'none' }, { filters: 4, kernel: 5, stride, padding, pool: 'none' }] }, 14);
    const m = new Model(g, 9);
    const r = new RNG(2);
    const vol: Record<string, Volume> = {};
    m.forward(new Tensor(Float64Array.from({ length: 196 }, () => r.uniform()), [1, 14, 14, 1]), { hook: (id, site, t) => { vol[`${id}:${site}`] = { shape: t.shape.slice(1), data: t.data }; } });
    const node = g.nodes.find((n) => n.id === 'conv2')!;
    const W = m.params.get('conv2/W')!.tensor;
    const b = m.params.get('conv2/b')!.tensor.data;
    const [H, Wd, C] = vol['conv2:pre'].shape;
    for (const [row, col, ch] of [[0, 0, 0], [H - 1, Wd - 1, 3], [H >> 1, 1, 2]]) {
      const s = convStep(vol['conv1:out'], { shape: W.shape, data: W.data }, b, node, row, col, ch);
      expect(s.value).toBeCloseTo(vol['conv2:pre'].data[(row * Wd + col) * C + ch], 10);
      expect(s.padded.some(Boolean)).toBe(padding === 'same' && (row === 0 || row === H - 1 || (stride === 1 && col < 2)));
    }
  });
});

describe('image operations', () => {
  it('centres a drawing by mass and fits it to 20 pixels', () => {
    let px: Float32Array = new Float32Array(784);
    for (let i = 0; i < 9; i++) px = dab(px, 28, 4 + i, 5, 1);
    const out = centreDigit(px)!;
    let m = 0, my = 0, mx = 0, r0 = 28, r1 = 0;
    out.forEach((v, i) => { const r = Math.floor(i / 28); m += v; my += v * (r + 0.5); mx += v * ((i % 28) + 0.5); if (v > 0.1) { r0 = Math.min(r0, r); r1 = Math.max(r1, r); } });
    expect(Math.abs(my / m - 14)).toBeLessThan(0.3);
    expect(Math.abs(mx / m - 14)).toBeLessThan(0.3);
    expect(Math.abs(r1 - r0 + 1 - 20)).toBeLessThanOrEqual(2);
    expect(centreDigit(new Float32Array(784))).toBeNull();
  });
  it('erases what it drew', () => {
    const px = dab(new Float32Array(784), 28, 10, 10, 2);
    expect(Math.max(...px)).toBe(1);
    expect(Math.max(...dab(px, 28, 10, 10, 5, true))).toBe(0);
  });
  it('shifts by whole pixels and loses what leaves', () => {
    const px = Float32Array.from({ length: 9 }, (_, i) => i + 1);
    expect([...shiftImage(px, 3, 1, 0)]).toEqual([0, 1, 2, 0, 4, 5, 0, 7, 8]);
    expect([...shiftImage(px, 3, 0, -1)]).toEqual([4, 5, 6, 7, 8, 9, 0, 0, 0]);
  });
  it('filters like a convolutional layer, without flipping', () => {
    const px = Float32Array.from({ length: 25 }, (_, i) => (i % 5 >= 2 ? 1 : 0)); // ink from column 2 on
    const sobel = FILTERS.find((f) => f.id === 'sobelx')!;
    expect(filterImage(px, 5, sobel.w, 3)[11]).toBe(4);
    expect([...filterImage(px, 5, FILTERS[0].w, 3)]).toEqual([...px]);
    const big = resizeFilter(sobel.w, 3, 5);
    expect([...filterImage(px, 5, big, 5)]).toEqual([...filterImage(px, 5, sobel.w, 3)]);
    expect(resizeFilter(big, 5, 3)).toEqual(sobel.w);
  });
});

describe('training task', () => {
  let digits: Digits;
  let engine: BackendReport;
  beforeAll(async () => {
    digits = parseDigits(new Uint8Array(gunzipSync(readFileSync('public/data/digits.bin'))));
    engine = await verifyBackend('wasm');
    expect(engine.accepted).toBe(true);
    expect(engine.gpu).toBe(false);
  });
  const run = async (t: CnnTask) => { while (!(await t.step())); };

  it('learns digits better than a dense network with as many parameters', async () => {
    const t = await new CnnTask({ ...defaultCnnConfig, epochs: 5 }, digits, engine, []).init();
    await run(t);
    const s = await t.snapshot(true);
    expect(s.epoch).toBe(5);
    expect(s.history).toHaveLength(6);
    expect(s.now.cnn.accuracy).toBeGreaterThan(0.93);
    expect(s.now.cnn.accuracy).toBeGreaterThan(s.now.dense.accuracy + 0.02);
    // The reference engine agrees with the accelerated one on the image being inspected.
    expect(Math.abs(Math.max(...s.probs.cnn) - s.judged.cnn.confidence[0])).toBeLessThan(1e-4);
    expect(Math.abs(Math.max(...s.probs.dense) - s.judged.dense.confidence[0])).toBeLessThan(1e-4);
    const st = s.static!;
    expect(s.judged.cnn.pred.reduce((n, p, i) => n + (p === st.valY[i] ? 1 : 0), 0) / 1000).toBeCloseTo(s.now.cnn.accuracy, 10);
    t.dispose();
  }, 60_000);

  it('answers requests from the page, undoes edits and releases its tensors', async () => {
    const before = tf.memory().numTensors;
    const t = await new CnnTask({ ...defaultCnnConfig, size: 14, train: 600, epochs: 3 }, digits, engine, []).init();
    await run(t);
    const s0 = await t.snapshot(false);
    const still = (await t.call('shift', [0, 0])) as { cnn: number; dense: number; n: number };
    expect(still).toEqual({ n: 1000, step: s0.step, cnn: s0.now.cnn.accuracy, dense: s0.now.dense.accuracy });
    expect(((await t.call('shift', [5, 0])) as { cnn: number }).cnn).toBeLessThan(still.cnn);
    await t.call('weights', ['conv1/W', Array.from({ length: 72 }, (_, i) => [i, 0])]);
    const s1 = (await t.snapshot(false)) as CnnSnap;
    expect(s1.before).toEqual(s0.now.cnn);
    expect(s1.now.cnn.accuracy).toBeLessThan(0.3);
    expect(s1.now.dense).toEqual(s0.now.dense);
    await t.call('undo', []);
    const s2 = await t.snapshot(false);
    expect(s2.now.cnn).toEqual(s0.now.cnn);
    expect(s2.before).toBeNull();
    await t.call('image', [new Float32Array(196), null]);
    expect((await t.snapshot(false)).label).toBeNull();
    await expect(t.call('image', [new Float32Array(5), null])).rejects.toThrow(/size/);
    const test = (await t.call('test', [])) as { n: number };
    expect(test.n).toBe(1000);
    t.dispose();
    expect(tf.memory().numTensors).toBe(before);
  }, 60_000);

  it('remembers the accuracy just before the first edit, also in the middle of an epoch', async () => {
    const t = await new CnnTask({ ...defaultCnnConfig, size: 14, train: 600, epochs: 3 }, digits, engine, []).init();
    const start = (await t.snapshot(false)).now;
    await t.step();
    const W = (await t.snapshot(false)).params['conv1/W'].data;
    const flip = (k: number) => t.call('weights', ['conv1/W', Array.from(W, (v, i) => [i, k * v])]);
    await flip(-1); await flip(1);
    const s = (await t.snapshot(false)) as CnnSnap;
    expect(s.progress).toBeGreaterThan(0);
    expect(s.before).not.toEqual(start.cnn);
    expect(s.now.cnn).toEqual(s.before);
    // Coming to rest scores the current weights.
    await t.call('batch', []);
    const a = (await t.snapshot(false)).now;
    await t.rest();
    expect((await t.snapshot(false)).now).toEqual(a);
    expect(a.dense).not.toEqual(start.dense);
    t.dispose();
  }, 60_000);

  it('keeps the validation images fixed when the training size changes', async () => {
    const a = await new CnnTask({ ...defaultCnnConfig, size: 14, train: 500 }, digits, engine, []).init();
    const b = await new CnnTask({ ...defaultCnnConfig, size: 14, train: 2000 }, digits, engine, []).init();
    expect((await a.snapshot(true)).static!.valX).toEqual((await b.snapshot(true)).static!.valX);
    a.dispose();
    b.dispose();
  });
});
