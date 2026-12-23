/** One test for each defect found in review, so none of them can return unnoticed. */
import { beforeAll, describe, expect, it } from 'vitest';
import { fitGaussianNB } from '../src/classical';
import { defaultData, generate, TEST, TRAIN, VAL } from '../src/data/tabular';
import { calibration, classificationReport, prCurve, rocCurve } from '../src/engine/metrics';
import { Tensor } from '../src/engine/tensor';
import { atThreshold, outcomes } from '../src/eval/analysis';
import { toPyTorch } from '../src/export/pytorch';
import { readFileSync } from 'node:fs';
import { LESSONS } from '../src/lessons';
import { defaultConfig, Session, type LabConfig } from '../src/nn/session';
import { checkConfig } from '../src/nn/validate';
import { parseExport } from '../src/store/experiments';
import type { PlayRequest } from '../src/workers/playground.worker';

const cfg = (f?: (c: LabConfig) => void): LabConfig => { const c = structuredClone(defaultConfig); f?.(c); return c; };
const rows = (n: number) => Array.from({ length: n }, (_, i) => ({ x: [Math.sin(i), Math.cos(3 * i)], y: i % 2 }));

describe('fixed data and repeated seeds', () => {
  it('keeps the same test rows for every seed, and still varies the validation rows', () => {
    const at = (seed: number, split: number) => {
      const d = generate({ ...defaultData, kind: 'csv', csvTask: 'classification', points: rows(100), seed });
      return [...d.split].flatMap((s, i) => (s === split ? [i] : []));
    };
    expect(at(7, TEST)).toHaveLength(20);
    expect(at(7, VAL)).toHaveLength(20);
    for (let s = 0; s < 12; s++) expect(at(s, TEST)).toEqual(at(7, TEST));
    expect(at(8, VAL)).not.toEqual(at(7, VAL));
    expect(new Set([...at(8, TRAIN), ...at(8, VAL), ...at(8, TEST)]).size).toBe(100);
  });
});

describe('scores that are not numbers', () => {
  const y = Float64Array.of(0, 1, 0, 1);
  const P = new Float64Array(8).fill(NaN);
  it('ends with an unavailable curve, not an endless loop', () => {
    expect(rocCurve(y, P, 2, 1)).toEqual({ x: [], y: [], auc: NaN });
    expect(prCurve(y, P, 2, 1)).toEqual({ x: [], y: [], auc: NaN });
    expect(calibration(y, P, 2).ece).toBeNaN();
    expect(classificationReport(y, P, 2).auc).toBeNaN();
  });
  it('naive Bayes stays finite when every feature is constant', () => {
    const m = fitGaussianNB(new Float64Array(6).fill(3), 1, Float64Array.of(0, 1, 0, 1, 0, 1), 2);
    expect([...m.proba(Float64Array.of(3))]).toEqual([0.5, 0.5]);
  });
});

describe('backpropagation', () => {
  it('accumulates in leaves across calls without repeating earlier sweeps', () => {
    const x = new Tensor([2], [1], true);
    const y = x.mul(x);
    y.backward(); expect(x.grad![0]).toBe(4);
    y.backward(); expect(x.grad![0]).toBe(8);
  });
});

describe('checkpoints', () => {
  it('refuses weights saved with a different number of examples', () => {
    const a = new Session(cfg()); a.stepEpoch();
    const b = new Session(cfg((c) => { c.data.n = 500; }));
    expect(() => b.restore(a.capture().state)).toThrow(/240 training examples, but there are 300/);
  });
  it('goes back in time: curve, patience and interventions included', () => {
    const s = new Session(cfg((c) => { c.train.earlyStopping = true; }));
    s.stepEpoch(); s.setAblated('h2', [0, 1]); s.setFrozen('h1', true);
    const k = s.capture();
    s.setAblated('h2', []); s.setFrozen('h1', false);
    s.stepEpoch(); s.stepEpoch();
    s.restore(k.state, k);
    expect(s.history.map((h) => h.epoch)).toEqual([0, 1]);
    expect(s.capture().now).toEqual(k.now);
    s.stepEpoch();
    expect(s.history.map((h) => h.epoch)).toEqual([0, 1, 2]);
    expect(s.capture()).toMatchObject({ frozen: ['h1'], ablated: { h2: [0, 1] } });
  });
  it('drops the overshoot when training continues after early stopping', () => {
    const s = new Session(cfg((c) => { c.data.n = 60; c.data.noise = 0.6; c.train.earlyStopping = true; c.train.patience = 5; c.train.optimizer.lr = 0.05; }));
    while (!s.done) s.stepEpoch();
    expect(s.message).toMatch(/Restored/);
    s.done = false; s.stepEpoch();
    const e = s.history.map((h) => h.epoch);
    expect(e).toEqual([...new Set(e)].sort((a, b) => a - b));
  });
  it('saves test loss with the loss the network was trained on', () => {
    const s = new Session(cfg((c) => { c.data.kind = 'line'; c.loss = 'gaussianNLL'; }));
    s.testOpen = true;
    expect(s.capture().now.test).toBe(s.evaluate(2).loss);
  });
});

describe('the playground worker', () => {
  type Reply = { type: string; version: number; [k: string]: unknown };
  const replies: Reply[] = [];
  const send = (m: PlayRequest) => (self as unknown as { onmessage(e: { data: PlayRequest }): void }).onmessage({ data: m });
  beforeAll(async () => {
    (globalThis as { self?: unknown }).self = { postMessage: (m: Reply) => replies.push(m) };
    await import('../src/workers/playground.worker');
  });
  it('forgets the old network when new settings cannot be built, and answers whoever is waiting', () => {
    send({ type: 'configure', version: 1, config: cfg() });
    send({ type: 'stepEpoch' });
    replies.length = 0;
    send({ type: 'configure', version: 2, config: cfg((c) => { c.data.valFrac = 0.5; c.data.testFrac = 0.5; }) });
    expect(replies).toHaveLength(1);
    expect(replies[0]).toMatchObject({ type: 'error', version: 2, empty: true });
    send({ type: 'stepEpoch' });
    expect(replies).toHaveLength(1);
    send({ type: 'capture', rpc: 9 });
    expect(replies[1]).toMatchObject({ type: 'rpc', rpc: 9, value: undefined });
  });
  it('stops when a checkpoint is restored during training', async () => {
    send({ type: 'configure', version: 3, config: cfg() });
    send({ type: 'stepEpoch' });
    send({ type: 'capture', rpc: 10 });
    const saved = replies[replies.length - 1].value as { state: never };
    send({ type: 'ack' }); send({ type: 'play' }); send({ type: 'ack' });
    send({ type: 'restore', ...saved });
    const last = replies[replies.length - 1] as unknown as { running: boolean; snapshot: { epoch: number } };
    expect(last).toMatchObject({ running: false, snapshot: { epoch: 1 } });
    const count = replies.length;
    send({ type: 'ack' });
    await new Promise((r) => setTimeout(r, 150));
    expect(replies).toHaveLength(count);
  });
});

describe('files and links from outside', () => {
  it('accepts every configuration the app itself makes', () => {
    for (const c of [defaultConfig, ...LESSONS.flatMap((l) => l.open.config ?? [])]) expect(checkConfig(JSON.parse(JSON.stringify(c)))).toBeTruthy();
    const runs = parseExport(readFileSync('public/examples/experiments.json', 'utf8'));
    expect(runs.length).toBeGreaterThan(3);
    for (const r of runs) for (const k of r.checkpoints) new Session(r.config).restore(k.state);
  });
  it.each([
    [{ data: { kind: 'bad' } }, /dataset/], [{ data: { n: 'many' } }, /number of points/], [{ data: { valFrac: 7 } }, /valFrac/], [{ data: null }, /structure/], [{ train: 3 }, /structure/], [[], /format/], ['x', /format/],
    [{ net: { hidden: [1e9] } }, /layer width/], [{ net: { activation: 'magic' } }, /activation/], [{ train: { batchSize: 0 } }, /batch size/], [{ train: { optimizer: { kind: 'sgdd' } } }, /optimizer/],
    [{ graph: { nodes: [{ id: 'a', type: 'nope', inputs: [] }], output: 'a' } }, /graph/], [{ features: ['x9'] }, /input/], [{ data: { kind: 'csv' } }, /data points/],
    [{ data: { kind: 'csv', points: [{ x: [1, 2], y: 0 }, { x: [1], y: 0 }] } }, /data points/], [{ data: { kind: 'custom', points: [{ x: [1, 2], y: 0.5 }] } }, /target/],
  ])('explains what is wrong with %j', (bad, why) => { expect(() => checkConfig(bad)).toThrow(why); });
  it('rejects a run without scores or with a damaged checkpoint', () => {
    const file = (r: object) => JSON.stringify({ format: 'neurallab-experiments', version: 1, runs: [r] });
    const good = { id: 'a', name: 'A', config: defaultConfig, history: [], final: { train: 1, val: null }, checkpoints: [] };
    expect(parseExport(file(good))[0].final.val).toBeNaN();
    expect(() => parseExport(file({ ...good, final: undefined }))).toThrow(/final scores/);
    expect(() => parseExport(file({ ...good, checkpoints: [{ state: {} }] }))).toThrow(/damaged checkpoint/);
    expect(() => parseExport(file({ ...good, history: [{ epoch: 'one' }] }))).toThrow(/text where a number/);
  });
});

describe('decision threshold', () => {
  it('uses one answer, one confidence and one error everywhere', () => {
    const s = new Session(cfg()); s.stepEpoch();
    const r = s.report(1);
    const o = outcomes(r, 2, 0.8), t = atThreshold(r.y, r.P!, 0.8);
    expect(o.filter((q) => q.err).length).toBe(t.fp + t.fn);
    o.forEach((q, i) => { expect(q.err).toBe(q.pred === q.y ? 0 : 1); expect(q.conf).toBe(r.P![2 * i + q.pred]); });
    expect(o.some((q) => q.conf < 0.5)).toBe(true);
  });
});

describe('exported PyTorch code', () => {
  it('does not restore a best state that never existed', () => {
    const c = cfg((q) => { q.data.valFrac = 0; q.train.earlyStopping = true; });
    const s = new Session(c);
    expect(toPyTorch({ title: 't', cfg: c, graph: s.info.graph, loss: s.info.loss, dataset: s.info.dataset })).toContain('elif best_state is not None and');
  });
});
