import { describe, expect, it } from 'vitest';
import { Session, defaultConfig, type LabConfig } from '../src/nn/session';
import { TEST, TRAIN } from '../src/data/tabular';
import { Model } from '../src/nn/model';
import { toProbabilities } from '../src/nn/trainer';
import { close } from './helpers';

const cfg = (p: Partial<LabConfig> = {}): LabConfig => ({ ...structuredClone(defaultConfig), ...p });
const run = (s: Session, n: number) => {
  for (let i = 0; i < n && !s.done; i++) s.stepEpoch();
  return s;
};

describe('training sessions', () => {
  it('learns: XOR needs a hidden layer, and a linear model stays near chance', () => {
    const data = { ...defaultConfig.data, kind: 'xor' as const, noise: 0.05 };
    const mlp = run(new Session(cfg({ data })), 150);
    const lin = run(new Session(cfg({ data, net: { ...defaultConfig.net, hidden: [] } })), 150);
    expect(mlp.history.at(-1)!.valMetric).toBeGreaterThan(0.95);
    expect(lin.history.at(-1)!.valMetric).toBeLessThan(0.7);
  });
  it('repeats bit for bit', () => {
    const a = run(new Session(cfg()), 12);
    const b = run(new Session(cfg()), 12);
    expect(a.history).toEqual(b.history);
    expect(a.trainer.model.flatten()).toEqual(b.trainer.model.flatten());
  });
  it('resumes from a checkpoint that went through JSON, dropout and optimizer state included', () => {
    const c = cfg({ net: { ...defaultConfig.net, dropout: 0.3, norm: 'batch' } });
    const a = run(new Session(c), 5);
    a.stepBatch();
    const saved = JSON.parse(JSON.stringify(a.trainer.getState()));
    for (let i = 0; i < 20; i++) a.stepBatch();
    const b = new Session(c);
    b.trainer.setState(saved);
    for (let i = 0; i < 20; i++) b.stepBatch();
    expect(b.trainer.model.flatten()).toEqual(a.trainer.model.flatten());
    expect(b.trainer.model.getState().buffers).toEqual(a.trainer.model.getState().buffers);
  });
  it('early stopping restores the best validation weights', () => {
    const s = run(new Session(cfg({
      data: { ...defaultConfig.data, n: 80, noise: 0.5, labelNoise: 0.2 }, net: { ...defaultConfig.net, hidden: [32, 32], activation: 'relu' },
      train: { ...defaultConfig.train, earlyStopping: true, patience: 15, epochs: 2000 },
    })), 2000);
    expect(s.message).toMatch(/Stopped at epoch/);
    const best = Math.min(...s.history.map((h) => h.val));
    expect(s.evaluate(1).loss).toBeCloseTo(best, 6);
  });
  it('says so when training diverges', () => {
    const s = run(new Session(cfg({
      data: { ...defaultConfig.data, kind: 'polynomial' }, net: { ...defaultConfig.net, activation: 'relu', hidden: [32, 32] },
      train: { ...defaultConfig.train, optimizer: { ...defaultConfig.train.optimizer, kind: 'sgd', lr: 50 } },
    })), 200);
    expect(s.message).toMatch(/diverged/);
  });
  it('never lets test rows influence training', () => {
    const a = run(new Session(cfg()), 10);
    const b = run(new Session(cfg({ data: { ...defaultConfig.data, shift: 'translate', shiftAmount: 1 } })), 10);
    expect(b.trainer.model.flatten()).toEqual(a.trainer.model.flatten());
    expect(a.history.every((h) => h.test === undefined)).toBe(true);
    expect([...a.split(0).idx].every((i) => a.info.dataset.split[i] === TRAIN)).toBe(true);
    expect([...a.split(2).idx].every((i) => a.info.dataset.split[i] === TEST)).toBe(true);
  });
});

describe('what the interface draws is the model state', () => {
  it('the output field equals a fresh forward pass on the same inputs', () => {
    const s = run(new Session(cfg()), 20);
    const snap = s.snapshot(true, 9);
    const m = new Model(s.info.graph);
    snap.params.forEach((p) => m.params.get(p.key)!.tensor.data.set(p.data));
    const D = s.info.domain;
    for (const [r, c] of [[0, 0], [4, 4], [8, 2]]) {
      const raw = Float64Array.of(D.x0 + ((c + 0.5) / 9) * (D.x1 - D.x0), D.y1 - ((r + 0.5) / 9) * (D.y1 - D.y0));
      const x = s.prep.transform(raw);
      // Written out by hand: tanh, tanh, logit.
      const dense = (v: number[], id: string) => {
        const W = m.p(id, 'W');
        const b = m.p(id, 'b');
        return Array.from({ length: W.shape[1] }, (_, j) => v.reduce((t, q, i) => t + q * W.data[i * W.shape[1] + j], b.data[j]));
      };
      const logit = dense(dense(dense([...x], 'h1').map(Math.tanh), 'h2').map(Math.tanh), 'out');
      close([snap.field[(r * 9 + c) * 2 + 1]], [toProbabilities(Float64Array.from(logit), 1, 2)[1]], 1e-6);
    }
  });
  it('unit thumbnails, ablation and weight edits all reach the prediction', () => {
    const s = run(new Session(cfg()), 5);
    const before = s.snapshot(true, 12);
    s.setAblated('h1', [2]);
    const cut = s.snapshot(true, 12);
    const f = cut.fields.find((q) => q.id === 'h1')!;
    const G2 = s.unitSize ** 2;
    expect(f.data.slice(2 * G2, 3 * G2).every((v) => v === 0)).toBe(true);
    expect(cut.field).not.toEqual(before.field);
    s.setAblated('h1', []);
    expect(s.snapshot(true, 12).field).toEqual(before.field);
    s.setParam('out/W', 0, 9);
    expect(s.snapshot(true, 12).field).not.toEqual(before.field);
  });
  it('taking a snapshot does not disturb training', () => {
    const a = new Session(cfg({ net: { ...defaultConfig.net, dropout: 0.2, norm: 'batch' } }));
    const b = new Session(a.cfg);
    for (let i = 0; i < 15; i++) {
      a.stepBatch();
      a.snapshot(false);
      b.stepBatch();
    }
    expect(a.trainer.model.flatten()).toEqual(b.trainer.model.flatten());
  });
  it('a frozen layer keeps its weights while the others move', () => {
    const s = new Session(cfg());
    s.setFrozen('h1', true);
    const w = s.trainer.model.p('h1', 'W').data.slice();
    const o = s.trainer.model.p('out', 'W').data.slice();
    run(s, 5);
    expect(s.trainer.model.p('h1', 'W').data).toEqual(w);
    expect(s.trainer.model.p('out', 'W').data).not.toEqual(o);
  });
  it('regression sessions report uncertainty when asked to model it', () => {
    const s = run(new Session(cfg({ data: { ...defaultConfig.data, kind: 'heteroscedastic', noise: 0.5, n: 600 }, loss: 'gaussianNLL', net: { ...defaultConfig.net, hidden: [16, 16] } })), 200);
    const snap = s.snapshot(true);
    expect(snap.field.length).toBe(480);
    // The noise grows from left to right, and the learned deviation should follow.
    expect(snap.field[240 + 200]).toBeGreaterThan(1.8 * snap.field[240 + 40]);
    const r = s.report(2).regression!;
    expect(r.coverage90!).toBeGreaterThan(0.8);
  });

  it('scores the test set for the current weights, and only while it is open', () => {
    const s = new Session(cfg());
    s.stepEpoch();
    expect(s.snapshot(true).now.test).toBeUndefined();
    s.testOpen = true;
    const at = s.snapshot(false).now;
    expect(at.test).toBeCloseTo(s.evaluate(2).loss, 12);
    const key = [...s.trainer.model.params.keys()][0];
    s.setParam(key, 0, 3);
    expect(s.snapshot(false).now.test).not.toBe(at.test);
    s.testOpen = false;
    expect(s.snapshot(false).now.test).toBeUndefined();
  });
});
