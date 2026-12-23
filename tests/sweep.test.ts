import { describe, expect, it } from 'vitest';
import { PARAMS, cost, differences, paramOf, parseValues, plan, recipeKey } from '../src/experiments/sweep';
import { toRun } from '../src/experiments/record';
import { runSession } from '../src/nn/jobs';
import { Session, defaultConfig } from '../src/nn/session';
import { exportJson, parseExport } from '../src/store/experiments';

describe('sweeps', () => {
  it('covers the grid, one seed of everything first', () => {
    const t = plan(defaultConfig, [{ param: 'lr', values: [0.1, 0.01] }, { param: 'width', values: [2, 4, 8] }], 3);
    expect(t).toHaveLength(18);
    expect(t.slice(0, 6).every((q) => q.seed === 0)).toBe(true);
    expect(new Set(t.map((q) => `${q.values.lr}/${q.values.width}`)).size).toBe(6);
    expect(t[7].config.seed).toBe(defaultConfig.seed + 1);
    expect(t[7].config.data).toEqual(defaultConfig.data);
  });
  it('random search samples distinct settings reproducibly', () => {
    const go = () => plan(defaultConfig, [{ param: 'lr', values: [1, 2, 3, 4] }, { param: 'batch', values: [1, 2, 3, 4] }], 2, { random: 5 });
    expect(go()).toHaveLength(10);
    expect(new Set(go().map((q) => JSON.stringify(q.values))).size).toBe(5);
    expect(go()).toEqual(go());
  });
  it('depth and width combine in either order', () => {
    for (const axes of [['width', 'depth'], ['depth', 'width']]) {
      const t = plan(defaultConfig, axes.map((param) => ({ param, values: [param === 'width' ? 7 : 3] })), 1);
      expect(t[0].config.net.hidden).toEqual([7, 7, 7]);
    }
  });
  it('zero hidden layers stays a linear model whatever the width', () => {
    const t = plan(defaultConfig, [{ param: 'depth', values: [0, 1] }, { param: 'width', values: [2, 8] }], 1);
    expect(t.map((q) => q.config.net.hidden)).toEqual([[], [], [2], [8]]);
    expect(new Session(t[0].config).trainer.model.info.totalParams).toBe(3);
  });
  it('every setting round-trips through its getter and trains', () => {
    for (const p of PARAMS) {
      const v = p.defaults.at(-1)!;
      const c = p.set(structuredClone(defaultConfig), v);
      expect(p.get(c), p.id).toBe(v);
      const s = new Session({ ...c, train: { ...c.train, epochs: 1 } });
      s.stepEpoch();
      expect(Number.isFinite(s.history.at(-1)!.train), p.id).toBe(true);
    }
  });
  it('rejects values outside the allowed range', () => {
    expect(parseValues(paramOf('width'), '4, 2.5').error).toMatch(/whole number/);
    expect(parseValues(paramOf('dropout'), '0.99').error).toMatch(/between/);
    expect(parseValues(paramOf('lr'), 'x').error).toMatch(/not a number/);
    expect(parseValues(paramOf('lr'), '0.1, 0.1, 1e-3').values).toEqual([0.1, 0.001]);
  });
  it('cost grows with width and epochs', () => {
    expect(cost(paramOf('width').set(defaultConfig, 32))).toBeGreaterThan(cost(defaultConfig));
    expect(cost({ ...defaultConfig, train: { ...defaultConfig.train, epochs: 600 } })).toBe(2 * cost(defaultConfig));
  });
  it('lists only the settings that differ and ignores seeds in recipes', () => {
    const [a, b] = plan(defaultConfig, [{ param: 'lr', values: [0.1, 0.01] }], 1).map((t) => t.config);
    expect(differences([a, b])).toEqual([{ path: 'train.optimizer.lr', values: ['0.1', '0.01'] }]);
    expect(recipeKey(a)).toBe(recipeKey({ ...a, seed: 9, train: { ...a.train, seed: 4 } }));
    expect(recipeKey(a)).not.toBe(recipeKey(b));
  });
});

describe('experiment files', () => {
  const cfg = { ...defaultConfig, train: { ...defaultConfig.train, epochs: 5 } };
  const run = toRun(cfg, runSession({ kind: 'session', config: cfg, state: true }), { group: 'g' });
  it('survives export and import, and the restored checkpoint predicts identically', () => {
    const [back] = parseExport(exportJson([run]));
    expect(back).toEqual(JSON.parse(JSON.stringify(run)));
    const s = new Session(back.config);
    s.trainer.setState(back.checkpoints[0].state);
    expect(s.evaluate(1).loss).toBe(run.final.val);
    // Training may continue from the file exactly where the original would have.
    const o = new Session(cfg);
    for (let i = 0; i < 5; i++) o.stepEpoch();
    o.trainer.stepEpoch();
    s.trainer.stepEpoch();
    expect([...s.trainer.model.flatten()]).toEqual([...o.trainer.model.flatten()]);
  });
  it('never contains a test score unless the test set was opened', () => {
    expect(run.final).not.toHaveProperty('test');
    expect(run.testOpenedAt).toBeNull();
  });
  it('refuses foreign or damaged files', () => {
    expect(() => parseExport('nope')).toThrow(/not valid JSON/);
    expect(() => parseExport('{"format":"x"}')).toThrow(/not a NeuralLab/);
    expect(() => parseExport(JSON.stringify({ format: 'neurallab-experiments', version: 99, runs: [] }))).toThrow(/newer version/);
    expect(() => parseExport(JSON.stringify({ format: 'neurallab-experiments', version: 1, runs: [{ id: 'a' }] }))).toThrow(/missing/);
  });
});
