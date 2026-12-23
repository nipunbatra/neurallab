import { execFile } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { afterAll, describe, expect, it } from 'vitest';
import type { ExportJob } from '../src/export/common';
import { kerasNotes, toKeras } from '../src/export/keras';
import { toPyTorch } from '../src/export/pytorch';
import { toTypeScript } from '../src/export/typescript';
import { decode, diff, encode, merge } from '../src/lib/share';
import { Session, defaultConfig, type LabConfig } from '../src/nn/session';
import { makeNode } from '../src/nn/layers';

const run = promisify(execFile);
const dir = mkdtempSync(join(tmpdir(), 'neurallab-export-'));
afterAll(() => rmSync(dir, { recursive: true }));

const cfg = (data: Partial<LabConfig['data']>, net: Partial<LabConfig['net']>, train: Partial<LabConfig['train']>, rest: Partial<LabConfig> = {}): LabConfig => ({
  ...structuredClone(defaultConfig), ...rest, data: { ...defaultConfig.data, n: 160, ...data }, net: { ...defaultConfig.net, ...net }, train: { ...defaultConfig.train, ...train },
});
const jobOf = (s: Session): ExportJob => ({ title: 'Test', cfg: s.cfg, graph: s.info.graph, loss: s.info.loss, dataset: s.info.dataset });
const adam = defaultConfig.train.optimizer;

describe('the TypeScript export, run by Node, repeats the session digit for digit', () => {
  const cases: Record<string, LabConfig> = {
    'dropout, jitter, batch norm, three classes': cfg({ kind: 'clusters', classes: 3 }, { hidden: [10, 10], dropout: 0.2, norm: 'batch' }, { epochs: 10, batchSize: 16, augment: 0.1 }),
    'early stopping': cfg({ kind: 'moons', noise: 0.5 }, { hidden: [16, 16], activation: 'relu' }, { epochs: 200, earlyStopping: true, patience: 4, optimizer: { ...adam, lr: 0.03 } }),
    'regression with predicted noise': cfg({ kind: 'heteroscedastic' }, { hidden: [12] }, { epochs: 20 }, { loss: 'gaussianNLL' }),
  };
  it.each(Object.entries(cases))('%s', async (name, c) => {
    const s = new Session(c);
    const file = join(dir, `${name.replace(/\W+/g, '-')}.ts`);
    writeFileSync(file, toTypeScript(jobOf(s)));
    const { stdout } = await run(process.execPath, [file]);
    while (!s.done) s.stepEpoch();
    for (const [k, part] of (['train', 'validation', 'test'] as const).entries()) {
      const line = stdout.split('\n').findLast((l) => l.startsWith(part));
      expect(line, stdout).toContain(`loss ${s.evaluate(k as 0 | 1 | 2).loss.toFixed(6)}`);
    }
    if (c.train.earlyStopping) expect(stdout).toMatch(/stopped early/);
  });
});

describe('Python exports', () => {
  it('say where Keras cannot follow, and only then', () => {
    const plain = jobOf(new Session(cfg({ kind: 'moons' }, {}, { optimizer: { ...adam, kind: 'sgd' } })));
    expect(kerasNotes(plain)).toEqual([]);
    expect(toKeras(plain)).not.toContain('Known differences');
    const odd = jobOf(new Session(cfg({ kind: 'moons' }, { norm: 'batch' }, { clip: 'norm', optimizer: { ...adam, kind: 'sgd', weightDecay: 0.1 } })));
    expect(toKeras(odd)).toMatch(/Known differences[\s\S]*unbiased[\s\S]*clips the weight decay/);
  });
  it('refuse a Keras export they cannot do faithfully', () => {
    const graph = { nodes: [makeNode('input', 'x', [], { shape: [4, 4] }), makeNode('attention', 'a', ['x']), makeNode('seqpool', 'p', ['a']), makeNode('dense', 'out', ['p'], { units: 1, activation: 'linear' })], output: 'out' };
    expect(() => toKeras({ ...jobOf(new Session(cfg({}, {}, {}))), graph })).toThrow(/PyTorch export/);
  });
  it('carry every value of the data', () => {
    const j = jobOf(new Session(cfg({ kind: 'moons', n: 40 }, {}, {})));
    const text = toPyTorch(j);
    for (const v of [...j.dataset.X].slice(0, 20)) expect(text).toContain(String(v));
    expect(text).toContain('fitted on training rows only');
  });
});

describe('share links', () => {
  it('rebuild the exact configuration, drawn points and custom graphs included', async () => {
    const s = new Session(cfg({ kind: 'xor' }, { hidden: [3] }, {}));
    const configs: LabConfig[] = [
      defaultConfig,
      cfg({ kind: 'spirals', noise: 0.123456789, seed: 77 }, { hidden: [3, 5, 7], residual: true, dropout: 0.1 }, { schedule: 'cosine', clip: 'norm', clipLimit: 0.7 }, { features: ['x1', 'radius'], scaler: 'minmax', loss: 'auto' }),
      cfg({ kind: 'custom', points: [{ x: 0.5, y: -1.25, c: 1 }, { x: -2, y: 3, c: 0 }] as never }, {}, {}),
      cfg({ kind: 'xor' }, {}, {}, { graph: s.info.graph }),
    ];
    for (const c of configs) expect(merge(defaultConfig, await decode(await encode(diff(c, defaultConfig) ?? {})))).toEqual(c);
  });
  it('reject damaged text instead of loading something else', async () => {
    await expect(decode('not-a-link!!')).rejects.toThrow();
  });
});
