import { describe, expect, it } from 'vitest';
import { DATASETS, TEST, TRAIN, VAL, applyScaler, defaultData, fitScaler, generate, taskOf } from '../src/data/tabular';
import { guessTask, parseCsv, tableToConfig, toCsv } from '../src/data/csv';
import { prepare } from '../src/nn/session';
import { close } from './helpers';

describe('datasets', () => {
  it.each(DATASETS.map((d) => d.kind))('%s: finite, correctly sized, repeatable, and split exactly', (kind) => {
    const c = { ...defaultData, kind, n: 203, valFrac: 0.2, testFrac: 0.3 };
    const a = generate(c);
    const b = generate(c);
    expect(a.X).toEqual(b.X);
    expect(a.y).toEqual(b.y);
    expect(a.split).toEqual(b.split);
    expect(a.X.every(Number.isFinite) && a.y.every(Number.isFinite)).toBe(true);
    expect(a.X.length).toBe(203 * a.d);
    const count = (s: number) => a.split.filter((v) => v === s).length;
    expect([count(TRAIN), count(VAL), count(TEST)]).toEqual([203 - 41 - 61, 41, 61]);
    expect(generate({ ...c, seed: 8 }).X).not.toEqual(a.X);
    if (taskOf(c) === 'classification') expect(new Set(a.y).size).toBe(a.classes);
  });
  it('meets the requested class balance', () => {
    const d = generate({ ...defaultData, n: 500, balance: 0.8 });
    expect(d.y.filter((v) => v === 0).length).toBe(400);
  });
  it('label noise touches training rows only, and records which', () => {
    const a = generate({ ...defaultData, n: 1000 });
    const b = generate({ ...defaultData, n: 1000, labelNoise: 0.3 });
    let flips = 0;
    for (let i = 0; i < 1000; i++) {
      expect(a.y[i] !== b.y[i]).toBe(!!b.flipped[i]);
      if (b.flipped[i]) {
        flips++;
        expect(b.split[i]).toBe(TRAIN);
      }
    }
    expect(flips / 600).toBeCloseTo(0.3, 1);
  });
  it.each(['translate', 'rotate', 'scale', 'noise'] as const)('%s shift moves test rows and nothing else', (shift) => {
    const a = generate(defaultData);
    const b = generate({ ...defaultData, shift, shiftAmount: 0.6 });
    for (let i = 0; i < a.n; i++) {
      const moved = a.X[2 * i] !== b.X[2 * i] || a.X[2 * i + 1] !== b.X[2 * i + 1];
      expect(moved).toBe(a.split[i] === TEST);
    }
  });
  it('extra dimensions leave the informative ones untouched', () => {
    const a = generate(defaultData);
    const b = generate({ ...defaultData, dims: 6 });
    expect(b.d).toBe(6);
    for (let i = 0; i < a.n; i++) expect(b.X[i * 6]).toBe(a.X[i * 2]);
  });
});

describe('preprocessing', () => {
  it('fits on training rows only: corrupting test rows changes nothing', () => {
    const base = prepare({ data: { ...defaultData, shift: 'none' }, features: ['x1', 'x2'], scaler: 'standard' });
    const moved = prepare({ data: { ...defaultData, shift: 'translate', shiftAmount: 1 }, features: ['x1', 'x2'], scaler: 'standard' });
    expect(moved.scaler).toEqual(base.scaler);
    const tr = base.idx[0];
    let m = 0;
    let v = 0;
    for (const i of tr) m += base.X[2 * i] / tr.length;
    for (const i of tr) v += (base.X[2 * i] - m) ** 2 / tr.length;
    close([m, v], [0, 1], 1e-10);
  });
  it('min–max scaling maps the training range onto [−1, 1]', () => {
    const X = Float64Array.of(0, 10, 4, 20, 2, 40);
    const s = fitScaler('minmax', X, 2);
    close(applyScaler(s, X), [-1, -1, 1, -1 / 3, 0, 1], 1e-12);
  });
  it('a constant column does not divide by zero', () => {
    const X = Float64Array.of(1, 5, 2, 5);
    expect(applyScaler(fitScaler('standard', X, 2), X).every(Number.isFinite)).toBe(true);
  });
});

describe('CSV', () => {
  it('reads quotes, embedded commas and newlines, and CRLF', () => {
    const t = parseCsv('name,"a, b",label\r\n"x ""q""",1,yes\r\n"two\nlines",2,no\r\n');
    expect(t.header).toEqual(['name', 'a, b', 'label']);
    expect(t.rows).toEqual([['x "q"', '1', 'yes'], ['two\nlines', '2', 'no']]);
  });
  it('detects semicolons and a missing header', () => {
    const t = parseCsv('1;2;0\n3;4;1\n');
    expect(t.header).toEqual(['column 1', 'column 2', 'column 3']);
    expect(t.rows.length).toBe(2);
  });
  it('round-trips through export', () => {
    const t = parseCsv(toCsv(['a', 'b,c'], [[1, 'x"y'], [2, 'z']]));
    expect(t).toEqual({ header: ['a', 'b,c'], rows: [['1', 'x"y'], ['2', 'z']] });
  });
  it('builds a dataset with named classes, and explains bad columns', () => {
    const t = parseCsv('w,h,kind\n1,2,cat\n2,3,dog\n3,1,cat\n4,4,dog\n');
    expect(guessTask(t, 2)).toBe('classification');
    const d = generate(tableToConfig(t, [0, 1], 2, 'classification', { ...defaultData, valFrac: 0, testFrac: 0.25 }));
    expect(d.classNames).toEqual(['cat', 'dog']);
    expect([...d.y]).toEqual([0, 1, 0, 1]);
    expect(() => tableToConfig(t, [2], 0, 'regression', defaultData)).toThrow(/"kind" has empty or non-numeric/);
  });
});
