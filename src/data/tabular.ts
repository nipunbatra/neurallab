/**
 * Synthetic and user-supplied tabular datasets, seeded splits, controlled
 * corruption, distribution shift, and preprocessing fitted on training rows only.
 */
import { RNG } from '../engine/rng';

export type Task = 'classification' | 'regression';
export type SplitId = 0 | 1 | 2;
export const TRAIN = 0;
export const VAL = 1;
export const TEST = 2;
export const SPLIT_NAMES = ['Training', 'Validation', 'Test'] as const;

export type DatasetKind =
  | 'linear' | 'xor' | 'moons' | 'circles' | 'spirals' | 'gaussians' | 'clusters' | 'imbalance' | 'overlap' | 'checker'
  | 'line' | 'polynomial' | 'sinusoid' | 'piecewise' | 'step' | 'heteroscedastic'
  | 'custom' | 'csv';

export interface DatasetInfo {
  kind: DatasetKind;
  label: string;
  task: Task;
  about: string;
  classes?: number;
}

export const DATASETS: DatasetInfo[] = [
  { kind: 'linear', label: 'Linearly separable', task: 'classification', classes: 2, about: 'Two blobs a straight line can divide.' },
  { kind: 'xor', label: 'XOR', task: 'classification', classes: 2, about: 'Opposite quadrants share a class. No single line works.' },
  { kind: 'moons', label: 'Two moons', task: 'classification', classes: 2, about: 'Interlocking crescents.' },
  { kind: 'circles', label: 'Concentric circles', task: 'classification', classes: 2, about: 'One class surrounds the other.' },
  { kind: 'spirals', label: 'Spirals', task: 'classification', classes: 2, about: 'Arms wound around each other, one for each class. Needs width or depth.' },
  { kind: 'gaussians', label: 'Gaussian mixture', task: 'classification', classes: 2, about: 'Each class is several blobs with different covariances.' },
  { kind: 'clusters', label: 'Many classes', task: 'classification', classes: 4, about: 'Blobs arranged around a ring, one class each.' },
  { kind: 'imbalance', label: 'Class imbalance', task: 'classification', classes: 2, about: 'One class is rare. Accuracy alone misleads.' },
  { kind: 'overlap', label: 'Overlapping classes', task: 'classification', classes: 2, about: 'Even the ideal classifier makes mistakes here.' },
  { kind: 'checker', label: 'Checkerboard', task: 'classification', classes: 2, about: 'XOR repeated on a 4 by 4 grid.' },
  { kind: 'line', label: 'Linear function', task: 'regression', about: 'A straight line plus noise.' },
  { kind: 'polynomial', label: 'Cubic polynomial', task: 'regression', about: 'A smooth curve with two turns.' },
  { kind: 'sinusoid', label: 'Sinusoid', task: 'regression', about: 'Periodic, so extrapolation is hard.' },
  { kind: 'piecewise', label: 'Piecewise linear', task: 'regression', about: 'Continuous with sharp corners.' },
  { kind: 'step', label: 'Discontinuous', task: 'regression', about: 'Jumps that smooth models must blur.' },
  { kind: 'heteroscedastic', label: 'Uneven noise', task: 'regression', about: 'The noise grows from left to right.' },
];

export type ShiftKind = 'none' | 'translate' | 'rotate' | 'scale' | 'noise' | 'prior';
export const SHIFTS: { value: ShiftKind; label: string }[] = [
  { value: 'none', label: 'None' },
  { value: 'translate', label: 'Translate inputs' },
  { value: 'rotate', label: 'Rotate inputs' },
  { value: 'scale', label: 'Rescale inputs' },
  { value: 'noise', label: 'Extra input noise' },
  { value: 'prior', label: 'Class proportions' },
];

export interface DataConfig {
  kind: DatasetKind;
  n: number;
  noise: number; // 0..1
  seed: number;
  classes: number;
  dims: number; // total input dimensions; extra ones carry no signal
  balance: number; // fraction of examples in class 0 (binary only)
  outliers: number; // fraction
  labelNoise: number; // fraction of training labels flipped
  valFrac: number;
  testFrac: number;
  shift: ShiftKind;
  shiftAmount: number; // 0..1
  points?: { x: number[]; y: number }[]; // custom / csv
  names?: string[];
  classNames?: string[];
  targetName?: string;
  csvTask?: Task;
}

export const defaultData: DataConfig = {
  kind: 'moons', n: 400, noise: 0.2, seed: 7, classes: 3, dims: 2, balance: 0.5, outliers: 0, labelNoise: 0,
  valFrac: 0.2, testFrac: 0.2, shift: 'none', shiftAmount: 0.5,
};

export interface Dataset {
  task: Task;
  X: Float64Array; // row-major n × d
  y: Float64Array; // class index or value
  n: number;
  d: number;
  classes: number; // 0 for regression
  split: Uint8Array;
  flipped: Uint8Array; // label was corrupted
  outlier: Uint8Array;
  names: string[];
  classNames: string[];
  targetName: string;
}

export const taskOf = (c: DataConfig): Task =>
  c.kind === 'csv' || c.kind === 'custom'
    ? c.csvTask ?? 'classification'
    : DATASETS.find((d) => d.kind === c.kind)!.task;

type Gen = (label: number, r: RNG, noise: number, classes: number) => [number, number];

const CLASS_GEN: Partial<Record<DatasetKind, Gen>> = {
  linear: (k, r, s) => {
    const sd = 0.45 + s * 1.1;
    const sgn = k === 0 ? -1 : 1;
    return [sgn * 1.55 + r.normal(0, sd), sgn * 1.15 + r.normal(0, sd)];
  },
  xor: (k, r, s) => {
    const sx = r.next() < 0.5 ? -1 : 1;
    const sy = k === 0 ? sx : -sx;
    return [sx * r.uniform(0.25, 3) + r.normal(0, s * 0.9), sy * r.uniform(0.25, 3) + r.normal(0, s * 0.9)];
  },
  moons: (k, r, s) => {
    const t = Math.PI * r.next();
    const x = k === 0 ? Math.cos(t) : 1 - Math.cos(t);
    const y = k === 0 ? Math.sin(t) : 0.5 - Math.sin(t);
    return [(x - 0.5) * 1.9 + r.normal(0, s * 0.9), (y - 0.25) * 2.4 + r.normal(0, s * 0.9)];
  },
  circles: (k, r, s) => {
    const t = 2 * Math.PI * r.next();
    const rad = (k === 0 ? 1.0 : 2.5) + r.normal(0, s * 1.1);
    return [rad * Math.cos(t), rad * Math.sin(t)];
  },
  spirals: (k, r, s, K) => {
    const u = Math.sqrt(r.uniform(0.01, 1));
    const t = u * 3.1 * Math.PI + (2 * Math.PI * k) / K;
    const rad = 0.2 + 2.9 * u;
    return [rad * Math.cos(t) + r.normal(0, s * 0.55), rad * Math.sin(t) + r.normal(0, s * 0.55)];
  },
  gaussians: (k, r, s) => {
    const comps = k === 0
      ? [[-1.7, 1.3, 0.75, 0.3, 0.6], [1.6, -1.5, 0.35, 0.7, -0.3]]
      : [[1.5, 1.4, 0.4, 0.75, 0.5], [-1.5, -1.6, 0.8, 0.35, -0.4], [0, 0, 0.3, 0.3, 0]];
    const c = comps[r.int(comps.length)];
    const g = 0.6 + s * 1.6;
    const a = r.normal(0, c[2] * g);
    const b = r.normal(0, c[3] * g);
    return [c[0] + a * Math.cos(c[4]) - b * Math.sin(c[4]), c[1] + a * Math.sin(c[4]) + b * Math.cos(c[4])];
  },
  clusters: (k, r, s, K) => {
    const t = (2 * Math.PI * k) / K + 0.4;
    const sd = 0.3 + s * 1.1;
    return [2.1 * Math.cos(t) + r.normal(0, sd), 2.1 * Math.sin(t) + r.normal(0, sd)];
  },
  imbalance: (k, r, s) => {
    const sd = 0.6 + s;
    return k === 0 ? [-0.6 + r.normal(0, sd * 1.3), r.normal(0, sd * 1.3)] : [1.8 + r.normal(0, sd * 0.6), 1.1 + r.normal(0, sd * 0.6)];
  },
  overlap: (k, r, s) => {
    const sd = 1 + s * 0.8;
    return [(k === 0 ? -0.75 : 0.75) + r.normal(0, sd), (k === 0 ? 0.4 : -0.4) + r.normal(0, sd)];
  },
  checker: (k, r, s) => {
    let i: number, j: number;
    do {
      i = r.int(4);
      j = r.int(4);
    } while ((i + j) % 2 !== k);
    return [-3 + 1.5 * (i + r.uniform(0.06, 0.94)) + r.normal(0, s * 0.45), -3 + 1.5 * (j + r.uniform(0.06, 0.94)) + r.normal(0, s * 0.45)];
  },
};

/** The noiseless target of each regression dataset, exposed so labs can draw the truth. */
export const TRUTH: Partial<Record<DatasetKind, (x: number) => number>> = {
  line: (x) => 0.6 * x + 0.3,
  polynomial: (x) => 0.16 * x * x * x - 0.75 * x + 0.2,
  sinusoid: (x) => 1.4 * Math.sin(1.7 * x),
  piecewise: (x) => (x < -1.2 ? 1.6 + 1.0 * (x + 1.2) : x < 0.9 ? 1.6 - 1.35 * (x + 1.2) : -1.235 + 1.1 * (x - 0.9)),
  step: (x) => (x < -1.3 ? -1.1 : x < 0.4 ? 1.2 : x < 1.8 ? -0.2 : 1.7),
  heteroscedastic: (x) => 0.5 * x + 0.8 * Math.sin(1.3 * x),
};

/** Noise standard deviation as a function of x for the regression datasets. */
export const noiseScale = (kind: DatasetKind, x: number, noise: number): number =>
  kind === 'heteroscedastic' ? noise * (0.08 + 0.62 * (x + 3)) * 0.8 : noise * 1.1;

export function generate(c: DataConfig): Dataset {
  if (c.kind === 'custom' || c.kind === 'csv') return fromPoints(c);
  const task = taskOf(c);
  const root = new RNG(c.seed);
  // Separate streams: changing the noise level or adding dimensions leaves the other draws in place.
  const rPoint = root.fork('points');
  const rExtra = root.fork('extra');
  const rOut = root.fork('outliers');
  const rFlip = root.fork('flips');
  const rSplit = root.fork('split');
  const rShift = root.fork('shift');
  const n = c.n;
  const base = task === 'classification' ? 2 : 1;
  const d = Math.max(base, c.dims - (task === 'regression' ? 1 : 0));
  const X = new Float64Array(n * d);
  const y = new Float64Array(n);
  const multi = c.kind === 'clusters' || c.kind === 'spirals';
  const K = task === 'classification' ? (c.kind === 'clusters' ? Math.max(3, c.classes) : c.kind === 'spirals' ? Math.max(2, c.classes) : 2) : 0;
  const split = makeSplit(n, c.valFrac, c.testFrac, rSplit);
  const share0 = c.kind === 'imbalance' && c.balance === 0.5 ? 0.92 : c.balance;

  // Class proportions are met exactly, up to rounding, then shuffled.
  const labels = new Int32Array(n);
  if (task === 'classification') {
    for (let i = 0; i < n; i++) labels[i] = multi && K > 2 ? i % K : i < Math.round(n * share0) ? 0 : 1;
    rPoint.shuffle(labels);
    if (c.shift === 'prior' && K === 2) {
      const target = Math.min(0.95, Math.max(0.05, 1 - share0 * (1 - 0.8 * c.shiftAmount)));
      for (let i = 0; i < n; i++) if (split[i] === TEST) labels[i] = rShift.next() < target ? 1 : 0;
    }
  }
  for (let i = 0; i < n; i++) {
    if (task === 'classification') {
      const p = CLASS_GEN[c.kind]!(labels[i], rPoint, c.noise, K);
      X[i * d] = p[0];
      X[i * d + 1] = p[1];
      y[i] = labels[i];
    } else {
      const x = rPoint.uniform(-3, 3);
      X[i * d] = x;
      y[i] = TRUTH[c.kind]!(x) + rPoint.normal() * noiseScale(c.kind, x, c.noise);
    }
    for (let j = base; j < d; j++) X[i * d + j] = rExtra.normal();
  }

  const outlier = new Uint8Array(n);
  const flipped = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const u = rOut.next();
    const a = rOut.uniform(-3.4, 3.4);
    const b = rOut.uniform(-3.4, 3.4);
    if (u < c.outliers && split[i] !== TEST) {
      outlier[i] = 1;
      if (task === 'classification') {
        X[i * d] = a;
        X[i * d + 1] = b;
      } else y[i] = a * 1.1;
    }
    const f = rFlip.next();
    const k = rFlip.int(Math.max(1, K - 1));
    if (task === 'classification' && f < c.labelNoise && split[i] === TRAIN) {
      flipped[i] = 1;
      y[i] = (y[i] + 1 + k) % K;
    }
  }
  applyShift(X, y, d, base, split, c, rShift);
  return {
    task, X, y, n, d, classes: K, split, flipped, outlier,
    names: Array.from({ length: d }, (_, j) => (j < base ? (base === 1 ? 'x' : `x${subscript(j + 1)}`) : `noise ${j - base + 1}`)),
    classNames: Array.from({ length: K }, (_, k) => `Class ${String.fromCharCode(65 + k)}`),
    targetName: task === 'regression' ? 'y' : 'class',
  };
}

function applyShift(X: Float64Array, y: Float64Array, d: number, base: number, split: Uint8Array, c: DataConfig, r: RNG) {
  if (c.shift === 'none' || c.shift === 'prior') return;
  const a = c.shiftAmount;
  const th = a * (Math.PI / 2);
  for (let i = 0; i < y.length; i++) {
    if (split[i] !== TEST) continue;
    const o = i * d;
    if (c.shift === 'translate') X[o] += 2 * a;
    else if (c.shift === 'scale') for (let j = 0; j < base; j++) X[o + j] *= 1 + a;
    else if (c.shift === 'noise') for (let j = 0; j < base; j++) X[o + j] += r.normal(0, 1.2 * a);
    else if (c.shift === 'rotate') {
      if (base === 2) {
        const u = X[o];
        const v = X[o + 1];
        X[o] = u * Math.cos(th) - v * Math.sin(th);
        X[o + 1] = u * Math.sin(th) + v * Math.cos(th);
      } else X[o] = -X[o] * a + X[o] * (1 - a);
    }
  }
}

/** Shuffled assignment with exact split sizes. */
export function makeSplit(n: number, valFrac: number, testFrac: number, r: RNG): Uint8Array {
  const s = new Uint8Array(n);
  const nTest = Math.round(n * testFrac);
  const nVal = Math.round(n * valFrac);
  const p = r.permutation(n);
  for (let i = 0; i < nTest; i++) s[p[i]] = TEST;
  for (let i = nTest; i < nTest + nVal; i++) s[p[i]] = VAL;
  return s;
}

/**
 * A fixed set of rows is all the data there is, so repeated seeds must not trade test
 * rows for training rows: results picked over several seeds would then have seen the
 * test set. The test rows depend only on the number of rows. The seed divides the rest.
 */
function splitFixedRows(n: number, valFrac: number, testFrac: number, r: RNG): Uint8Array {
  const s = new Uint8Array(n);
  const p = new RNG(n).fork('test rows').permutation(n);
  const nTest = Math.round(n * testFrac);
  for (let i = 0; i < nTest; i++) s[p[i]] = TEST;
  const rest = p.slice(nTest);
  const nVal = Math.min(rest.length, Math.round(n * valFrac));
  const q = r.permutation(rest.length);
  for (let i = 0; i < nVal; i++) s[rest[q[i]]] = VAL;
  return s;
}

function fromPoints(c: DataConfig): Dataset {
  const pts = c.points ?? [];
  const task = taskOf(c);
  const n = pts.length;
  const d = pts[0]?.x.length ?? (task === 'regression' ? 1 : 2);
  const X = new Float64Array(n * d);
  const y = new Float64Array(n);
  pts.forEach((p, i) => {
    for (let j = 0; j < d; j++) X[i * d + j] = p.x[j];
    y[i] = p.y;
  });
  const root = new RNG(c.seed);
  const split = splitFixedRows(n, c.valFrac, c.testFrac, root.fork('split'));
  const classes = task === 'classification' ? Math.max(2, c.classNames?.length ?? 0, ...pts.map((p) => p.y + 1)) : 0;
  const base = Math.min(d, 2);
  applyShift(X, y, d, base, split, c, root.fork('shift'));
  return {
    task, X, y, n, d, classes, split, flipped: new Uint8Array(n), outlier: new Uint8Array(n),
    names: c.names ?? Array.from({ length: d }, (_, j) => (d === 1 ? 'x' : `x${subscript(j + 1)}`)),
    classNames: c.classNames ?? Array.from({ length: classes }, (_, k) => `Class ${String.fromCharCode(65 + k)}`),
    targetName: c.targetName ?? (task === 'regression' ? 'y' : 'class'),
  };
}

export function indicesOf(ds: Dataset, split: SplitId): Int32Array {
  const out: number[] = [];
  for (let i = 0; i < ds.n; i++) if (ds.split[i] === split) out.push(i);
  return Int32Array.from(out);
}

export function takeRows(X: Float64Array, d: number, idx: ArrayLike<number>): Float64Array {
  const out = new Float64Array(idx.length * d);
  for (let i = 0; i < idx.length; i++) out.set(X.subarray(idx[i] * d, (idx[i] + 1) * d), i * d);
  return out;
}
export function take(y: Float64Array, idx: ArrayLike<number>): Float64Array {
  const out = new Float64Array(idx.length);
  for (let i = 0; i < idx.length; i++) out[i] = y[idx[i]];
  return out;
}

// ---- features and preprocessing ------------------------------------------

export type FeatureId = 'x1' | 'x2' | 'x1sq' | 'x2sq' | 'x1x2' | 'sinx1' | 'sinx2' | 'radius';
export const FEATURES: { id: FeatureId; label: string; f: (a: number, b: number) => number; needs2: boolean }[] = [
  { id: 'x1', label: 'x₁', f: (a) => a, needs2: false },
  { id: 'x2', label: 'x₂', f: (_, b) => b, needs2: true },
  { id: 'x1sq', label: 'x₁²', f: (a) => a * a, needs2: false },
  { id: 'x2sq', label: 'x₂²', f: (_, b) => b * b, needs2: true },
  { id: 'x1x2', label: 'x₁x₂', f: (a, b) => a * b, needs2: true },
  { id: 'sinx1', label: 'sin 2x₁', f: (a) => Math.sin(2 * a), needs2: false },
  { id: 'sinx2', label: 'sin 2x₂', f: (_, b) => Math.sin(2 * b), needs2: true },
  { id: 'radius', label: '‖x‖', f: (a, b) => Math.hypot(a, b), needs2: true },
];

/** Applies the chosen feature maps to the first two inputs; any further inputs pass through unchanged. */
export function featurize(X: Float64Array, d: number, features: FeatureId[]): { X: Float64Array; d: number; names: string[] } {
  const maps = FEATURES.filter((f) => features.includes(f.id) && (d >= 2 || !f.needs2));
  const extra = Math.max(0, d - 2);
  const use = maps.length ? maps : FEATURES.slice(0, Math.min(d, 2));
  const D = use.length + extra;
  const n = X.length / d;
  const out = new Float64Array(n * D);
  for (let i = 0; i < n; i++) {
    const a = X[i * d];
    const b = d > 1 ? X[i * d + 1] : 0;
    for (let j = 0; j < use.length; j++) out[i * D + j] = use[j].f(a, b);
    for (let j = 0; j < extra; j++) out[i * D + use.length + j] = X[i * d + 2 + j];
  }
  const names = [...use.map((f) => (d === 1 ? f.label.replace('₁', '') : f.label)), ...Array.from({ length: extra }, (_, j) => `x${subscript(j + 3)}`)];
  return { X: out, d: D, names };
}

export const subscript = (n: number) => String(n).split('').map((c) => '₀₁₂₃₄₅₆₇₈₉'[+c]).join('');

export type ScalerKind = 'none' | 'standard' | 'minmax';
export interface Scaler {
  kind: ScalerKind;
  shift: Float64Array;
  scale: Float64Array;
}

/** Statistics come from the rows passed in. Callers pass training rows and nothing else. */
export function fitScaler(kind: ScalerKind, X: Float64Array, d: number): Scaler {
  const n = X.length / d;
  const shift = new Float64Array(d);
  const scale = new Float64Array(d).fill(1);
  if (kind === 'standard' && n > 0) {
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) shift[j] += X[i * d + j] / n;
    const v = new Float64Array(d);
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) v[j] += (X[i * d + j] - shift[j]) ** 2 / n;
    for (let j = 0; j < d; j++) scale[j] = v[j] > 1e-12 ? Math.sqrt(v[j]) : 1;
  } else if (kind === 'minmax' && n > 0) {
    for (let j = 0; j < d; j++) {
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = 0; i < n; i++) {
        lo = Math.min(lo, X[i * d + j]);
        hi = Math.max(hi, X[i * d + j]);
      }
      shift[j] = (lo + hi) / 2;
      scale[j] = hi > lo ? (hi - lo) / 2 : 1;
    }
  }
  return { kind, shift, scale };
}

export function applyScaler(s: Scaler, X: Float64Array): Float64Array {
  const d = s.shift.length;
  const out = new Float64Array(X.length);
  for (let i = 0; i < X.length; i++) out[i] = (X[i] - s.shift[i % d]) / s.scale[i % d];
  return out;
}
