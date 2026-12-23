/** Breakdowns of a model's predictions on one split: thresholds, regions, subgroups and uncertainty. */
import type { Dataset } from '../data/tabular';
import { argmaxRow } from '../engine/metrics';
import type { SplitReport } from '../nn/session';

export interface Threshold { t: number; precision: number; recall: number; f1: number; accuracy: number; fpr: number; tp: number; fp: number; fn: number; tn: number }

/** Scores for class 1 of a two-class problem when it is predicted at probability t or above. */
export function atThreshold(y: ArrayLike<number>, P: ArrayLike<number>, t: number): Threshold {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (let i = 0; i < y.length; i++) {
    const hit = P[2 * i + 1] >= t;
    if (y[i] === 1) hit ? tp++ : fn++;
    else hit ? fp++ : tn++;
  }
  const precision = tp + fp ? tp / (tp + fp) : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  return { t, precision, recall, f1: precision + recall ? (2 * precision * recall) / (precision + recall) : 0, accuracy: (tp + tn) / Math.max(1, y.length), fpr: fp + tn ? fp / (fp + tn) : 0, tp, fp, fn, tn };
}

/** Per-example record used by the breakdowns: 0/1 error and confidence for classes, absolute residual and sd for values. */
export interface Outcome { row: number; err: number; conf: number; pred: number; y: number }

/** With two classes, `threshold` decides the answer: class 1 from that probability up. Confidence is the probability of the answer given. */
export function outcomes(r: SplitReport, K: number, threshold?: number): Outcome[] {
  return Array.from(r.idx, (row, i) => {
    if (r.P) { const k = threshold !== undefined && K === 2 ? Number(r.P[2 * i + 1] >= threshold) : argmaxRow(r.P, i, K); return { row, y: r.y[i], pred: k, err: k === r.y[i] ? 0 : 1, conf: r.P[i * K + k] }; }
    return { row, y: r.y[i], pred: r.pred![i], err: Math.abs(r.pred![i] - r.y[i]), conf: r.sd ? r.sd[i] : NaN };
  });
}

export interface Bucket { name: string; n: number; score: number; conf: number; lo: number; hi: number }

/** Mean outcome with a 95% interval: Wilson for error rates, normal for mean absolute error. */
export function summarize(name: string, o: Outcome[], binary: boolean): Bucket {
  const n = o.length;
  if (!n) return { name, n, score: NaN, conf: NaN, lo: NaN, hi: NaN };
  const m = o.reduce((s, q) => s + q.err, 0) / n;
  const conf = o.reduce((s, q) => s + q.conf, 0) / n;
  if (binary) {
    const z = 1.959963985;
    const d = 1 + (z * z) / n;
    const c = (m + (z * z) / (2 * n)) / d;
    const h = (z / d) * Math.sqrt((m * (1 - m)) / n + (z * z) / (4 * n * n));
    return { name, n, score: m, conf, lo: Math.max(0, c - h), hi: Math.min(1, c + h) };
  }
  const sd = Math.sqrt(o.reduce((s, q) => s + (q.err - m) ** 2, 0) / Math.max(1, n - 1));
  return { name, n, score: m, conf, lo: Math.max(0, m - (1.96 * sd) / Math.sqrt(n)), hi: m + (1.96 * sd) / Math.sqrt(n) };
}

export function subgroups(ds: Dataset, o: Outcome[], by: string): Bucket[] {
  const binary = ds.task === 'classification';
  const make = (name: string, f: (q: Outcome) => boolean) => summarize(name, o.filter(f), binary);
  if (by === 'class' && binary) return ds.classNames.map((n, k) => make(n, (q) => q.y === k)).filter((b) => b.n);
  if (by === 'origin') return [make('Clean', (q) => !ds.outlier[q.row] && !ds.flipped[q.row]), make('Outlier', (q) => !!ds.outlier[q.row]), make('Label was flipped', (q) => !!ds.flipped[q.row])].filter((b) => b.n);
  if (by === 'confidence' && binary) return [[0, 0.6], [0.6, 0.8], [0.8, 0.95], [0.95, 1.01]].map(([a, b]) => make(`${Math.round(a * 100)}–${Math.round(Math.min(b, 1) * 100)}%`, (q) => q.conf >= a && q.conf < b)).filter((b) => b.n);
  const j = Number(by.replace('x', ''));
  if (!Number.isInteger(j) || j >= ds.d) return [];
  const v = Array.from(new Set(o.map((q) => ds.X[q.row * ds.d + j]))).sort((a, b) => a - b);
  const f = (x: number) => String(+x.toPrecision(3)).replace('-', '−');
  if (v.length <= 6) return v.map((x) => make(`${ds.names[j]} = ${f(x)}`, (q) => ds.X[q.row * ds.d + j] === x));
  const s = o.map((q) => ds.X[q.row * ds.d + j]).sort((a, b) => a - b);
  const cut = [0.25, 0.5, 0.75].map((p) => s[Math.floor(p * s.length)]);
  const edges = [-Infinity, ...cut, Infinity];
  return Array.from({ length: 4 }, (_, k) => make(k === 0 ? `below ${f(cut[0])}` : k === 3 ? `${f(cut[2])} and up` : `${f(cut[k - 1])} to ${f(cut[k])}`, (q) => { const x = ds.X[q.row * ds.d + j]; return x >= edges[k] && x < edges[k + 1]; }));
}

/** Mean error in an R×R grid over the first two inputs; NaN where the split has no points. */
export function regions(ds: Dataset, o: Outcome[], D: { x0: number; x1: number; y0: number; y1: number }, R: number): { mean: Float64Array; count: Int32Array } {
  const mean = new Float64Array(R * R).fill(NaN);
  const sum = new Float64Array(R * R);
  const count = new Int32Array(R * R);
  for (const q of o) {
    const x = ds.X[q.row * ds.d];
    const y = ds.d > 1 ? ds.X[q.row * ds.d + 1] : 0;
    const c = Math.min(R - 1, Math.max(0, Math.floor(((x - D.x0) / (D.x1 - D.x0)) * R)));
    const r = Math.min(R - 1, Math.max(0, Math.floor(((D.y1 - y) / (D.y1 - D.y0)) * R)));
    sum[r * R + c] += q.err;
    count[r * R + c]++;
  }
  for (let i = 0; i < R * R; i++) if (count[i]) mean[i] = sum[i] / count[i];
  return { mean, count };
}

/** Error among the most certain share of examples, as that share grows. A useful uncertainty makes this rise steadily. */
export function riskCoverage(o: Outcome[], certain: (q: Outcome) => number): { coverage: number[]; risk: number[]; area: number } {
  const s = o.filter((q) => Number.isFinite(certain(q))).sort((a, b) => certain(b) - certain(a));
  const coverage: number[] = [];
  const risk: number[] = [];
  let e = 0;
  let area = 0;
  s.forEach((q, i) => { e += q.err; coverage.push((i + 1) / s.length); risk.push(e / (i + 1)); area += e / (i + 1) / s.length; });
  return { coverage, risk, area };
}

/** Share of targets inside central prediction intervals, against the share the Gaussian promises. */
export function intervalCoverage(y: ArrayLike<number>, pred: ArrayLike<number>, sd: ArrayLike<number>): { nominal: number[]; actual: number[] } {
  const Z: [number, number][] = [[0.1, 0.12566], [0.2, 0.25335], [0.3, 0.38532], [0.4, 0.5244], [0.5, 0.67449], [0.6, 0.84162], [0.7, 1.03643], [0.8, 1.28155], [0.9, 1.64485], [0.95, 1.95996], [0.99, 2.57583]];
  return { nominal: Z.map(([p]) => p), actual: Z.map(([, z]) => { let c = 0; for (let i = 0; i < y.length; i++) if (Math.abs(y[i] - pred[i]) <= z * sd[i]) c++; return c / y.length; }) };
}
