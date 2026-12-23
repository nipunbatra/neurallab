/** Evaluation metrics. Probabilities are row-major [n, K]; targets are class indices. */

export function argmaxRow(p: ArrayLike<number>, i: number, k: number): number {
  let b = 0;
  for (let j = 1; j < k; j++) if (p[i * k + j] > p[i * k + b]) b = j;
  return b;
}

export function confusion(y: ArrayLike<number>, pred: ArrayLike<number>, K: number): number[][] {
  const m = Array.from({ length: K }, () => new Array<number>(K).fill(0));
  for (let i = 0; i < y.length; i++) m[y[i]][pred[i]]++;
  return m;
}

export interface ClassReport {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ClassificationReport {
  n: number;
  accuracy: number;
  balancedAccuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  nll: number;
  brier: number;
  ece: number;
  auc: number; // one-vs-rest mean when K > 2
  perClass: ClassReport[];
  confusion: number[][];
}

const safe = (a: number, b: number) => (b === 0 ? 0 : a / b);

export function classificationReport(y: ArrayLike<number>, P: ArrayLike<number>, K: number): ClassificationReport {
  const n = y.length;
  const pred = new Int32Array(n);
  let nll = 0;
  let brier = 0;
  for (let i = 0; i < n; i++) {
    pred[i] = argmaxRow(P, i, K);
    nll -= Math.log(Math.max(P[i * K + y[i]], 1e-15));
    for (let j = 0; j < K; j++) brier += (P[i * K + j] - (j === y[i] ? 1 : 0)) ** 2;
  }
  const cm = confusion(y, pred, K);
  const perClass = cm.map((row, k) => {
    const support = row.reduce((a, b) => a + b, 0);
    const predicted = cm.reduce((a, r) => a + r[k], 0);
    const precision = safe(cm[k][k], predicted);
    const recall = safe(cm[k][k], support);
    return { precision, recall, f1: safe(2 * precision * recall, precision + recall), support };
  });
  const present = perClass.filter((c) => c.support > 0);
  const avg = (f: (c: ClassReport) => number, cs = perClass) => safe(cs.reduce((a, c) => a + f(c), 0), cs.length);
  let auc = 0;
  let na = 0;
  for (let k = K === 2 ? 1 : 0; k < K; k++) {
    const r = rocCurve(y, P, K, k);
    if (Number.isFinite(r.auc)) {
      auc += r.auc;
      na++;
    }
  }
  return {
    n,
    accuracy: safe(cm.reduce((a, r, k) => a + r[k], 0), n),
    balancedAccuracy: avg((c) => c.recall, present),
    macroPrecision: avg((c) => c.precision), macroRecall: avg((c) => c.recall), macroF1: avg((c) => c.f1),
    nll: safe(nll, n), brier: safe(brier, n), ece: calibration(y, P, K).ece,
    auc: na ? auc / na : NaN, perClass, confusion: cm,
  };
}

export interface Curve {
  x: number[];
  y: number[];
  auc: number;
}

function ranked(y: ArrayLike<number>, P: ArrayLike<number>, K: number, k: number) {
  const s = Array.from({ length: y.length }, (_, i) => ({ s: P[i * K + k], pos: y[i] === k }));
  s.sort((a, b) => b.s - a.s);
  return s;
}

/** A diverged model has no ranking, so it has no curve either. */
const NO_CURVE = (): Curve => ({ x: [], y: [], auc: NaN });

/** ROC for class k against the rest. Tied scores move together, as they should. Empty if a score is not a number. */
export function rocCurve(y: ArrayLike<number>, P: ArrayLike<number>, K: number, k: number): Curve {
  const s = ranked(y, P, K, k);
  if (s.some((a) => Number.isNaN(a.s))) return NO_CURVE();
  const pos = s.filter((a) => a.pos).length;
  const neg = s.length - pos;
  const xs = [0];
  const ys = [0];
  let tp = 0;
  let fp = 0;
  let auc = 0;
  for (let i = 0; i < s.length; ) {
    const v = s[i].s;
    while (i < s.length && s[i].s === v) {
      if (s[i].pos) tp++;
      else fp++;
      i++;
    }
    const x = fp / neg;
    const yv = tp / pos;
    auc += ((x - xs[xs.length - 1]) * (yv + ys[ys.length - 1])) / 2;
    xs.push(x);
    ys.push(yv);
  }
  return { x: xs, y: ys, auc: pos && neg ? auc : NaN };
}

/** Precision against recall; `auc` holds average precision. Empty if a score is not a number. */
export function prCurve(y: ArrayLike<number>, P: ArrayLike<number>, K: number, k: number): Curve {
  const s = ranked(y, P, K, k);
  if (s.some((a) => Number.isNaN(a.s))) return NO_CURVE();
  const pos = s.filter((a) => a.pos).length;
  const xs = [0];
  const ys = [1];
  let tp = 0;
  let ap = 0;
  for (let i = 0; i < s.length; ) {
    const v = s[i].s;
    while (i < s.length && s[i].s === v) {
      if (s[i].pos) tp++;
      i++;
    }
    const r = tp / pos;
    const p = tp / i;
    ap += (r - xs[xs.length - 1]) * p;
    xs.push(r);
    ys.push(p);
  }
  return { x: xs, y: ys, auc: pos ? ap : NaN };
}

export interface CalibrationBin {
  lo: number;
  hi: number;
  confidence: number;
  accuracy: number;
  count: number;
}

/** Reliability of the predicted class's probability over equal-width bins. */
export function calibration(y: ArrayLike<number>, P: ArrayLike<number>, K: number, bins = 10): { bins: CalibrationBin[]; ece: number } {
  const b = Array.from({ length: bins }, (_, i) => ({ lo: i / bins, hi: (i + 1) / bins, confidence: 0, accuracy: 0, count: 0 }));
  for (let i = 0; i < y.length; i++) {
    const a = argmaxRow(P, i, K);
    const c = P[i * K + a];
    if (Number.isNaN(c)) return { bins: b.map((q) => ({ ...q, confidence: 0, accuracy: 0, count: 0 })), ece: NaN };
    const q = b[Math.min(bins - 1, Math.floor(c * bins))];
    q.count++;
    q.confidence += c;
    if (a === y[i]) q.accuracy++;
  }
  let ece = 0;
  for (const q of b)
    if (q.count) {
      q.confidence /= q.count;
      q.accuracy /= q.count;
      ece += (q.count / y.length) * Math.abs(q.accuracy - q.confidence);
    }
  return { bins: b, ece };
}

export interface RegressionReport {
  n: number;
  mse: number;
  rmse: number;
  mae: number;
  r2: number;
  bias: number;
  /** Present when the model predicts a standard deviation. */
  nll?: number;
  coverage90?: number;
}

export function regressionReport(y: ArrayLike<number>, pred: ArrayLike<number>, sd?: ArrayLike<number>): RegressionReport {
  const n = y.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += y[i] / n;
  let se = 0;
  let ae = 0;
  let st = 0;
  let be = 0;
  let nll = 0;
  let cov = 0;
  for (let i = 0; i < n; i++) {
    const e = pred[i] - y[i];
    se += e * e;
    ae += Math.abs(e);
    be += e;
    st += (y[i] - m) ** 2;
    if (sd) {
      nll += 0.5 * Math.log(2 * Math.PI) + Math.log(sd[i]) + 0.5 * (e / sd[i]) ** 2;
      if (Math.abs(e) <= 1.6448536269514722 * sd[i]) cov++;
    }
  }
  return {
    n, mse: se / n, rmse: Math.sqrt(se / n), mae: ae / n, r2: st > 0 ? 1 - se / st : NaN, bias: be / n,
    ...(sd ? { nll: nll / n, coverage90: cov / n } : {}),
  };
}

export function meanStd(v: ArrayLike<number>): { mean: number; std: number; sem: number; ci95: number; n: number } {
  const n = v.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += v[i] / n;
  let s = 0;
  for (let i = 0; i < n; i++) s += (v[i] - m) ** 2;
  const std = n > 1 ? Math.sqrt(s / (n - 1)) : 0;
  const sem = std / Math.sqrt(Math.max(n, 1));
  return { mean: m, std, sem, ci95: n > 1 ? studentT975(n - 1) * sem : NaN, n };
}

/** 97.5% quantile of Student's t; exact table for few degrees of freedom, expansion beyond. */
export function studentT975(df: number): number {
  const table = [12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281];
  if (df <= 10) return table[Math.max(0, df - 1)];
  const z = 1.959963985;
  return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df * df);
}

export function histogram(v: ArrayLike<number>, bins: number, lo?: number, hi?: number): { lo: number; hi: number; counts: number[] } {
  let a = Infinity;
  let b = -Infinity;
  for (let i = 0; i < v.length; i++) {
    if (v[i] < a) a = v[i];
    if (v[i] > b) b = v[i];
  }
  a = lo ?? (Number.isFinite(a) ? a : 0);
  b = hi ?? (Number.isFinite(b) ? b : 1);
  if (b - a < 1e-12) {
    a -= 0.5;
    b += 0.5;
  }
  const counts = new Array<number>(bins).fill(0);
  for (let i = 0; i < v.length; i++) {
    const k = Math.floor(((v[i] - a) / (b - a)) * bins);
    if (k >= 0 && k <= bins) counts[Math.min(k, bins - 1)]++;
  }
  return { lo: a, hi: b, counts };
}
