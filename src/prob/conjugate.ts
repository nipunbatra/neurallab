/** Conjugate updates with closed-form posteriors: a coin's bias and a Gaussian mean. */

/** Log-gamma by the Lanczos approximation (g = 7, n = 9), accurate to about 1e-14 relative. */
export function lgamma(x: number): number {
  const C = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  const z = x - 1;
  let s = C[0];
  for (let i = 1; i < 9; i++) s += C[i] / (z + i);
  const t = z + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(s);
}

export const logBeta = (a: number, b: number): number => lgamma(a) + lgamma(b) - lgamma(a + b);

export function betaLogPdf(x: number, a: number, b: number): number {
  if (x < 0 || x > 1) return -Infinity;
  const u = a === 1 ? 0 : (a - 1) * Math.log(x);
  const v = b === 1 ? 0 : (b - 1) * Math.log1p(-x);
  return u + v - logBeta(a, b);
}

/** Regularised incomplete beta function by Lentz's continued fraction. */
export function betaCdf(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  if (x > (a + 1) / (a + b + 2)) return 1 - betaCdf(1 - x, b, a);
  const front = Math.exp(a * Math.log(x) + b * Math.log1p(-x) - logBeta(a, b)) / a;
  const tiny = 1e-300;
  let c = 1;
  let d = 1 - ((a + b) * x) / (a + 1);
  d = 1 / (Math.abs(d) < tiny ? tiny : d);
  let h = d;
  for (let m = 1; m < 500; m++) {
    const m2 = 2 * m;
    for (const n of [(m * (b - m) * x) / ((a + m2 - 1) * (a + m2)), (-(a + m) * (a + b + m) * x) / ((a + m2) * (a + m2 + 1))]) {
      d = 1 + n * d;
      d = 1 / (Math.abs(d) < tiny ? tiny : d);
      c = 1 + n / c;
      if (Math.abs(c) < tiny) c = tiny;
      h *= d * c;
    }
    if (Math.abs(d * c - 1) < 1e-15) break;
  }
  return front * h;
}

export function betaQuantile(p: number, a: number, b: number): number {
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 80; i++) {
    const m = (lo + hi) / 2;
    if (betaCdf(m, a, b) < p) lo = m;
    else hi = m;
  }
  return (lo + hi) / 2;
}

export interface BetaPosterior {
  a: number;
  b: number;
  mean: number;
  /** The most probable value; NaN when the density has no interior peak. */
  mode: number;
  /** Maximum likelihood estimate heads / tosses. NaN with no data. */
  mle: number;
  lo: number;
  hi: number;
  /** log p(data): the probability of this exact sequence of tosses, averaged over the prior. */
  logEvidence: number;
}

export function betaBernoulli(a0: number, b0: number, heads: number, tails: number): BetaPosterior {
  const a = a0 + heads;
  const b = b0 + tails;
  return {
    a, b, mean: a / (a + b), mode: a > 1 && b > 1 ? (a - 1) / (a + b - 2) : a >= 1 && b < 1 ? 1 : a < 1 && b >= 1 ? 0 : a > 1 ? 1 : b > 1 ? 0 : NaN,
    mle: heads + tails > 0 ? heads / (heads + tails) : NaN,
    lo: betaQuantile(0.025, a, b), hi: betaQuantile(0.975, a, b), logEvidence: logBeta(a, b) - logBeta(a0, b0),
  };
}

export const normalLogPdf = (x: number, m: number, s: number): number => -0.5 * ((x - m) / s) ** 2 - Math.log(s) - 0.5 * Math.log(2 * Math.PI);

export interface MeanPosterior {
  mean: number;
  sd: number;
  /** Sample mean. For a Gaussian posterior the MAP estimate equals `mean`. */
  mle: number;
  mleSd: number;
  logEvidence: number;
}

/** Unknown mean, known noise σ: prior N(m0, s0²), observations N(μ, σ²). */
export function gaussianMean(m0: number, s0: number, sigma: number, y: ArrayLike<number>): MeanPosterior {
  const n = y.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += y[i];
  const prec = 1 / (s0 * s0) + n / (sigma * sigma);
  const mean = (m0 / (s0 * s0) + sum / (sigma * sigma)) / prec;
  // Evidence by the chain rule: each observation scored by the prediction made before seeing it.
  let ev = 0;
  let m = m0;
  let v = s0 * s0;
  for (let i = 0; i < n; i++) {
    ev += normalLogPdf(y[i], m, Math.sqrt(v + sigma * sigma));
    const k = v / (v + sigma * sigma);
    m += k * (y[i] - m);
    v *= 1 - k;
  }
  return { mean, sd: 1 / Math.sqrt(prec), mle: n ? sum / n : NaN, mleSd: n ? sigma / Math.sqrt(n) : NaN, logEvidence: ev };
}
