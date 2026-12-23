/** Scores for representations. All use Euclidean distances, and definitions follow scikit-learn. */
import { kmeans, pca } from '../classical';

/** Pairwise distances of a point set with neighbour order and ranks, computed once and shared by every score. */
export class Space {
  /** Squared distances, n×n. */
  readonly D: Float64Array;
  /** order[i*(n-1) + r] is the r-th nearest neighbour of i, itself excluded. */
  readonly order: Int32Array;
  /** rank[i*n + j] is 1 for the nearest neighbour of i, 0 for i itself. */
  readonly rank: Int32Array;
  readonly n: number;

  constructor(readonly X: Float64Array, readonly d: number) {
    const n = (this.n = X.length / d);
    const D = (this.D = new Float64Array(n * n));
    for (let i = 0; i < n; i++)
      for (let j = 0; j < i; j++) {
        let s = 0;
        for (let k = 0; k < d; k++) { const q = X[i * d + k] - X[j * d + k]; s += q * q; }
        D[i * n + j] = D[j * n + i] = s;
      }
    this.order = new Int32Array(n * (n - 1));
    this.rank = new Int32Array(n * n);
    const idx = new Int32Array(n - 1);
    for (let i = 0; i < n; i++) {
      for (let j = 0, r = 0; j < n; j++) if (j !== i) idx[r++] = j;
      const o = i * n;
      idx.sort((a, b) => D[o + a] - D[o + b] || a - b);
      this.order.set(idx, i * (n - 1));
      for (let r = 0; r < n - 1; r++) this.rank[o + idx[r]] = r + 1;
    }
  }
  neighbours(i: number, k: number): number[] {
    return Array.from(this.order.subarray(i * (this.n - 1), i * (this.n - 1) + k));
  }
}

/** Mean over points of (b − a) / max(a, b): a is the mean distance within the own class, b to the nearest other class. */
export function silhouette(S: Space, y: ArrayLike<number>): number {
  const n = S.n;
  const K = Math.max(...Array.from(y)) + 1;
  const size = new Float64Array(K);
  for (let i = 0; i < n; i++) size[y[i]]++;
  if (size.filter((s) => s > 0).length < 2) return NaN;
  let total = 0;
  const sum = new Float64Array(K);
  for (let i = 0; i < n; i++) {
    if (size[y[i]] < 2) continue; // a class of one scores 0
    sum.fill(0);
    for (let j = 0; j < n; j++) sum[y[j]] += Math.sqrt(S.D[i * n + j]);
    const a = sum[y[i]] / (size[y[i]] - 1);
    let b = Infinity;
    for (let k = 0; k < K; k++) if (k !== y[i] && size[k]) b = Math.min(b, sum[k] / size[k]);
    total += Math.max(a, b) > 0 ? (b - a) / Math.max(a, b) : 0;
  }
  return total / n;
}

function contingency(a: ArrayLike<number>, b: ArrayLike<number>) {
  const [A, B] = [Math.max(...Array.from(a)) + 1, Math.max(...Array.from(b)) + 1];
  const T = new Float64Array(A * B);
  const [ra, rb] = [new Float64Array(A), new Float64Array(B)];
  for (let i = 0; i < a.length; i++) { T[a[i] * B + b[i]]++; ra[a[i]]++; rb[b[i]]++; }
  return { T, ra, rb, A, B };
}

/** Mutual information over the mean of the two entropies: 0 for unrelated groupings, 1 for identical ones. */
export function nmi(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const { T, ra, rb, A, B } = contingency(a, b);
  const n = a.length;
  const H = (r: Float64Array) => r.reduce((s, v) => (v > 0 ? s - (v / n) * Math.log(v / n) : s), 0);
  let mi = 0;
  for (let i = 0; i < A; i++) for (let j = 0; j < B; j++) { const t = T[i * B + j]; if (t > 0) mi += (t / n) * Math.log((t * n) / (ra[i] * rb[j])); }
  const h = (H(ra) + H(rb)) / 2;
  return h > 0 ? Math.max(0, mi) / h : 1;
}

/** Agreement over pairs of points, corrected so that random groupings score 0 on average. */
export function ari(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const { T, ra, rb } = contingency(a, b);
  const c2 = (v: Float64Array) => v.reduce((s, x) => s + (x * (x - 1)) / 2, 0);
  const [t, p, q] = [c2(T), c2(ra), c2(rb)];
  const all = (a.length * (a.length - 1)) / 2;
  const e = (p * q) / all;
  const max = (p + q) / 2;
  return max === e ? 1 : (t - e) / (max - e);
}

/**
 * Penalises points that are among the k nearest in `map` but not in `input`, by how far down the input
 * ranking they really are. Swapping the arguments gives continuity.
 */
export function trustworthiness(input: Space, map: Space, k: number): number {
  const n = input.n;
  let t = 0;
  for (let i = 0; i < n; i++)
    for (let r = 0; r < k; r++) {
      const j = map.order[i * (n - 1) + r];
      t += Math.max(0, input.rank[i * n + j] - k);
    }
  return 1 - (2 / (n * k * (2 * n - 3 * k - 1))) * t;
}
export const continuity = (input: Space, map: Space, k: number): number => trustworthiness(map, input, k);

/** Average share of the k nearest neighbours that have the query's own label. */
export function precisionAtK(S: Space, y: ArrayLike<number>, k: number): number {
  let hit = 0;
  for (let i = 0; i < S.n; i++) for (let r = 0; r < k; r++) if (y[S.order[i * (S.n - 1) + r]] === y[i]) hit++;
  return hit / (S.n * k);
}

/** Accuracy when every point is classified by a vote of its k nearest neighbours, itself left out. Ties go to the lower label. */
export function knnAccuracy(S: Space, y: ArrayLike<number>, k: number): number {
  const K = Math.max(...Array.from(y)) + 1;
  const votes = new Int32Array(K);
  let ok = 0;
  for (let i = 0; i < S.n; i++) {
    votes.fill(0);
    for (let r = 0; r < k; r++) votes[y[S.order[i * (S.n - 1) + r]]]++;
    let b = 0;
    for (let c = 1; c < K; c++) if (votes[c] > votes[b]) b = c;
    if (b === y[i]) ok++;
  }
  return ok / S.n;
}

export interface Scores {
  trust: number; continuity: number; silhouette: number; knn: number; precision: number; nmi: number; ari: number;
}
export const NEIGHBOURS = 10;

/** Every score of one representation. Label scores are NaN when there is only one class. */
export function score(input: Space, S: Space, y: ArrayLike<number>, K: number, k = NEIGHBOURS): Scores {
  let groups = { nmi: NaN, ari: NaN };
  if (K > 1) {
    // Lloyd's algorithm depends on its start, so keep the tightest of three runs.
    const runs = [1, 2, 3].map((s) => kmeans(S.X, S.d, K, s, 40).at(-1)!);
    const best = runs.reduce((a, b) => (b.inertia < a.inertia ? b : a));
    groups = { nmi: nmi(y, best.assign), ari: ari(y, best.assign) };
  }
  return {
    trust: trustworthiness(input, S, k), continuity: continuity(input, S, k),
    silhouette: K > 1 ? silhouette(S, y) : NaN, knn: K > 1 ? knnAccuracy(S, y, 5) : NaN, precision: K > 1 ? precisionAtK(S, y, k) : NaN, ...groups,
  };
}

export interface ClassGeometry {
  /** Root-mean-square distance of the members from their own centre. */
  spread: number[];
  /** Distances between class centres, one per pair. */
  pairs: { a: number; b: number; dist: number }[];
}
export function classGeometry(X: ArrayLike<number>, d: number, y: ArrayLike<number>, K: number): ClassGeometry {
  const n = y.length;
  const m = new Float64Array(K * d);
  const size = new Float64Array(K);
  for (let i = 0; i < n; i++) { size[y[i]]++; for (let j = 0; j < d; j++) m[y[i] * d + j] += X[i * d + j]; }
  for (let k = 0; k < K; k++) for (let j = 0; j < d; j++) m[k * d + j] /= size[k] || 1;
  const s = new Float64Array(K);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) s[y[i]] += (X[i * d + j] - m[y[i] * d + j]) ** 2;
  const pairs = [];
  for (let a = 0; a < K; a++) for (let b = a + 1; b < K; b++) {
    let q = 0;
    for (let j = 0; j < d; j++) q += (m[a * d + j] - m[b * d + j]) ** 2;
    pairs.push({ a, b, dist: Math.sqrt(q) });
  }
  return { spread: Array.from(s, (v, k) => Math.sqrt(v / (size[k] || 1))), pairs };
}

/** Spearman rank correlation, with average ranks for ties. */
export function rankCorrelation(a: number[], b: number[]): number {
  const n = a.length;
  if (n < 3) return NaN;
  const ranks = (v: number[]) => v.map((x) => { let lo = 0, eq = 0; for (const q of v) { if (q < x) lo++; else if (q === x) eq++; } return lo + (eq + 1) / 2; });
  const [p, q] = [ranks(a), ranks(b)];
  const m = (n + 1) / 2;
  let [xy, xx, yy] = [0, 0, 0];
  for (let i = 0; i < n; i++) { xy += (p[i] - m) * (q[i] - m); xx += (p[i] - m) ** 2; yy += (q[i] - m) ** 2; }
  return xx && yy ? xy / Math.sqrt(xx * yy) : 0;
}

/** Cosine similarity of every pair of the given rows after subtracting the overall mean. */
export function cosineMatrix(X: ArrayLike<number>, d: number, rows: number[]): Float32Array {
  const n = X.length / d;
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] += X[i * d + j] / n;
  const U = rows.map((i) => {
    const v = Float64Array.from({ length: d }, (_, j) => X[i * d + j] - mean[j]);
    const r = Math.hypot(...v) || 1;
    return v.map((q) => q / r);
  });
  const m = rows.length;
  const out = new Float32Array(m * m);
  for (let a = 0; a < m; a++) for (let b = 0; b <= a; b++) {
    let s = 0;
    for (let j = 0; j < d; j++) s += U[a][j] * U[b][j];
    out[a * m + b] = out[b * m + a] = s;
  }
  return out;
}

/**
 * Rotates or mirrors a centred 2-D map onto a reference. Distances do not change, but consecutive
 * maps of the same points stop flipping at random.
 */
export function alignTo(Z: Float64Array, ref: ArrayLike<number> | null): Float64Array {
  if (!ref || ref.length !== Z.length) return Z;
  let [a, b, c, d] = [0, 0, 0, 0];
  for (let i = 0; i < Z.length; i += 2) {
    a += Z[i] * ref[i]; b += Z[i] * ref[i + 1]; c += Z[i + 1] * ref[i]; d += Z[i + 1] * ref[i + 1];
  }
  // The best rotation recovers hypot(a+d, b−c), the best reflection hypot(a−d, b+c).
  const mirror = Math.hypot(a - d, b + c) > Math.hypot(a + d, b - c);
  const t = mirror ? Math.atan2(b + c, a - d) : Math.atan2(b - c, a + d);
  const [cs, sn] = [Math.cos(t), Math.sin(t)];
  const out = new Float64Array(Z.length);
  for (let i = 0; i < Z.length; i += 2) {
    const [x, y] = [Z[i], mirror ? -Z[i + 1] : Z[i + 1]];
    out[i] = cs * x - sn * y;
    out[i + 1] = sn * x + cs * y;
  }
  return out;
}

/** Two principal components of any representation; one column is padded with zeros. */
export function planar(X: Float64Array, d: number): { xy: Float64Array; share: number } {
  const p = pca(X, d);
  const xy = p.transform(X, Math.min(2, d));
  if (d > 1) return { xy, share: p.ratio[0] + p.ratio[1] };
  return { xy: Float64Array.from({ length: 2 * X.length }, (_, i) => (i % 2 ? 0 : xy[i / 2])), share: 1 };
}
