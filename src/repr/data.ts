/** Datasets for the representation lab. Shown points are held out from the points that encoders train on. */
import { RNG } from '../engine/rng';
import { poolImages, type Digits } from '../data/digits';

export type ReprDataKind = 'digits' | 'clusters' | 'swiss' | 'scurve' | 'noise';

export interface ReprDataConfig {
  kind: ReprDataKind;
  /** Points shown in the maps. */
  n: number;
  seed: number;
  /** Ambient dimension of the Gaussian datasets. */
  dims: number;
  clusters: number;
}
export const defaultReprData: ReprDataConfig = { kind: 'digits', n: 600, seed: 1, dims: 20, clusters: 5 };

export const REPR_DATA: { kind: ReprDataKind; label: string; about: string }[] = [
  { kind: 'digits', label: 'Handwritten digits', about: 'Images of 14 × 14 pixels, so every point has 196 dimensions.' },
  { kind: 'clusters', label: 'Gaussian clusters', about: 'Clusters whose sizes and separations are known, because we chose them.' },
  { kind: 'swiss', label: 'Swiss roll', about: 'A flat sheet rolled up in three dimensions. For the scores it is cut into five strips, which count as classes.' },
  { kind: 'scurve', label: 'S-curve', about: 'A flat sheet bent into an S in three dimensions. For the scores it is cut into five strips, which count as classes.' },
  { kind: 'noise', label: 'Pure noise', about: 'One Gaussian blob. It has no clusters, so any you see were invented by the map.' },
];

export interface ReprData {
  n: number;
  d: number;
  X: Float64Array;
  /** Class labels used for colours and for the label-based scores. For the sheets, five equal strips along the bend. */
  y: Uint8Array;
  K: number;
  names: string[];
  /** Position along the sheet in [0, 1], for the two manifolds. */
  t: Float64Array | null;
  /** Image side, when points are images. */
  side: number | null;
  /** Separate points from the same source, for training encoders. */
  trainX: Float64Array;
  trainY: Uint8Array;
}

const N_TRAIN = 3000;
const LETTERS = 'ABCDEFGH';

/** Picks `n` indices with equal numbers per class, in random order. */
export function balanced(y: ArrayLike<number>, n: number, K: number, rng: RNG): number[] {
  const by: number[][] = Array.from({ length: K }, () => []);
  for (const i of rng.permutation(y.length)) by[y[i]].push(i);
  const out: number[] = [];
  for (let r = 0; out.length < n && r < y.length; r++) for (let k = 0; k < K && out.length < n; k++) if (by[k][r] !== undefined) out.push(by[k][r]);
  return Array.from(rng.permutation(out.length), (i) => out[i]);
}

function take(X: Float32Array, y: Uint8Array, d: number, idx: number[]): { X: Float64Array; y: Uint8Array } {
  const out = new Float64Array(idx.length * d);
  idx.forEach((i, r) => { for (let j = 0; j < d; j++) out[r * d + j] = X[i * d + j]; });
  return { X: out, y: Uint8Array.from(idx, (i) => y[i]) };
}

/** Radii and centres of the Gaussian clusters: spreads grow by a constant factor, and A and B are deliberately close. */
export function clusterSpec(c: ReprDataConfig): { centres: number[][]; spread: number[] } {
  const rng = new RNG(`clusters${c.seed}`);
  const centres = Array.from({ length: c.clusters }, () => {
    const v = Array.from({ length: c.dims }, () => rng.normal());
    const r = Math.hypot(...v);
    return v.map((q) => (q / r) * 9);
  });
  if (c.clusters > 1) centres[1] = centres[0].map((q, j) => 0.62 * q + 0.38 * centres[1][j]);
  // The widest cluster has five times the standard deviation of the tightest.
  const spread = centres.map((_, k) => 0.3 * Math.pow(5, c.clusters > 1 ? k / (c.clusters - 1) : 0));
  return { centres, spread };
}

export function makeReprData(c: ReprDataConfig, digits?: Digits): ReprData {
  const rng = new RNG(`repr${c.seed}`);
  if (c.kind === 'digits') {
    if (!digits) throw new Error('The digit images are not loaded yet.');
    const d = 196;
    const test = take(poolImages(digits.testX, 28, 2), digits.testY, d, balanced(digits.testY, Math.min(c.n, digits.testY.length), 10, rng));
    const train = take(poolImages(digits.trainX, 28, 2), digits.trainY, d, balanced(digits.trainY, N_TRAIN, 10, rng));
    return { n: test.y.length, d, X: test.X, y: test.y, K: 10, names: Array.from({ length: 10 }, (_, k) => String(k)), t: null, side: 14, trainX: train.X, trainY: train.y };
  }
  if (c.kind === 'clusters') {
    const { centres, spread } = clusterSpec(c);
    const draw = (n: number) => {
      const X = new Float64Array(n * c.dims);
      const y = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        const k = i % c.clusters;
        y[i] = k;
        for (let j = 0; j < c.dims; j++) X[i * c.dims + j] = centres[k][j] + rng.normal(0, spread[k]);
      }
      return { X, y };
    };
    const a = draw(c.n);
    const b = draw(N_TRAIN);
    return { n: c.n, d: c.dims, X: a.X, y: a.y, K: c.clusters, names: centres.map((_, k) => LETTERS[k]), t: null, side: null, trainX: b.X, trainY: b.y };
  }
  if (c.kind === 'noise') {
    const draw = (n: number) => Float64Array.from({ length: n * c.dims }, () => rng.normal());
    return { n: c.n, d: c.dims, X: draw(c.n), y: new Uint8Array(c.n), K: 1, names: ['Noise'], t: null, side: null, trainX: draw(N_TRAIN), trainY: new Uint8Array(N_TRAIN) };
  }
  const draw = (n: number) => {
    const X = new Float64Array(n * 3);
    const t = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const u = rng.next();
      const w = rng.next();
      if (c.kind === 'swiss') {
        // Points are spread evenly over the sheet: arc length grows roughly with the square of the angle.
        const [a, b] = [1.5 * Math.PI, 4.5 * Math.PI];
        const s = Math.sqrt(a * a + u * (b * b - a * a));
        X.set([(s * Math.cos(s)) / 7, (w - 0.5) * 3, (s * Math.sin(s)) / 7], 3 * i);
      } else {
        const s = 3 * Math.PI * (u - 0.5);
        X.set([Math.sin(s), (w - 0.5) * 2, Math.sign(s) * (Math.cos(s) - 1)], 3 * i);
      }
      for (let j = 0; j < 3; j++) X[3 * i + j] += rng.normal(0, 0.02);
      t[i] = u;
    }
    return { X, t, y: Uint8Array.from(t, (v) => Math.min(4, Math.floor(v * 5))) };
  };
  const a = draw(c.n);
  const b = draw(N_TRAIN);
  return { n: c.n, d: 3, X: a.X, y: a.y, K: 5, names: ['Strip 1', 'Strip 2', 'Strip 3', 'Strip 4', 'Strip 5'], t: a.t, side: null, trainX: b.X, trainY: b.y };
}
