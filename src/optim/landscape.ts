/**
 * Slices of a real network's loss surface. Every picture is a plane θ₀ + a·d₁ + b·d₂ through a
 * space with as many dimensions as the network has parameters, and the directions are reported
 * with the picture because a different pair would give a different picture.
 */
import { eigSym } from '../engine/linalg';
import { RNG } from '../engine/rng';
import { noGrad, Tensor } from '../engine/tensor';
import type { Model } from '../nn/model';
import { Session, type LabConfig } from '../nn/session';
import type { OptimizerConfig } from '../nn/optim';

export type Directions = 'trajectory' | 'random' | 'randomFilter' | 'endpoints';

export interface SliceConfig {
  config: LabConfig;
  optimizers: OptimizerConfig[];
  epochs: number;
  directions: Directions;
  grid: number;
  seed: number;
  /** Half-width of the window for random directions, in units of the direction vectors. */
  radius: number;
}

export interface SlicePath {
  a: Float64Array;
  b: Float64Array;
  loss: Float64Array;
  epoch: Float64Array;
  /** Share of the squared distance travelled that lies inside the drawn plane. */
  inPlane: number;
}

export interface Slice {
  G: number;
  loss: Float64Array;
  a0: number; a1: number; b0: number; b1: number;
  paths: SlicePath[];
  parameters: number;
  norms: [number, number];
  cosine: number;
  /** Share of trajectory variance along each direction, for 'trajectory'. */
  explained: [number, number] | null;
  centreLoss: number;
  description: string;
}

const dot = (a: Float64Array, b: Float64Array) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const scale = (a: Float64Array, k: number) => a.map((v) => v * k);
const minus = (a: Float64Array, b: Float64Array) => a.map((v, i) => v - b[i]);

export interface Trajectory { points: Float64Array[]; loss: number[]; epoch: number[] }

export function trainPath(cfg: LabConfig, opt: OptimizerConfig, epochs: number, max = 80): Trajectory {
  const s = new Session({ ...cfg, train: { ...cfg.train, optimizer: opt, epochs, earlyStopping: false } });
  const every = Math.max(1, Math.round(epochs / max));
  const t: Trajectory = { points: [s.trainer.model.flatten()], loss: [s.history[0].train], epoch: [0] };
  while (!s.done) {
    s.stepEpoch();
    if (s.trainer.epoch % every === 0 || s.done) {
      const h = s.history[s.history.length - 1];
      if (!Number.isFinite(h.train)) break;
      t.points.push(s.trainer.model.flatten());
      t.loss.push(h.train);
      t.epoch.push(s.trainer.epoch);
    }
  }
  return t;
}

/** Rescales each unit's incoming weights in `d` to the norm of the same weights in the model (Li et al., 2018). Biases stay fixed. */
export function filterNormalize(d: Float64Array, model: Model): Float64Array {
  const out = d.slice();
  let o = 0;
  for (const p of model.params.values()) {
    const n = p.tensor.size;
    if (p.kind !== 'weight') out.fill(0, o, o + n);
    else {
      const units = p.tensor.shape[p.tensor.shape.length - 1];
      for (let u = 0; u < units; u++) {
        let a = 0;
        let b = 0;
        for (let i = u; i < n; i += units) { a += d[o + i] ** 2; b += p.tensor.data[i] ** 2; }
        const k = a > 0 ? Math.sqrt(b / a) : 0;
        for (let i = u; i < n; i += units) out[o + i] = d[o + i] * k;
      }
    }
    o += n;
  }
  return out;
}

/** Two leading principal directions of the rows of P (few rows, many columns), through the small Gram matrix. */
export function leading(P: Float64Array[]): { d: [Float64Array, Float64Array]; ratio: [number, number] } {
  const n = P.length;
  const G = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) G[i * n + j] = G[j * n + i] = dot(P[i], P[j]);
  const e = eigSym(G, n);
  const total = e.values.reduce((s, v) => s + Math.max(v, 0), 0) || 1;
  const dir = (k: number) => {
    const v = new Float64Array(P[0].length);
    for (let i = 0; i < n; i++) for (let j = 0; j < v.length; j++) v[j] += e.vectors[i * n + k] * P[i][j];
    const m = Math.sqrt(dot(v, v)) || 1;
    return scale(v, 1 / m);
  };
  return { d: [dir(0), dir(1)], ratio: [e.values[0] / total, Math.max(e.values[1], 0) / total] };
}

export function computeSlice(c: SliceConfig, tick?: (d: number) => void): Slice {
  const trs = c.optimizers.map((o, i) => { const t = trainPath(c.config, o, c.epochs); tick?.(((i + 1) / c.optimizers.length) * 0.5); return t; });
  const s = new Session(c.config);
  const model = s.trainer.model;
  const end = trs[0].points[trs[0].points.length - 1];
  const N = end.length;
  const rng = new RNG(c.seed);
  let d1: Float64Array;
  let d2: Float64Array;
  let explained: Slice['explained'] = null;
  let description: string;
  if (c.directions === 'trajectory') {
    const all = trs.flatMap((t) => t.points.map((p) => minus(p, end)));
    const L = leading(all);
    [d1, d2] = L.d;
    explained = L.ratio;
    description = 'The two principal directions of every checkpoint visited, measured from the final weights. This plane was chosen because the paths lie close to it.';
  } else if (c.directions === 'endpoints') {
    const start = trs[0].points[0];
    d1 = minus(start, end);
    const r = Float64Array.from({ length: N }, () => rng.normal());
    const k = dot(r, d1) / dot(d1, d1);
    d2 = r.map((v, i) => v - k * d1[i]);
    d2 = scale(d2, Math.sqrt(dot(d1, d1) / dot(d2, d2)));
    description = 'The first axis runs from the final weights (0) to the initial weights (1). The second is random, perpendicular to it, and just as long.';
  } else {
    d1 = Float64Array.from({ length: N }, () => rng.normal());
    d2 = Float64Array.from({ length: N }, () => rng.normal());
    if (c.directions === 'randomFilter') {
      model.unflatten(end);
      d1 = filterNormalize(d1, model);
      d2 = filterNormalize(d2, model);
      description = 'Two random directions, rescaled unit by unit to the size of the trained weights. This makes the sharpness of different networks comparable. Biases are held fixed.';
    } else {
      d1 = scale(d1, 1 / Math.sqrt(dot(d1, d1)));
      d2 = scale(d2, 1 / Math.sqrt(dot(d2, d2)));
      description = 'Two random directions of unit length through the final weights.';
    }
  }
  const { X, y } = s.split(0);
  // The running statistics of batch normalization depend on the history of training, not on the weights. Measuring
  // them again from the whole training set at every point makes the loss a function of the weights alone.
  const normalized = s.info.graph.nodes.some((n) => n.type === 'batchnorm');
  const lossOf = (w: Float64Array): number => {
    model.unflatten(w);
    if (normalized) noGrad(() => model.forward(new Tensor(X, [y.length, X.length / y.length]), { calibrate: true }));
    return s.trainer.evalLoss(X, y);
  };
  if (normalized) {
    for (const t of trs) t.loss = t.points.map(lossOf);
    description += ' At every point, batch normalization uses means and variances measured again from the whole training set.';
  }
  const n11 = dot(d1, d1), n22 = dot(d2, d2), n12 = dot(d1, d2);
  const det = n11 * n22 - n12 * n12;
  const paths: SlicePath[] = trs.map((t) => {
    const a = new Float64Array(t.points.length);
    const b = new Float64Array(t.points.length);
    let inside = 0;
    let whole = 0;
    t.points.forEach((p, i) => {
      const q = minus(p, end);
      const u = dot(q, d1), v = dot(q, d2);
      a[i] = (n22 * u - n12 * v) / det;
      b[i] = (n11 * v - n12 * u) / det;
      inside += a[i] * a[i] * n11 + 2 * a[i] * b[i] * n12 + b[i] * b[i] * n22;
      whole += dot(q, q);
    });
    return { a, b, loss: Float64Array.from(t.loss), epoch: Float64Array.from(t.epoch), inPlane: whole ? inside / whole : 1 };
  });
  let [a0, a1, b0, b1] = [-c.radius, c.radius, -c.radius, c.radius];
  if (c.directions === 'trajectory' || c.directions === 'endpoints') {
    const A = paths.flatMap((p) => [...p.a]);
    const B = paths.flatMap((p) => [...p.b]);
    [a0, a1, b0, b1] = [Math.min(...A), Math.max(...A), Math.min(...B), Math.max(...B)];
    const pad = Math.max(a1 - a0, b1 - b0, 1e-6) * 0.2;
    a0 -= pad; a1 += pad;
    const mid = (b0 + b1) / 2;
    const half = Math.max((b1 - b0) / 2 + pad, (a1 - a0) * 0.32);
    b0 = mid - half; b1 = mid + half;
  }
  const at = (a: number, b: number) => {
    const w = new Float64Array(N);
    for (let i = 0; i < N; i++) w[i] = end[i] + a * d1[i] + b * d2[i];
    return lossOf(w);
  };
  const G = c.grid;
  const loss = new Float64Array(G * G);
  for (let r = 0; r < G; r++) {
    for (let q = 0; q < G; q++) loss[r * G + q] = at(a0 + ((q + 0.5) / G) * (a1 - a0), b1 - ((r + 0.5) / G) * (b1 - b0));
    tick?.(0.5 + (0.5 * (r + 1)) / G);
  }
  return {
    G, loss, a0, a1, b0, b1, paths, parameters: N, norms: [Math.sqrt(n11), Math.sqrt(n22)], cosine: n12 / Math.sqrt(n11 * n22), explained,
    centreLoss: at(0, 0), description,
  };
}
