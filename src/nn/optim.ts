/**
 * Optimizers and learning-rate schedules, written to PyTorch's update
 * equations so exported code reproduces the same trajectory.
 *
 * Weight decay is an L2 term added to the gradient for every optimizer except
 * AdamW, which shrinks the weights directly (decoupled decay).
 */
export type OptimizerKind = 'sgd' | 'momentum' | 'nesterov' | 'rmsprop' | 'adam' | 'adamw';

export const OPTIMIZERS: { value: OptimizerKind; label: string }[] = [
  { value: 'sgd', label: 'SGD' },
  { value: 'momentum', label: 'Momentum' },
  { value: 'nesterov', label: 'Nesterov' },
  { value: 'rmsprop', label: 'RMSProp' },
  { value: 'adam', label: 'Adam' },
  { value: 'adamw', label: 'AdamW' },
];

export interface OptimizerConfig {
  kind: OptimizerKind;
  lr: number;
  momentum: number; // momentum, nesterov
  beta1: number; // adam, adamw
  beta2: number; // adam, adamw; the smoothing constant for rmsprop
  eps: number;
  weightDecay: number;
}

export const defaultOptimizer: OptimizerConfig = {
  kind: 'adam', lr: 0.01, momentum: 0.9, beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: 0,
};

export type ScheduleKind = 'constant' | 'step' | 'exponential' | 'cosine' | 'warmupCosine' | 'inverse';

export const SCHEDULES: { value: ScheduleKind; label: string }[] = [
  { value: 'constant', label: 'Constant' },
  { value: 'step', label: 'Step decay' },
  { value: 'exponential', label: 'Exponential decay' },
  { value: 'cosine', label: 'Cosine to zero' },
  { value: 'warmupCosine', label: 'Warm-up, then cosine' },
  { value: 'inverse', label: 'Inverse time' },
];

/** Multiplier on the base learning rate at `t` of `total` (both in epochs; t may be fractional). */
export function scheduleFactor(kind: ScheduleKind, t: number, total: number): number {
  const u = Math.min(1, t / Math.max(total, 1e-9));
  switch (kind) {
    case 'constant': return 1;
    case 'step': return Math.pow(0.5, Math.min(4, Math.floor(u * 5)));
    case 'exponential': return Math.pow(0.01, u);
    case 'cosine': return 0.5 * (1 + Math.cos(Math.PI * u));
    case 'warmupCosine': return u < 0.1 ? Math.max(u / 0.1, 0.01) : 0.5 * (1 + Math.cos((Math.PI * (u - 0.1)) / 0.9));
    case 'inverse': return 1 / (1 + 9 * u);
  }
}

export interface OptimTarget {
  key: string;
  data: Float64Array;
  grad: Float64Array | null;
  /** Biases and normalization gains are normally excluded from decay. */
  decay: boolean;
}

export interface OptimizerState {
  t: number;
  m: Record<string, number[]>;
  v: Record<string, number[]>;
}

export class Optimizer {
  cfg: OptimizerConfig;
  t = 0;
  /** First-moment buffer: momentum velocity, or Adam's m. */
  m = new Map<string, Float64Array>();
  /** Second-moment buffer for RMSProp and Adam. */
  v = new Map<string, Float64Array>();
  /** The change applied by the most recent step, per parameter. */
  lastUpdate = new Map<string, Float64Array>();

  constructor(cfg: OptimizerConfig) {
    this.cfg = cfg;
  }

  private buf(map: Map<string, Float64Array>, key: string, n: number): Float64Array {
    let b = map.get(key);
    if (!b || b.length !== n) map.set(key, (b = new Float64Array(n)));
    return b;
  }

  step(targets: OptimTarget[], lr = this.cfg.lr): void {
    const { kind, momentum: mu, beta1, beta2, eps, weightDecay } = this.cfg;
    this.t++;
    const t = this.t;
    for (const p of targets) {
      if (!p.grad) continue;
      const n = p.data.length;
      const w = p.data;
      const G = p.grad;
      const du = this.buf(this.lastUpdate, p.key, n);
      const wd = p.decay ? weightDecay : 0;
      if (kind === 'sgd') {
        for (let i = 0; i < n; i++) w[i] += du[i] = -lr * (G[i] + wd * w[i]);
      } else if (kind === 'momentum' || kind === 'nesterov') {
        const m = this.buf(this.m, p.key, n);
        for (let i = 0; i < n; i++) {
          const g = G[i] + wd * w[i];
          m[i] = t === 1 ? g : mu * m[i] + g;
          w[i] += du[i] = -lr * (kind === 'nesterov' ? g + mu * m[i] : m[i]);
        }
      } else if (kind === 'rmsprop') {
        const v = this.buf(this.v, p.key, n);
        for (let i = 0; i < n; i++) {
          const g = G[i] + wd * w[i];
          v[i] = beta2 * v[i] + (1 - beta2) * g * g;
          w[i] += du[i] = (-lr * g) / (Math.sqrt(v[i]) + eps);
        }
      } else {
        const m = this.buf(this.m, p.key, n);
        const v = this.buf(this.v, p.key, n);
        const c1 = 1 - Math.pow(beta1, t);
        const c2 = 1 - Math.pow(beta2, t);
        const coupled = kind === 'adam' ? wd : 0;
        const decoupled = kind === 'adamw' ? wd : 0;
        for (let i = 0; i < n; i++) {
          const g = G[i] + coupled * w[i];
          m[i] = beta1 * m[i] + (1 - beta1) * g;
          v[i] = beta2 * v[i] + (1 - beta2) * g * g;
          du[i] = -lr * decoupled * w[i] - (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + eps);
          w[i] += du[i];
        }
      }
    }
  }

  getState(): OptimizerState {
    const dump = (m: Map<string, Float64Array>) => Object.fromEntries([...m].map(([k, a]) => [k, Array.from(a)]));
    return { t: this.t, m: dump(this.m), v: dump(this.v) };
  }
  setState(s: OptimizerState): void {
    this.t = s.t;
    this.m = new Map(Object.entries(s.m).map(([k, a]) => [k, Float64Array.from(a)]));
    this.v = new Map(Object.entries(s.v).map(([k, a]) => [k, Float64Array.from(a)]));
  }
}

export type ClipMode = 'none' | 'norm' | 'value';

/** Clips in place and returns the global L2 norm measured before clipping. */
export function clipGradients(grads: (Float64Array | null)[], mode: ClipMode, limit: number): number {
  let s = 0;
  for (const g of grads) if (g) for (let i = 0; i < g.length; i++) s += g[i] * g[i];
  const norm = Math.sqrt(s);
  if (mode === 'norm' && norm > limit) {
    const k = limit / (norm + 1e-6);
    for (const g of grads) if (g) for (let i = 0; i < g.length; i++) g[i] *= k;
  } else if (mode === 'value') {
    for (const g of grads) if (g) for (let i = 0; i < g.length; i++) g[i] = Math.max(-limit, Math.min(limit, g[i]));
  }
  return norm;
}
