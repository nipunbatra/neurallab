/** Two-variable test functions and the paths optimizers take across them. Gradients come from the autodiff engine. */
import { backward, forward, parse, type Graph } from '../autodiff/scalar';
import { RNG } from '../engine/rng';
import { Optimizer, clipGradients, scheduleFactor, type OptimizerConfig, type OptimizerKind, type ScheduleKind } from '../nn/optim';

export interface SurfaceDef {
  id: string;
  label: string;
  expr: string;
  about: string;
  view: [number, number, number, number]; // x0 x1 y0 y1
  start: [number, number];
  minima: [number, number][];
  fmin: number;
  /** Learning rates that suit each optimizer on this surface. */
  lr: Partial<Record<OptimizerKind, number>>;
}

export const SURFACES: SurfaceDef[] = [
  { id: 'bowl', label: 'Round bowl', expr: '(x^2 + y^2)/2', about: 'Equal curvature everywhere. Plain gradient descent points straight at the minimum.', view: [-4, 4, -3, 3], start: [-3.2, 2], minima: [[0, 0]], fmin: 0, lr: { sgd: 0.2, momentum: 0.05, nesterov: 0.05, rmsprop: 0.1, adam: 0.3, adamw: 0.3 } },
  { id: 'valley', label: 'Ill-conditioned valley', expr: '(x^2 + 30*y^2)/2', about: 'Thirty times steeper across the valley than along it. A step safe for y is tiny for x.', view: [-4, 4, -3, 3], start: [-3.5, 1.4], minima: [[0, 0]], fmin: 0, lr: { sgd: 0.06, momentum: 0.02, nesterov: 0.02, rmsprop: 0.05, adam: 0.3, adamw: 0.3 } },
  { id: 'rotated', label: 'Tilted valley', expr: '0.5*(0.7*x + 0.7*y)^2 + 12*(0.7*x - 0.7*y)^2', about: 'The same difficulty at 45°. Scaling each axis separately, as Adam does, no longer lines up with the valley.', view: [-4, 4, -3, 3], start: [-3.4, -1.6], minima: [[0, 0]], fmin: 0, lr: { sgd: 0.07, momentum: 0.02, nesterov: 0.02, rmsprop: 0.05, adam: 0.3, adamw: 0.3 } },
  { id: 'rosenbrock', label: 'Rosenbrock banana', expr: '(1 - x)^2 + 10*(y - x^2)^2', about: 'Finding the curved valley is easy. Following its nearly flat floor to (1, 1) is slow.', view: [-2.2, 2.2, -1.3, 3], start: [-1.6, 2.2], minima: [[1, 1]], fmin: 0, lr: { sgd: 0.01, momentum: 0.003, nesterov: 0.003, rmsprop: 0.02, adam: 0.1, adamw: 0.1 } },
  { id: 'saddle', label: 'Saddle point', expr: 'x^2/2 - y^2/2 + y^4/16', about: 'The gradient vanishes at the origin, yet it is no minimum. Starting almost on the ridge shows who escapes quickly.', view: [-4, 4, -3.4, 3.4], start: [-3, 0.01], minima: [[0, 2], [0, -2]], fmin: -1, lr: { sgd: 0.15, momentum: 0.05, nesterov: 0.05, rmsprop: 0.05, adam: 0.1, adamw: 0.1 } },
  { id: 'himmelblau', label: 'Four minima', expr: '(x^2 + y - 11)^2 + (x + y^2 - 7)^2', about: 'Himmelblau’s function. Four equal minima, and the start decides which one you reach.', view: [-5.5, 5.5, -5, 5], start: [-0.4, -0.6], minima: [[3, 2], [-2.805118, 3.131312], [-3.77931, -3.283186], [3.584428, -1.848126]], fmin: 0, lr: { sgd: 0.008, momentum: 0.003, nesterov: 0.003, rmsprop: 0.05, adam: 0.2, adamw: 0.2 } },
  { id: 'rastrigin', label: 'Many local minima', expr: 'x^2 + y^2 + 4*(2 - cos(3*x) - cos(3*y))', about: 'A bowl covered in dimples. Methods that follow the slope settle in whichever dimple catches them.', view: [-4, 4, -3.2, 3.2], start: [-3.1, 2.4], minima: [[0, 0]], fmin: 0, lr: { sgd: 0.03, momentum: 0.02, nesterov: 0.02, rmsprop: 0.05, adam: 0.3, adamw: 0.3 } },
  { id: 'plateau', label: 'Plateau and cliff', expr: '3 - 3*sigmoid(6 - 2*x^2 - 2*y^2) + 0.02*(x^2 + y^2)', about: 'Almost flat far away, then a sudden drop. Small gradients stall plain descent, while Adam rescales them.', view: [-4, 4, -3.2, 3.2], start: [-3, 1.6], minima: [[0, 0]], fmin: 3 - 3 / (1 + Math.exp(-6)), lr: { sgd: 0.3, momentum: 0.1, nesterov: 0.1, rmsprop: 0.05, adam: 0.15, adamw: 0.15 } },
];

export interface Surface {
  g: Graph;
  f(x: number, y: number): number;
  grad(x: number, y: number): [number, number];
}

export function compile(expr: string): Surface {
  const g = parse(expr);
  const other = g.vars.filter((v) => v !== 'x' && v !== 'y');
  if (other.length) throw new Error(`Use only x and y. ${other.join(', ')} has no value here.`);
  if (!g.vars.length) throw new Error('Include x or y so there is something to minimize.');
  const f = (x: number, y: number) => forward(g, { x, y });
  return {
    g, f,
    grad: (x, y) => {
      f(x, y);
      backward(g);
      const at = (n: string) => g.nodes.find((q) => q.op === 'var' && q.name === n)?.grad ?? 0;
      return [at('x'), at('y')];
    },
  };
}

export interface PathConfig {
  optimizer: OptimizerConfig;
  schedule: ScheduleKind;
  steps: number;
  start: [number, number];
  /** Standard deviation of Gaussian noise added to every gradient, imitating small batches. */
  noise: number;
  seed: number;
  clip: number; // 0 = off
}

export interface Path {
  x: Float64Array; // positions, steps + 1
  y: Float64Array;
  f: Float64Array;
  gx: Float64Array; // gradient used at each position
  gy: Float64Array;
  /** Velocity or first moment after the step leaving each position. */
  mx: Float64Array;
  my: Float64Array;
  lr: Float64Array;
  diverged: boolean;
}

export function runPath(s: Surface, c: PathConfig): Path {
  const n = c.steps + 1;
  const mk = () => new Float64Array(n).fill(NaN);
  const p: Path = { x: mk(), y: mk(), f: mk(), gx: mk(), gy: mk(), mx: mk(), my: mk(), lr: mk(), diverged: false };
  const opt = new Optimizer(c.optimizer);
  const w = Float64Array.from(c.start);
  const g = new Float64Array(2);
  const r = new RNG(c.seed);
  for (let i = 0; i < n; i++) {
    p.x[i] = w[0];
    p.y[i] = w[1];
    p.f[i] = s.f(w[0], w[1]);
    if (!Number.isFinite(p.f[i]) || Math.abs(w[0]) + Math.abs(w[1]) > 1e6) { p.diverged = true; p.f[i] = NaN; break; }
    const e = s.grad(w[0], w[1]);
    g[0] = e[0] + (c.noise ? r.normal(0, c.noise) : 0);
    g[1] = e[1] + (c.noise ? r.normal(0, c.noise) : 0);
    if (c.clip > 0) clipGradients([g], 'norm', c.clip);
    p.gx[i] = g[0];
    p.gy[i] = g[1];
    const lr = c.optimizer.lr * scheduleFactor(c.schedule, i, c.steps);
    p.lr[i] = lr;
    if (i < c.steps) opt.step([{ key: 'w', data: w, grad: g, decay: true }], lr);
    const m = opt.m.get('w');
    p.mx[i] = m ? m[0] : 0;
    p.my[i] = m ? m[1] : 0;
  }
  return p;
}

/** First step at which the objective is within `tol` of the best known value and stays there. */
export function stepsTo(p: Path, target: number): number | null {
  if (p.diverged) return null;
  let k: number | null = null;
  for (let i = p.f.length - 1; i >= 0; i--) {
    if (p.f[i] <= target) k = i;
    else break;
  }
  return k;
}

/** 2×2 Hessian from central differences of the exact gradient, with eigenvalues. */
export function curvature(s: Surface, x: number, y: number): { H: [number, number, number]; eig: [number, number] } {
  const h = 1e-4;
  const a = s.grad(x + h, y), b = s.grad(x - h, y), c = s.grad(x, y + h), d = s.grad(x, y - h);
  const xx = (a[0] - b[0]) / (2 * h);
  const yy = (c[1] - d[1]) / (2 * h);
  const xy = ((a[1] - b[1]) / (2 * h) + (c[0] - d[0]) / (2 * h)) / 2;
  const t = (xx + yy) / 2;
  const q = Math.sqrt(((xx - yy) / 2) ** 2 + xy * xy);
  return { H: [xx, xy, yy], eig: [t + q, t - q] };
}
