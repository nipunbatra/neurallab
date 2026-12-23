/** One batch through a two-layer network, recorded operation by operation with the engine that trains the playground. */
import { RNG } from '../engine/rng';
import { Tensor, softmaxCrossEntropy, softmaxRow } from '../engine/tensor';

export interface TensorNode {
  key: string;
  name: string;
  shape: [number, number];
  data: Float64Array;
  grad: Float64Array;
  kind: 'input' | 'param' | 'hidden' | 'loss';
}
export interface TensorStep {
  /** Output of the operation. */
  out: string;
  title: string;
  inputs: string[];
  forward: string;
  backward: { to: string; tex: string }[];
}
export interface TensorDemo {
  nodes: Record<string, TensorNode>;
  steps: TensorStep[];
  y: number[];
  probs: Float64Array;
  n: number;
}

export interface DemoShape { n: number; d: number; h: number; k: number }

export const STEPS: TensorStep[] = [
  { out: 'Z1', title: 'Weighted sums', inputs: ['X', 'W1', 'b1'], forward: 'Z_1 = X W_1 + b_1', backward: [{ to: 'W1', tex: '\\bar W_1 = X^\\top \\bar Z_1' }, { to: 'b1', tex: '\\bar b_1 = \\textstyle\\sum_n \\bar Z_1[n, :]' }] },
  { out: 'H', title: 'Activation', inputs: ['Z1'], forward: 'H = \\tanh(Z_1)', backward: [{ to: 'Z1', tex: '\\bar Z_1 = \\bar H \\odot (1 - H^2)' }] },
  { out: 'Z2', title: 'Output scores', inputs: ['H', 'W2', 'b2'], forward: 'Z_2 = H W_2 + b_2', backward: [{ to: 'W2', tex: '\\bar W_2 = H^\\top \\bar Z_2' }, { to: 'b2', tex: '\\bar b_2 = \\textstyle\\sum_n \\bar Z_2[n, :]' }, { to: 'H', tex: '\\bar H = \\bar Z_2 W_2^\\top' }] },
  { out: 'L', title: 'Loss', inputs: ['Z2'], forward: 'L = -\\tfrac1n \\textstyle\\sum_n \\ln \\mathrm{softmax}(Z_2[n])_{y_n}', backward: [{ to: 'Z2', tex: '\\bar Z_2 = \\tfrac1n(\\mathrm{softmax}(Z_2) - \\mathrm{onehot}(y))' }] },
];

export function runDemo(s: DemoShape, seed: number, edit?: { key: string; index: number; value: number }): TensorDemo {
  const r = new RNG(seed);
  const make = (shape: number[], sd: number) => new Tensor(Float64Array.from({ length: shape.reduce((a, b) => a * b, 1) }, () => r.normal(0, sd)), shape, true);
  const t: Record<string, Tensor> = { X: make([s.n, s.d], 1), W1: make([s.d, s.h], 0.7), b1: make([s.h], 0.3), W2: make([s.h, s.k], 0.8), b2: make([s.k], 0.3) };
  if (edit) t[edit.key].data[edit.index] = edit.value;
  const y = Array.from({ length: s.n }, (_, i) => i % s.k);
  t.Z1 = t.X.matmul(t.W1).add(t.b1);
  t.H = t.Z1.tanh();
  t.Z2 = t.H.matmul(t.W2).add(t.b2);
  t.L = softmaxCrossEntropy(t.Z2, y);
  t.L.backward();
  const probs = new Float64Array(s.n * s.k);
  for (let i = 0; i < s.n; i++) softmaxRow(t.Z2.data, i * s.k, s.k, probs);
  const kind = (k: string) => (k === 'X' ? 'input' : k === 'L' ? 'loss' : /^[Wb]/.test(k) ? 'param' : 'hidden');
  const nodes = Object.fromEntries(Object.entries(t).map(([key, q]) => [key, {
    key, name: key.replace(/(\d)/, (d) => '₀₁₂'[+d]), shape: (q.shape.length === 2 ? q.shape : [1, q.size]) as [number, number],
    data: Float64Array.from(q.data), grad: Float64Array.from(q.grad ?? new Float64Array(q.size)), kind: kind(key) as TensorNode['kind'],
  }]));
  return { nodes, steps: STEPS, y, probs, n: s.n };
}
