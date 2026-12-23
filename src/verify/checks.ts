/**
 * Numerical checks that run on the reader's own machine and in the test suite.
 * Reference values come from PyTorch and scikit-learn (see reference/generate_fixtures.py).
 */
import * as C from '../classical';
import { TEST, TRAIN, VAL } from '../data/tabular';
import { classificationReport, prCurve, rocCurve } from '../engine/metrics';
import { RNG } from '../engine/rng';
import * as t from '../engine/tensor';
import { Tensor } from '../engine/tensor';
import { analyzeGraph, buildMlp, makeNode, type Activation, type GraphSpec, type NodeSpec } from '../nn/layers';
import { Model, applyActivation } from '../nn/model';
import { Optimizer, defaultOptimizer, type OptimizerKind } from '../nn/optim';
import { Session, defaultConfig, type LabConfig } from '../nn/session';
import { Trainer, defaultTrain, lossTensor, toProbabilities, type LossKind } from '../nn/trainer';
import activationsFx from '../../tests/fixtures/activations.json';
import attentionFx from '../../tests/fixtures/attention.json';
import classicalFx from '../../tests/fixtures/classical.json';
import convFx from '../../tests/fixtures/conv.json';
import lossesFx from '../../tests/fixtures/losses.json';
import mlpFx from '../../tests/fixtures/mlp.json';
import normFx from '../../tests/fixtures/norm.json';
import optimizersFx from '../../tests/fixtures/optimizers.json';
import recurrentFx from '../../tests/fixtures/recurrent.json';
import transformerFx from '../../tests/fixtures/transformer.json';

export type Group = 'gradients' | 'pytorch' | 'sklearn' | 'shapes' | 'training';
export interface Outcome {
  id: string;
  group: Group;
  name: string;
  /** Largest error found. Null for checks that are simply true or false. */
  error: number | null;
  limit: number | null;
  ok: boolean;
  ms: number;
  /** Set when the check threw instead of finishing. */
  problem?: string;
}
interface Check { id: string; group: Group; name: string; limit: number | null; run(): number | boolean }

interface Arr { shape: number[]; data: number[] }
// The fixtures are plain JSON; their shapes are known to the script that wrote them.
type Any = any;
const T = (a: Arr, grad = false) => new Tensor(Float64Array.from(a.data), a.shape, grad);

/** Largest absolute difference, scaled by max(1, |expected|). Infinite when lengths differ or a value is not a number. */
export function gap(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) return Infinity;
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const e = Math.abs(a[i] - b[i]) / Math.max(1, Math.abs(b[i]));
    if (!(e <= m)) m = Number.isNaN(e) ? Infinity : e;
  }
  return m;
}

/** Backpropagated gradient of Σ c·f(x), for random c, against central differences in every input. */
export function gradientGap(f: (...x: Tensor[]) => Tensor, inputs: Tensor[], seed = 5): number {
  const r = new RNG(seed);
  const probe = f(...inputs);
  const c = new Tensor(Float64Array.from({ length: probe.size }, () => r.normal()), probe.shape);
  const scalar = () => t.sum(t.mul(f(...inputs), c));
  for (const x of inputs) x.grad = null;
  scalar().backward();
  return Math.max(...inputs.map((x) => gap(x.grad ?? [], t.numericalGradient(() => t.noGrad(() => scalar().item()), x))));
}

const make = () => {
  const r = new RNG(3);
  return (...shape: number[]) => new Tensor(Float64Array.from({ length: t.sizeOf(shape) }, () => r.normal()), shape, true);
};
const single = (shape: number[], ...nodes: NodeSpec[]): GraphSpec => ({ nodes: [makeNode('input', 'x', [], { shape }), ...nodes], output: nodes[nodes.length - 1].id });
const load = (m: Model, node: string, p: Record<string, Arr>) => { for (const [k, v] of Object.entries(p)) m.p(node, k).data.set(v.data); };

/** Gradients of a whole layer: its input and all of its parameters. */
function layerGap(shape: number[], node: NodeSpec, training = false): number {
  const rand = make();
  const m = new Model(single(shape, node), 2);
  const x = rand(2, ...shape);
  const params = [...m.params.values()].map((p) => p.tensor);
  return gradientGap(() => m.forward(x, { training }), [x, ...params]);
}

const ops: [string, () => number][] = [
  ['Addition with broadcasting', () => { const r = make(); return gradientGap((a, b) => t.add(a, b), [r(3, 4), r(4)]); }],
  ['Multiplication with broadcasting', () => { const r = make(); return gradientGap((a, b) => t.mul(a, b), [r(3, 1, 4), r(2, 1)]); }],
  ['Matrix product', () => { const r = make(); return gradientGap(t.matmul, [r(3, 4), r(4, 2)]); }],
  ['Batched matrix product', () => { const r = make(); return gradientGap(t.matmul, [r(2, 2, 3, 4), r(2, 2, 4, 3)]); }],
  ['Softmax', () => gradientGap(t.softmax, [make()(3, 5)])],
  ['Log-softmax', () => gradientGap(t.logSoftmax, [make()(3, 5)])],
  ['Table look-up with repeated rows', () => gradientGap((a) => t.gather(a, [2, 0, 2, 1], [2, 2]), [make()(3, 4)])],
  ['Convolution, stride 2, padded', () => { const r = make(); return gradientGap((x, w) => t.conv2d(x, w, 2, 'same'), [r(2, 5, 5, 2), r(3, 3, 2, 3)]); }],
  ['Max pooling', () => gradientGap((x) => t.maxPool2d(x, 2), [make()(1, 4, 4, 2)])],
  ['Average pooling, padded', () => gradientGap((x) => t.avgPool2d(x, 3, 2, 'same'), [make()(1, 5, 5, 2)])],
];
const smooth: Activation[] = ['tanh', 'sigmoid', 'relu', 'leakyRelu', 'elu', 'gelu', 'softplus', 'swish'].filter((a) => a in (activationsFx as Any).f) as Activation[];
const layers: [string, () => number][] = [
  ['Dense layer', () => layerGap([4], makeNode('dense', 'l', ['x'], { units: 3, activation: 'tanh' }))],
  ['Convolutional layer', () => layerGap([5, 5, 2], makeNode('conv2d', 'l', ['x'], { filters: 3, kernel: 3, activation: 'tanh' }))],
  ['Batch normalization', () => gradientGap((x) => t.batchNormTrain(x).out, [make()(6, 3)])],
  ['Layer normalization', () => layerGap([3, 5], makeNode('layernorm', 'l', ['x']))],
  ['Recurrent layer, through time', () => layerGap([5, 3], makeNode('rnn', 'l', ['x'], { cell: 'rnn', units: 4 }))],
  ['GRU, through time', () => layerGap([5, 3], makeNode('rnn', 'l', ['x'], { cell: 'gru', units: 4 }))],
  ['LSTM, through time', () => layerGap([5, 3], makeNode('rnn', 'l', ['x'], { cell: 'lstm', units: 4 }))],
  ['Multi-head attention with a causal mask', () => layerGap([4, 6], makeNode('attention', 'l', ['x'], { heads: 2, causal: true }))],
  ['Transformer block', () => layerGap([4, 6], makeNode('transformer', 'l', ['x'], { heads: 2, ff: 8, causal: true, activation: 'gelu' }))],
];

const relative = (a: Tensor, b: Arr) => gap(a.data, b.data);
const pytorch: [string, number, () => number][] = [
  ['Activation functions and their slopes', 1e-10, () => {
    const f = activationsFx as Any;
    return Math.max(...Object.keys(f.f).map((k) => { const x = T(f.x, true); const y = applyActivation(x, k as Activation); y.sum().backward(); return Math.max(relative(y, f.f[k].y), gap(x.grad!, f.f[k].g.data)); }));
  }],
  ['Loss functions and their gradients', 1e-10, () => {
    const f = lossesFx as Any;
    return Math.max(...Object.keys(f).map((k) => { const x = T(f[k].x, true); const l = lossTensor(k as LossKind, x, f[k].y); l.backward(); return Math.max(gap([l.item()], [f[k].loss]), gap(x.grad!, f[k].g.data)); }));
  }],
  ['A network: outputs, gradients, three Adam steps', 1e-9, () => {
    const f = mlpFx as Any;
    const m = new Model({ output: 'o', nodes: [makeNode('input', 'x', [], { shape: [2] }), makeNode('dense', 'a', ['x'], { units: 5, activation: 'tanh' }), makeNode('dense', 'b', ['a'], { units: 4, activation: 'relu' }), makeNode('dense', 'o', ['b'], { units: 3, activation: 'linear' })] });
    const keys = ['a/W', 'a/b', 'b/W', 'b/b', 'o/W', 'o/b'];
    keys.forEach((k, i) => m.params.get(k)!.tensor.data.set(f.init[i].data));
    const out = m.forward(T(f.X));
    const l = lossTensor('crossEntropy', out, f.y);
    l.backward();
    const e = [relative(out, f.out), gap([l.item()], [f.loss]), ...keys.map((k, i) => gap(m.params.get(k)!.tensor.grad!, f.grads[i].data))];
    const tr = new Trainer(m, 'crossEntropy', { X: Float64Array.from(f.X.data), y: Float64Array.from(f.y), n: 12, shape: [2] }, { ...defaultTrain, batchSize: 12, optimizer: { ...defaultOptimizer, lr: 0.05 } });
    e.push(gap([0, 1, 2].map(() => tr.stepBatch().loss), f.adamLosses), ...keys.map((k, i) => gap(m.params.get(k)!.tensor.data, f.final[i].data)));
    return Math.max(...e);
  }],
  ['Convolution in five geometries, with gradients', 1e-9, () => Math.max(...(convFx as Any).conv.map((c: Any) => {
    const x = T(c.x, true), w = T(c.w, true), y = t.conv2d(x, w, c.s, c.pad);
    y.square().sum().backward();
    return Math.max(relative(y, c.y), gap(x.grad!, c.gx.data), gap(w.grad!, c.gw.data));
  }))],
  ['Layer and batch normalization', 1e-8, () => {
    const { ln, bn } = normFx as Any;
    const x = T(ln.x, true), g = T(ln.g, true), b = T(ln.b, true), y = t.layerNorm(x, g, b);
    y.pow(3).sum().backward();
    const m = new Model(single([5], makeNode('batchnorm', 'n', ['x'])));
    load(m, 'n', { gamma: bn.g, beta: bn.b });
    const train = relative(m.forward(T(bn.x), { training: true }), bn.y);
    return Math.max(relative(y, ln.y), gap(x.grad!, ln.gx.data), gap(g.grad!, ln.gg.data), train, gap(m.buffers.get('n/var')!, bn.var.data), relative(m.forward(T(bn.x)), bn.yeval));
  }],
  ...(['rnn', 'gru', 'lstm'] as const).map((cell): [string, number, () => number] => [`${{ rnn: 'Recurrent network', gru: 'GRU', lstm: 'LSTM' }[cell]} over six time steps, with gradients`, 1e-9, () => {
    const f = (recurrentFx as Any)[cell];
    const m = new Model(single([6, 3], makeNode('rnn', 'r', ['x'], { cell, units: 4, returnSequences: true })));
    load(m, 'r', { W: f.W, U: f.U, b: f.b, c: f.c });
    const x = T(f.x, true), y = m.forward(x);
    y.slice(1, 5, 6).square().sum().backward();
    return Math.max(relative(y, f.seq), gap(x.grad!, f.gx.data), gap(m.p('r', 'W').grad!, f.gW.data), gap(m.p('r', 'U').grad!, f.gU.data));
  }]),
  ['Causal multi-head attention, with its weights', 1e-9, () => {
    const { x: fx, y: fy, attn, gx, ...p } = attentionFx as Any;
    const m = new Model(single([5, 6], makeNode('attention', 'a', ['x'], { heads: 2, causal: true })));
    load(m, 'a', p);
    const x = T(fx, true);
    let A = Infinity;
    const y = m.forward(x, { hook: (_, s, v) => { if (s === 'attn') A = relative(v, attn); } });
    y.square().sum().backward();
    return Math.max(A, relative(y, fy), gap(x.grad!, gx.data));
  }],
  ['Transformer block', 1e-9, () => {
    const f = transformerFx as Any;
    const m = new Model(single([5, 6], makeNode('transformer', 't', ['x'], { heads: 2, ff: 10, causal: true, activation: 'gelu' })));
    load(m, 't', f.p);
    const x = T(f.x, true), y = m.forward(x);
    y.square().sum().backward();
    return Math.max(relative(y, f.y), gap(x.grad!, f.gx.data));
  }],
  ...(['sgd', 'momentum', 'nesterov', 'rmsprop', 'adam', 'adamw'] as OptimizerKind[]).map((kind): [string, number, () => number] => [`${{ sgd: 'Gradient descent', momentum: 'Momentum', nesterov: 'Nesterov momentum', rmsprop: 'RMSProp', adam: 'Adam', adamw: 'AdamW' }[kind as string]}, eight updates with weight decay`, 1e-9, () => {
    const f = optimizersFx as Any;
    const o = new Optimizer({ ...defaultOptimizer, kind, lr: 0.1, beta2: 0.99, weightDecay: 0.03 });
    const w = Float64Array.from(f.w0.data as number[]);
    let e = 0;
    for (let s = 0; s < 8; s++) {
      o.step([{ key: 'w', data: w, grad: Float64Array.from(f.G.data.slice(s * 6, s * 6 + 6) as number[]), decay: true }]);
      e = Math.max(e, gap(w, f.traj[kind].data.slice(s * 6, s * 6 + 6)));
    }
    return e;
  }]),
];

const F = classicalFx as Any;
const arr = (v: number[]) => Float64Array.from(v);
const two = () => {
  const keep = (F.y as number[]).flatMap((v, i) => (v < 2 ? [i] : []));
  return { X: arr(keep.flatMap((i) => [F.X.data[2 * i], F.X.data[2 * i + 1]])), y: arr(keep.map((i) => F.y[i])) };
};
const sklearn: [string, number, () => number][] = [
  ['Polynomial least squares', 1e-8, () => gap(C.fitPolynomialRegression(arr(F.x1.data), 1, arr(F.y1), 5).predict(arr(F.q1.data)), F.poly)],
  ['Logistic regression, two and three classes', 1e-6, () => { const b = two(); return Math.max(gap(C.fitLogistic(b.X, 2, b.y, 2, 1, 1e-2).proba(arr(F.Q.data)), F.logisticBinary.data), gap(C.fitLogistic(arr(F.X.data), 2, arr(F.y), 3, 1, 1e-2).proba(arr(F.Q.data)), F.logisticMulti.data)); }],
  ['Gaussian naive Bayes', 1e-9, () => gap(C.fitGaussianNB(arr(F.X.data), 2, arr(F.y), 3).proba(arr(F.Q.data)), F.gnb.data)],
  ['Nearest neighbours', 1e-12, () => gap(C.fitKnnClassifier(arr(F.X.data), 2, arr(F.y), 3, 5).proba(arr(F.Q.data)), F.knn.data)],
  ['Decision tree', 1e-12, () => gap(C.treesClassifier([C.growTree(arr(F.X.data), 2, arr(F.y), 3, { maxDepth: 3, minLeaf: 1 })], 2, 3).proba(arr(F.Q.data)), F.tree.p.data)],
  ['Support vector machine, Gaussian kernel', 1e-5, () => { const b = two(); return gap(C.fitBinarySvm(b.X, 2, b.y.map((v) => (v ? 1 : -1)), 1.5, { kind: 'rbf', length: 1, variance: 1 }, 1e-9).decision(arr(F.Q.data)), F.svmRbf.f); }],
  ['Kernel ridge regression', 1e-9, () => gap(C.fitKernelRidge(arr(F.x1.data), 1, arr(F.y1), { kind: 'rbf', length: 0.8, variance: 1 }, 0.1).predict(arr(F.q1.data)), F.kernelRidge)],
  ['Gaussian process: mean, deviation, evidence', 1e-7, () => { const g = C.fitGP(arr(F.x1.data), 1, arr(F.y1), { kind: 'rbf', length: 0.9, variance: 1.7 }, 0.2); const q = arr(F.q1.data); return Math.max(gap(g.predict(q), F.gpRbf.mean), gap(g.std(q).total, F.gpRbf.sd), gap([g.logMarginal], [F.gpRbf.lml])); }],
  ['Principal components', 1e-10, () => { const p = C.pca(arr(F.X.data), 2); return Math.max(gap(p.variance, F.pca.var), gap([p.components[0], p.components[2]].map(Math.abs), F.pca.comp.data.slice(0, 2))); }],
  ['Linear discriminant analysis', 1e-9, () => gap(C.fitFisher(arr(F.X.data), 2, arr(F.y), 3).proba(arr(F.Q.data)), F.lda.data)],
  ['Precision, recall, F1, ROC area, average precision', 1e-10, () => { const m = F.metrics; const r = classificationReport(m.y, m.P.data, 3); return Math.max(gap([r.accuracy, r.nll], [m.acc, m.nll]), gap(r.perClass.map((c) => c.precision), m.prec), gap(r.perClass.map((c) => c.recall), m.rec), gap(r.perClass.map((c) => c.f1), m.f1), gap([rocCurve(m.y, m.P.data, 3, 1).auc, prCurve(m.y, m.P.data, 3, 1).auc], [m.auc1, m.ap1])); }],
];

const zoo: [string, number[], NodeSpec][] = [
  ['dense', [5], makeNode('dense', 'l', ['x'], { units: 7 })],
  ['convolution', [9, 9, 2], makeNode('conv2d', 'l', ['x'], { filters: 4, kernel: 3, stride: 2, padding: 'valid' })],
  ['pooling', [8, 8, 3], makeNode('maxpool', 'l', ['x'])],
  ['batch normalization', [6], makeNode('batchnorm', 'l', ['x'])],
  ['embedding', [5], makeNode('embedding', 'l', ['x'], { vocab: 9, dim: 4 })],
  ['LSTM', [6, 3], makeNode('rnn', 'l', ['x'], { cell: 'lstm', units: 5 })],
  ['attention', [6, 8], makeNode('attention', 'l', ['x'], { heads: 2 })],
  ['Transformer block', [6, 8], makeNode('transformer', 'l', ['x'], { heads: 2, ff: 12 })],
];

const cfg = (p: Partial<LabConfig> = {}): LabConfig => ({ ...structuredClone(defaultConfig), ...p });
const run = (s: Session, n: number) => { for (let i = 0; i < n; i++) s.stepEpoch(); return s; };
const same = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.prototype.every.call(a, (v: number, i: number) => Object.is(v, b[i]));

const training: [string, number | null, () => number | boolean][] = [
  ['The same seed gives the same weights, bit for bit', null, () => same(run(new Session(cfg()), 10).trainer.model.flatten(), run(new Session(cfg()), 10).trainer.model.flatten())],
  ['Another seed gives other weights', null, () => !same(new Session(cfg({ seed: 1 })).trainer.model.flatten(), new Session(cfg({ seed: 2 })).trainer.model.flatten())],
  ['A saved checkpoint continues exactly where it stopped, dropout included', null, () => {
    const c = cfg({ net: { ...defaultConfig.net, dropout: 0.3, norm: 'batch' } });
    const a = run(new Session(c), 3);
    const saved = JSON.parse(JSON.stringify(a.trainer.getState()));
    for (let i = 0; i < 12; i++) a.stepBatch();
    const b = new Session(c);
    b.trainer.setState(saved);
    for (let i = 0; i < 12; i++) b.stepBatch();
    return same(a.trainer.model.flatten(), b.trainer.model.flatten());
  }],
  ['Training, validation and test sets do not overlap', null, () => {
    const p = new Session(cfg()).prep;
    const all = [...p.idx[0], ...p.idx[1], ...p.idx[2]];
    return new Set(all).size === p.ds.n && all.length === p.ds.n && [TRAIN, VAL, TEST].every((k) => p.idx[k].every((i) => p.ds.split[i] === k));
  }],
  ['Changing the test set changes nothing about training', null, () => same(run(new Session(cfg()), 8).trainer.model.flatten(), run(new Session(cfg({ data: { ...defaultConfig.data, shift: 'translate', shiftAmount: 1 } })), 8).trainer.model.flatten())],
  ['The scaler is fitted on training points only', 1e-12, () => {
    const p = new Session(cfg({ scaler: 'standard' })).prep;
    const n = p.idx[0].length;
    let e = 0;
    for (let j = 0; j < p.d; j++) {
      let m = 0, v = 0;
      for (const i of p.idx[0]) m += p.X[i * p.d + j] / n;
      for (const i of p.idx[0]) v += (p.X[i * p.d + j] - m) ** 2 / n;
      e = Math.max(e, Math.abs(m), Math.abs(v - 1));
    }
    return e;
  }],
  ['The picture on screen equals a separate calculation from the weights', 1e-6, () => {
    // tanh, tanh, logit, written out by hand on purpose: it shares no code with the model.
    const s = run(new Session(cfg()), 15);
    const G = 9;
    const f = s.outputField(G);
    const D = s.info.domain;
    const W = new Map([...s.trainer.model.params].map(([k, p]) => [k, p.tensor] as const));
    const dense = (v: number[], id: string) => { const w = W.get(`${id}/W`)!; const b = W.get(`${id}/b`)!; const n = w.shape[1]; return Array.from({ length: n }, (_, j) => v.reduce((a, q, i) => a + q * w.data[i * n + j], b.data[j])); };
    let e = 0;
    for (let r = 0; r < G; r++) for (let c = 0; c < G; c++) {
      let v = [...s.prep.transform(Float64Array.of(D.x0 + ((c + 0.5) / G) * (D.x1 - D.x0), D.y1 - ((r + 0.5) / G) * (D.y1 - D.y0)))];
      for (const id of s.info.graph.nodes.map((q) => q.id).filter((q) => /^h\d+$/.test(q))) v = dense(v, id).map(Math.tanh);
      e = Math.max(e, Math.abs(f[(r * G + c) * 2 + 1] - toProbabilities(Float64Array.from(dense(v, 'out')), 1, 2)[1]));
    }
    return e;
  }],
];

const wrap = (group: Group, limit: number) => ([name, f]: [string, () => number], i: number): Check => ({ id: `${group}-${name}-${i}`, group, name, limit, run: f });
export const CHECKS: Check[] = [
  ...ops.map(wrap('gradients', 1e-6)),
  { id: 'activations', group: 'gradients', name: `${smooth.length} activation functions`, limit: 1e-6, run: () => Math.max(...smooth.map((a) => gradientGap((x) => applyActivation(x, a), [make()(9)]))) },
  ...layers.map(wrap('gradients', 1e-6)),
  { id: 'control', group: 'gradients', name: 'A gradient made wrong on purpose is caught', limit: null, run: () => {
    // The value is exactly x², but a detached part hides 0.1% of it from backpropagation.
    const wrong = (x: Tensor) => t.add(t.mul(t.square(x), 1.001), new Tensor(x.data.map((v) => -0.001 * v * v), x.shape));
    return gradientGap(wrong, [make()(4)]) > 1e-4;
  } },
  ...pytorch.map(([name, limit, f], i): Check => ({ id: `pytorch-${i}`, group: 'pytorch', name, limit, run: f })),
  ...sklearn.map(([name, limit, f], i): Check => ({ id: `sklearn-${i}`, group: 'sklearn', name, limit, run: f })),
  ...zoo.map(([name, shape, node]): Check => ({
    id: `shape-${name}`, group: 'shapes', name: `Announced shape and parameter count: ${name}`, limit: null,
    run: () => {
      const g = single(shape, node);
      const a = analyzeGraph(g);
      const m = new Model(g);
      const x = node.type === 'embedding' ? new Tensor(Float64Array.from({ length: 3 * t.sizeOf(shape) }, (_, i) => i % 9), [3, ...shape]) : make()(3, ...shape);
      const y = m.forward(x);
      const real = [...m.params.values()].reduce((s, p) => s + p.tensor.size, 0);
      return String(y.shape) === String([3, ...(a.nodes[node.id].shape ?? [])]) && real === a.totalParams;
    },
  })),
  { id: 'count-mlp', group: 'shapes', name: 'A 2–8–5–3 network has 24 + 45 + 18 = 87 parameters', limit: null, run: () => analyzeGraph(buildMlp({ inputDim: 2, hidden: [8, 5], outputDim: 3, activation: 'relu' })).totalParams === 87 },
  ...training.map(([name, limit, f], i): Check => ({ id: `training-${i}`, group: 'training', name, limit, run: f })),
];

export function runCheck(c: Check): Outcome {
  const t0 = performance.now();
  const base = { id: c.id, group: c.group, name: c.name, limit: c.limit };
  try {
    const v = c.run();
    const ms = performance.now() - t0;
    return typeof v === 'boolean' ? { ...base, error: null, ok: v, ms } : { ...base, error: v, ok: v <= (c.limit ?? 0), ms };
  } catch (e) {
    return { ...base, error: null, ok: false, ms: performance.now() - t0, problem: (e as Error).message };
  }
}
