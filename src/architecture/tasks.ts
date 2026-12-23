/** What a custom network is asked to learn. The task fixes the input shape and the number of outputs. */
import { RNG } from '../engine/rng';
import { analyzeGraph, makeNode, type GraphInfo, type GraphSpec, type NodeType } from '../nn/layers';
import { outputDim, prepare, resolveLoss, type LabConfig } from '../nn/session';
import type { LossKind } from '../nn/trainer';
import { insertAfter } from './edit';

export type TaskId = 'table' | 'digits' | 'letters';
export const TASKS: { value: TaskId; label: string }[] = [
  { value: 'table', label: 'Points from the playground' }, { value: 'digits', label: 'Handwritten digits' }, { value: 'letters', label: 'Letter sequences' },
];

export interface TaskShape { input: number[]; outputs: number; loss: LossKind; classes: number; outputMeaning: string }

export const LETTERS = 'abcdefgh';
export const LENGTH = 12;

export function taskShape(t: TaskId, lab: LabConfig): TaskShape {
  if (t === 'digits') return { input: [14, 14, 1], outputs: 10, loss: 'crossEntropy', classes: 10, outputMeaning: 'one score for each digit' };
  if (t === 'letters') return { input: [LENGTH], outputs: 1, loss: 'binaryCrossEntropy', classes: 2, outputMeaning: 'one score, positive when the last vowel is “e”' };
  const p = prepare({ ...lab, data: { ...lab.data, n: Math.min(lab.data.n, 40) } });
  const outputs = outputDim(p.ds.task, p.ds.classes, lab.loss);
  return {
    input: [p.d], outputs, loss: resolveLoss(p.ds.task, p.ds.classes, lab.loss), classes: p.ds.classes,
    outputMeaning: p.ds.task === 'regression' ? (outputs === 2 ? 'a mean and a log variance' : 'one predicted value') : outputs === 1 ? 'one score, positive for the second class' : `one score for each of ${outputs} classes`,
  };
}

/**
 * Twelve letters with exactly two “a” and two “e”; the label says which vowel came last.
 * Because the counts never differ, a model that ignores order can only guess.
 */
export function letterData(n: number, seed: number): { X: Float64Array; y: Float64Array } {
  const r = new RNG(seed).fork('letters');
  const X = new Float64Array(n * LENGTH);
  const y = new Float64Array(n);
  const A = LETTERS.indexOf('a');
  const E = LETTERS.indexOf('e');
  const rest = [...LETTERS].map((_, i) => i).filter((i) => i !== A && i !== E);
  for (let i = 0; i < n; i++) {
    const at = r.permutation(LENGTH).slice(0, 4);
    for (let t = 0; t < LENGTH; t++) X[i * LENGTH + t] = rest[Math.floor(r.uniform() * rest.length)];
    at.forEach((t, k) => { X[i * LENGTH + t] = k < 2 ? A : E; });
    y[i] = Math.max(at[2], at[3]) > Math.max(at[0], at[1]) ? 1 : 0;
  }
  return { X, y };
}

export interface Problem { id: string | null; message: string; fix?: { label: string; graph: GraphSpec } }

/** Everything that stops this graph from being trained on this task, with a one-click repair where there is an obvious one. */
export function check(g: GraphSpec, s: TaskShape): { info: GraphInfo; problems: Problem[]; notes: Problem[] } {
  const info = analyzeGraph(g);
  const problems: Problem[] = info.errors.map((e) => ({ id: e.id, message: e.message.endsWith('.') ? e.message : `${e.message}.` }));
  const out = g.nodes.find((n) => n.id === g.output);
  const shape = info.nodes[g.output]?.shape;
  if (out && shape && (shape.length !== 1 || shape[0] !== s.outputs)) {
    const message = `The network ends with ${text(shape)}, but this task needs ${s.outputs === 1 ? 'a single number' : `${s.outputs} numbers`}: ${s.outputMeaning}.`;
    const squeeze: NodeType | null = shape.length === 3 ? 'flatten' : shape.length === 2 ? 'seqpool' : null;
    let graph = g;
    let at = g.output;
    if (squeeze) ({ graph, id: at } = insertAfter(graph, at, squeeze));
    if (!squeeze && out.type === 'dense') graph = { ...g, nodes: g.nodes.map((n) => (n.id === out.id ? { ...n, units: s.outputs } : n)) };
    else ({ graph } = insertAfter(graph, at, 'dense', { units: s.outputs, activation: 'linear' }));
    problems.push({ id: g.output, message, fix: { label: !squeeze && out.type === 'dense' ? `Set it to ${s.outputs}` : 'Add an output layer', graph } });
  }
  const notes: Problem[] = [];
  if (out?.type === 'dense' && out.activation && out.activation !== 'linear')
    notes.push({ id: out.id, message: `The loss expects raw scores, but the last layer applies ${out.activation}. That limits what it can output.`, fix: { label: 'Make it linear', graph: { ...g, nodes: g.nodes.map((n) => (n.id === out.id ? { ...n, activation: 'linear' } : n)) } } });
  const live = new Set<string>();
  const walk = (id: string) => { if (live.has(id)) return; live.add(id); g.nodes.find((n) => n.id === id)?.inputs.forEach(walk); };
  walk(g.output);
  for (const n of g.nodes) if (!live.has(n.id)) notes.push({ id: n.id, message: `Nothing uses “${n.id}”, so it computes values that are thrown away and never learns.` });
  if (info.ok && info.trainableParams === 0) problems.push({ id: null, message: info.totalParams ? 'Every layer is frozen, so there is nothing to train.' : 'No layer has parameters, so there is nothing to train.' });
  return { info, problems, notes };
}

export function text(shape: number[]): string {
  return shape.length === 3 ? `${shape[0]} × ${shape[1]} × ${shape[2]}` : shape.length === 2 ? `${shape[0]} × ${shape[1]}` : shape.length === 1 ? String(shape[0]) : shape.join(' × ');
}

/** Points the graph's input at this task's data. */
export function fit(g: GraphSpec, s: TaskShape): GraphSpec {
  return { ...g, nodes: g.nodes.map((n) => (n.type === 'input' && n.shape!.join() !== s.input.join() ? { ...n, shape: [...s.input] } : n)) };
}

export interface Preset { id: string; label: string; task: TaskId; about: string; build(s: TaskShape): GraphSpec }

const chain = (s: TaskShape, layers: [NodeType, string, Record<string, unknown>?][]): GraphSpec => {
  const nodes = [makeNode('input', 'x', [], { shape: [...s.input] })];
  for (const [type, id, extra] of layers) nodes.push(makeNode(type, id, [nodes[nodes.length - 1].id], extra));
  nodes.push(makeNode('dense', 'out', [nodes[nodes.length - 1].id], { units: s.outputs, activation: 'linear' }));
  return { nodes, output: 'out' };
};

export const PRESETS: Preset[] = [
  { id: 'mlp', label: 'Two dense layers', task: 'table', about: 'The plain network: each layer reads everything the layer before it produced.', build: (s) => chain(s, [['dense', 'dense1', { units: 12, activation: 'tanh' }], ['dense', 'dense2', { units: 12, activation: 'tanh' }]]) },
  { id: 'resmlp', label: 'Residual dense network', task: 'table', about: 'Six layers, each adding a correction to what came before instead of replacing it.', build: (s) => {
    const nodes = [makeNode('input', 'x', [], { shape: [...s.input] }), makeNode('dense', 'dense1', ['x'], { units: 12, activation: 'tanh' })];
    let at = 'dense1';
    for (let i = 2; i <= 6; i++) { nodes.push(makeNode('dense', `dense${i}`, [at], { units: 12, activation: 'tanh' }), makeNode('add', `add${i - 1}`, [`dense${i}`, at])); at = `add${i - 1}`; }
    nodes.push(makeNode('dense', 'out', [at], { units: s.outputs, activation: 'linear' }));
    return { nodes, output: 'out' };
  } },
  { id: 'widedeep', label: 'Wide and deep', task: 'table', about: 'A shortcut sends the raw inputs straight to the last layer, beside a deeper path.', build: (s) => ({
    nodes: [makeNode('input', 'x', [], { shape: [...s.input] }), makeNode('dense', 'dense1', ['x'], { units: 16, activation: 'relu' }), makeNode('dense', 'dense2', ['dense1'], { units: 8, activation: 'relu' }), makeNode('concat', 'concat1', ['dense2', 'x']), makeNode('dense', 'out', ['concat1'], { units: s.outputs, activation: 'linear' })], output: 'out',
  }) },
  { id: 'cnn', label: 'Small convolutional network', task: 'digits', about: 'Two rounds of filtering and shrinking, then one dense layer.', build: (s) => chain(s, [['conv2d', 'conv1', { filters: 8 }], ['maxpool', 'pool1'], ['conv2d', 'conv2', { filters: 16 }], ['maxpool', 'pool2'], ['flatten', 'flatten1']]) },
  { id: 'rescnn', label: 'Residual convolutional block', task: 'digits', about: 'Convolution, batch norm and activation, twice, with the input added back at the end.', build: (s) => ({
    nodes: [
      makeNode('input', 'x', [], { shape: [...s.input] }), makeNode('conv2d', 'conv1', ['x'], { filters: 12 }), makeNode('maxpool', 'pool1', ['conv1']),
      makeNode('conv2d', 'conv2', ['pool1'], { filters: 12, activation: 'linear' }), makeNode('batchnorm', 'bn1', ['conv2']), makeNode('activation', 'act1', ['bn1'], { activation: 'relu' }),
      makeNode('conv2d', 'conv3', ['act1'], { filters: 12, activation: 'linear' }), makeNode('batchnorm', 'bn2', ['conv3']), makeNode('add', 'add1', ['bn2', 'pool1']), makeNode('activation', 'act2', ['add1'], { activation: 'relu' }),
      makeNode('globalavgpool', 'gap1', ['act2']), makeNode('dense', 'out', ['gap1'], { units: s.outputs, activation: 'linear' }),
    ], output: 'out',
  }) },
  { id: 'bag', label: 'Average of letter vectors', task: 'letters', about: 'Ignores order, so on this task it can never beat guessing. Train it and see.', build: (s) => chain(s, [['embedding', 'embed1', { vocab: LETTERS.length, dim: 12 }], ['seqpool', 'pool1', { pool: 'mean' }], ['dense', 'dense1', { units: 16, activation: 'relu' }]]) },
  { id: 'gru', label: 'Recurrent network', task: 'letters', about: 'Reads letter by letter and carries what matters in its state.', build: (s) => chain(s, [['embedding', 'embed1', { vocab: LETTERS.length, dim: 8 }], ['rnn', 'rnn1', { cell: 'gru', units: 12 }]]) },
  { id: 'transformer', label: 'Transformer encoder', task: 'letters', about: 'Looks at all letters at once. Position vectors tell it their order.', build: (s) => chain(s, [['embedding', 'embed1', { vocab: LETTERS.length, dim: 16 }], ['posenc', 'pos1'], ['transformer', 'block1', { heads: 2, ff: 32, causal: false }], ['seqpool', 'pool1', { pool: 'mean' }]]) },
  { id: 'attention', label: 'Attention, step by step', task: 'letters', about: 'The same ingredients as a Transformer block, wired by hand.', build: (s) => ({
    nodes: [
      makeNode('input', 'x', [], { shape: [...s.input] }), makeNode('embedding', 'embed1', ['x'], { vocab: LETTERS.length, dim: 16 }), makeNode('posenc', 'pos1', ['embed1']),
      makeNode('layernorm', 'ln1', ['pos1']), makeNode('attention', 'attn1', ['ln1'], { heads: 2 }), makeNode('add', 'add1', ['attn1', 'pos1']),
      makeNode('layernorm', 'ln2', ['add1']), makeNode('dense', 'dense1', ['ln2'], { units: 32, activation: 'gelu' }), makeNode('dense', 'dense2', ['dense1'], { units: 16, activation: 'linear' }), makeNode('add', 'add2', ['dense2', 'add1']),
      makeNode('seqpool', 'pool1', ['add2'], { pool: 'mean' }), makeNode('dense', 'out', ['pool1'], { units: s.outputs, activation: 'linear' }),
    ], output: 'out',
  }) },
];
