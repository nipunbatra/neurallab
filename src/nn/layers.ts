/**
 * Layer registry. One entry per node type holds everything the rest of the
 * application needs to know about it: editable fields, shape rule, parameters
 * and multiply–accumulate cost. The builder, the model, the code exporters
 * and the documentation all read from here.
 *
 * Shapes exclude the batch dimension. Images are [height, width, channels],
 * sequences are [time, features], token inputs are [time].
 */
import { convGeometry, sizeOf, type Padding } from '../engine/tensor';

export type Activation =
  | 'linear' | 'relu' | 'leakyRelu' | 'elu' | 'gelu' | 'silu' | 'tanh' | 'sigmoid' | 'softplus' | 'sin';

export const ACTIVATIONS: { value: Activation; label: string }[] = [
  { value: 'linear', label: 'Linear' },
  { value: 'relu', label: 'ReLU' },
  { value: 'leakyRelu', label: 'Leaky ReLU' },
  { value: 'elu', label: 'ELU' },
  { value: 'gelu', label: 'GELU' },
  { value: 'silu', label: 'SiLU' },
  { value: 'tanh', label: 'Tanh' },
  { value: 'sigmoid', label: 'Sigmoid' },
  { value: 'softplus', label: 'Softplus' },
  { value: 'sin', label: 'Sine' },
];

export type InitScheme =
  | 'glorotUniform' | 'glorotNormal' | 'heUniform' | 'heNormal' | 'lecunNormal' | 'orthogonal' | 'normal' | 'zeros';

export const INITS: { value: InitScheme; label: string }[] = [
  { value: 'glorotUniform', label: 'Glorot uniform' },
  { value: 'glorotNormal', label: 'Glorot normal' },
  { value: 'heUniform', label: 'He uniform' },
  { value: 'heNormal', label: 'He normal' },
  { value: 'lecunNormal', label: 'LeCun normal' },
  { value: 'orthogonal', label: 'Orthogonal' },
  { value: 'normal', label: 'Normal, fixed scale' },
  { value: 'zeros', label: 'All zeros' },
];

export type NodeType =
  | 'input' | 'dense' | 'activation' | 'dropout' | 'batchnorm' | 'layernorm' | 'add' | 'concat' | 'flatten'
  | 'conv2d' | 'maxpool' | 'avgpool' | 'globalavgpool'
  | 'embedding' | 'posenc' | 'rnn' | 'attention' | 'transformer' | 'seqpool';

/** One node of the computation graph. Only the fields its type declares are meaningful. */
export interface NodeSpec {
  id: string;
  type: NodeType;
  inputs: string[];
  frozen?: boolean;
  shape?: number[]; // input
  units?: number; // dense, rnn
  activation?: Activation; // dense, conv2d, activation, transformer
  useBias?: boolean;
  init?: InitScheme;
  initScale?: number;
  filters?: number;
  kernel?: number;
  stride?: number;
  padding?: Padding;
  size?: number; // pooling window
  rate?: number; // dropout
  vocab?: number;
  dim?: number; // embedding
  posKind?: 'learned' | 'sinusoidal';
  cell?: 'rnn' | 'gru' | 'lstm';
  returnSequences?: boolean;
  heads?: number;
  causal?: boolean;
  ff?: number; // transformer feed-forward width
  normFirst?: boolean;
  pool?: 'mean' | 'last';
}

export interface GraphSpec {
  nodes: NodeSpec[];
  output: string;
}

export interface ParamSpec {
  name: string;
  shape: number[];
  /** 'weight' is initialized by the scheme and decayed; the rest have fixed starts. */
  kind: 'weight' | 'bias' | 'gain' | 'embedding';
  fanIn?: number;
  fanOut?: number;
}

export interface Field {
  key: keyof NodeSpec;
  label: string;
  kind: 'int' | 'float' | 'select' | 'bool';
  min?: number;
  max?: number;
  step?: number;
  options?: { value: string; label: string }[];
}

export interface LayerDef {
  label: string;
  group: 'Core' | 'Image' | 'Sequence' | 'Normalization' | 'Merge';
  about: string;
  defaults: Partial<NodeSpec>;
  fields: Field[];
  arity: 0 | 1 | 'many';
  shape(inputs: number[][], n: NodeSpec): number[];
  params(inputs: number[][], n: NodeSpec): ParamSpec[];
  /** Multiply–accumulates for one example. */
  macs(inputs: number[][], out: number[], n: NodeSpec): number;
}

export class ShapeError extends Error {}

const need = (ok: boolean, msg: string) => {
  if (!ok) throw new ShapeError(msg);
};
const show = (s: number[]) => `[${s.join(', ')}]`;
const none = () => [];
const zero = () => 0;
const same = (i: number[][]) => i[0];

const activationField: Field = { key: 'activation', label: 'Activation', kind: 'select', options: ACTIVATIONS };
const initField: Field = { key: 'init', label: 'Initialization', kind: 'select', options: INITS };
const biasField: Field = { key: 'useBias', label: 'Bias', kind: 'bool' };
const strideField: Field = { key: 'stride', label: 'Stride', kind: 'int', min: 1, max: 4 };
const paddingField: Field = {
  key: 'padding', label: 'Padding', kind: 'select',
  options: [{ value: 'same', label: 'Same' }, { value: 'valid', label: 'Valid' }],
};

const poolShape = (i: number[][], n: NodeSpec) => {
  need(i[0].length === 3, `Pooling needs an image [height, width, channels], got ${show(i[0])}`);
  const [h, w, c] = i[0];
  const s = n.stride ?? n.size!;
  const oh = convGeometry(h, n.size!, s, n.padding ?? 'valid').out;
  const ow = convGeometry(w, n.size!, s, n.padding ?? 'valid').out;
  need(oh > 0 && ow > 0, `A ${n.size}×${n.size} window does not fit in a ${h}×${w} image`);
  return [oh, ow, c];
};
const poolFields: Field[] = [
  { key: 'size', label: 'Window', kind: 'int', min: 2, max: 6 },
  strideField,
  paddingField,
];

const RNN_GATES = { rnn: 1, gru: 3, lstm: 4 } as const;

const attnParams = (D: number, n: NodeSpec): ParamSpec[] => {
  const w = (name: string): ParamSpec => ({ name, shape: [D, D], kind: 'weight', fanIn: D, fanOut: D });
  const b = (name: string): ParamSpec => ({ name, shape: [D], kind: 'bias' });
  const names = ['q', 'k', 'v', 'o'];
  return names.flatMap((k) => (n.useBias === false ? [w(`W${k}`)] : [w(`W${k}`), b(`b${k}`)]));
};
const attnShape = (i: number[][], n: NodeSpec) => {
  need(i[0].length === 2, `Attention needs a sequence [time, features], got ${show(i[0])}`);
  need(i[0][1] % n.heads! === 0, `${i[0][1]} features cannot be split evenly across ${n.heads} heads`);
  return i[0];
};
const attnMacs = (T: number, D: number) => 4 * T * D * D + 2 * T * T * D;

export const LAYERS: Record<NodeType, LayerDef> = {
  input: {
    label: 'Input', group: 'Core', about: 'Where data enters the graph.',
    defaults: { shape: [2] }, fields: [], arity: 0,
    shape: (_, n) => n.shape!, params: none, macs: zero,
  },
  dense: {
    label: 'Dense', group: 'Core',
    about: 'Every output is a weighted sum of every input, plus a bias, passed through an activation.',
    defaults: { units: 8, activation: 'relu', useBias: true }, arity: 1,
    fields: [{ key: 'units', label: 'Units', kind: 'int', min: 1, max: 512 }, activationField, initField, biasField],
    shape: (i, n) => [...i[0].slice(0, -1), n.units!],
    params: (i, n) => {
      const d = i[0][i[0].length - 1];
      const p: ParamSpec[] = [{ name: 'W', shape: [d, n.units!], kind: 'weight', fanIn: d, fanOut: n.units! }];
      if (n.useBias !== false) p.push({ name: 'b', shape: [n.units!], kind: 'bias' });
      return p;
    },
    macs: (i, o) => sizeOf(i[0]) * o[o.length - 1],
  },
  activation: {
    label: 'Activation', group: 'Core', about: 'Applies a nonlinearity to each value on its own.',
    defaults: { activation: 'relu' }, fields: [activationField], arity: 1, shape: same, params: none, macs: zero,
  },
  dropout: {
    label: 'Dropout', group: 'Core',
    about: 'During training, zeroes a random fraction of values and scales the rest up to compensate.',
    defaults: { rate: 0.2 }, arity: 1,
    fields: [{ key: 'rate', label: 'Drop rate', kind: 'float', min: 0, max: 0.9, step: 0.05 }],
    shape: same, params: none, macs: zero,
  },
  flatten: {
    label: 'Flatten', group: 'Core', about: 'Unrolls every dimension into one vector.',
    defaults: {}, fields: [], arity: 1, shape: (i) => [sizeOf(i[0])], params: none, macs: zero,
  },
  batchnorm: {
    label: 'Batch norm', group: 'Normalization',
    about: 'Standardizes each feature using the current mini-batch, then rescales it. Uses running averages at test time.',
    defaults: {}, fields: [], arity: 1, shape: same,
    params: (i) => {
      const d = i[0][i[0].length - 1];
      return [{ name: 'gamma', shape: [d], kind: 'gain' }, { name: 'beta', shape: [d], kind: 'bias' }];
    },
    macs: (i) => 2 * sizeOf(i[0]),
  },
  layernorm: {
    label: 'Layer norm', group: 'Normalization',
    about: 'Standardizes the features of each example separately, then rescales them.',
    defaults: {}, fields: [], arity: 1, shape: same,
    params: (i) => {
      const d = i[0][i[0].length - 1];
      return [{ name: 'gamma', shape: [d], kind: 'gain' }, { name: 'beta', shape: [d], kind: 'bias' }];
    },
    macs: (i) => 2 * sizeOf(i[0]),
  },
  add: {
    label: 'Add (residual)', group: 'Merge', about: 'Sums its inputs. With a skip path, this is a residual connection.',
    defaults: {}, fields: [], arity: 'many',
    shape: (i) => {
      need(i.length >= 2, 'Add needs at least two inputs');
      for (const s of i) need(s.length === i[0].length && s.every((d, k) => d === i[0][k]),
        `Add needs matching shapes, got ${i.map(show).join(' and ')}`);
      return i[0];
    },
    params: none, macs: zero,
  },
  concat: {
    label: 'Concatenate', group: 'Merge', about: 'Joins its inputs along the feature dimension.',
    defaults: {}, fields: [], arity: 'many',
    shape: (i) => {
      need(i.length >= 2, 'Concatenate needs at least two inputs');
      for (const s of i) need(s.length === i[0].length && s.slice(0, -1).every((d, k) => d === i[0][k]),
        `Concatenate needs matching leading dimensions, got ${i.map(show).join(' and ')}`);
      return [...i[0].slice(0, -1), i.reduce((t, s) => t + s[s.length - 1], 0)];
    },
    params: none, macs: zero,
  },
  conv2d: {
    label: 'Convolution', group: 'Image', about: 'Slides small learned kernels across the image.',
    defaults: { filters: 8, kernel: 3, stride: 1, padding: 'same', activation: 'relu', useBias: true }, arity: 1,
    fields: [
      { key: 'filters', label: 'Filters', kind: 'int', min: 1, max: 64 },
      { key: 'kernel', label: 'Kernel', kind: 'int', min: 1, max: 7 },
      strideField, paddingField, activationField, initField, biasField,
    ],
    shape: (i, n) => {
      need(i[0].length === 3, `Convolution needs an image [height, width, channels], got ${show(i[0])}`);
      const [h, w] = i[0];
      const oh = convGeometry(h, n.kernel!, n.stride!, n.padding!).out;
      const ow = convGeometry(w, n.kernel!, n.stride!, n.padding!).out;
      need(oh > 0 && ow > 0, `A ${n.kernel}×${n.kernel} kernel does not fit in a ${h}×${w} image without padding`);
      return [oh, ow, n.filters!];
    },
    params: (i, n) => {
      const c = i[0][2];
      const r = n.kernel! * n.kernel!;
      const p: ParamSpec[] = [
        { name: 'W', shape: [n.kernel!, n.kernel!, c, n.filters!], kind: 'weight', fanIn: r * c, fanOut: r * n.filters! },
      ];
      if (n.useBias !== false) p.push({ name: 'b', shape: [n.filters!], kind: 'bias' });
      return p;
    },
    macs: (i, o, n) => sizeOf(o) * n.kernel! * n.kernel! * i[0][2],
  },
  maxpool: {
    label: 'Max pool', group: 'Image', about: 'Keeps the largest value in each window.',
    defaults: { size: 2, stride: 2, padding: 'valid' }, fields: poolFields, arity: 1,
    shape: poolShape, params: none, macs: zero,
  },
  avgpool: {
    label: 'Average pool', group: 'Image', about: 'Averages each window.',
    defaults: { size: 2, stride: 2, padding: 'valid' }, fields: poolFields, arity: 1,
    shape: poolShape, params: none, macs: zero,
  },
  globalavgpool: {
    label: 'Global average pool', group: 'Image', about: 'Averages each channel over the whole image.',
    defaults: {}, fields: [], arity: 1,
    shape: (i) => {
      need(i[0].length === 3, `Global pooling needs an image, got ${show(i[0])}`);
      return [i[0][2]];
    },
    params: none, macs: zero,
  },
  embedding: {
    label: 'Embedding', group: 'Sequence', about: 'Looks up a learned vector for each token.',
    defaults: { vocab: 32, dim: 16 }, arity: 1,
    fields: [
      { key: 'vocab', label: 'Vocabulary', kind: 'int', min: 2, max: 512 },
      { key: 'dim', label: 'Dimensions', kind: 'int', min: 2, max: 256 },
    ],
    shape: (i, n) => {
      need(i[0].length === 1, `Embedding needs token ids [time], got ${show(i[0])}`);
      return [i[0][0], n.dim!];
    },
    params: (_, n) => [{ name: 'E', shape: [n.vocab!, n.dim!], kind: 'embedding' }],
    macs: zero,
  },
  posenc: {
    label: 'Position encoding', group: 'Sequence', about: 'Adds a vector that depends only on position.',
    defaults: { posKind: 'learned' }, arity: 1,
    fields: [{
      key: 'posKind', label: 'Kind', kind: 'select',
      options: [{ value: 'learned', label: 'Learned' }, { value: 'sinusoidal', label: 'Sinusoidal' }],
    }],
    shape: (i) => {
      need(i[0].length === 2, `Position encoding needs [time, features], got ${show(i[0])}`);
      return i[0];
    },
    params: (i, n) => (n.posKind === 'learned' ? [{ name: 'P', shape: i[0], kind: 'embedding' }] : []),
    macs: zero,
  },
  rnn: {
    label: 'Recurrent', group: 'Sequence', about: 'Reads the sequence one step at a time, carrying a hidden state.',
    defaults: { cell: 'gru', units: 16, returnSequences: false }, arity: 1,
    fields: [
      {
        key: 'cell', label: 'Cell', kind: 'select',
        options: [{ value: 'rnn', label: 'Simple tanh' }, { value: 'gru', label: 'GRU' }, { value: 'lstm', label: 'LSTM' }],
      },
      { key: 'units', label: 'Hidden units', kind: 'int', min: 1, max: 128 },
      { key: 'returnSequences', label: 'Output every step', kind: 'bool' },
    ],
    shape: (i, n) => {
      need(i[0].length === 2, `A recurrent layer needs [time, features], got ${show(i[0])}`);
      return n.returnSequences ? [i[0][0], n.units!] : [n.units!];
    },
    params: (i, n) => {
      const g = RNN_GATES[n.cell!] * n.units!;
      const d = i[0][1];
      return [
        { name: 'W', shape: [d, g], kind: 'weight', fanIn: d, fanOut: n.units! },
        { name: 'U', shape: [n.units!, g], kind: 'weight', fanIn: n.units!, fanOut: n.units! },
        { name: 'b', shape: [g], kind: 'bias' },
        { name: 'c', shape: [g], kind: 'bias' },
      ];
    },
    macs: (i, _, n) => i[0][0] * RNN_GATES[n.cell!] * n.units! * (i[0][1] + n.units!),
  },
  attention: {
    label: 'Multi-head attention', group: 'Sequence',
    about: 'Each position gathers information from the others, weighted by query–key similarity. One head gives plain attention.',
    defaults: { heads: 2, causal: false, useBias: true }, arity: 1,
    fields: [
      { key: 'heads', label: 'Heads', kind: 'int', min: 1, max: 8 },
      { key: 'causal', label: 'Causal mask', kind: 'bool' },
      biasField,
    ],
    shape: attnShape,
    params: (i, n) => attnParams(i[0][1], n),
    macs: (i) => attnMacs(i[0][0], i[0][1]),
  },
  transformer: {
    label: 'Transformer block', group: 'Sequence',
    about: 'Attention and a feed-forward layer, each wrapped in layer norm and a residual connection.',
    defaults: { heads: 2, ff: 64, causal: true, activation: 'gelu', normFirst: true, useBias: true, rate: 0 }, arity: 1,
    fields: [
      { key: 'heads', label: 'Heads', kind: 'int', min: 1, max: 8 },
      { key: 'ff', label: 'Feed-forward width', kind: 'int', min: 4, max: 512 },
      activationField,
      { key: 'causal', label: 'Causal mask', kind: 'bool' },
      { key: 'normFirst', label: 'Normalize before each sublayer', kind: 'bool' },
      { key: 'rate', label: 'Drop rate', kind: 'float', min: 0, max: 0.9, step: 0.05 },
    ],
    shape: attnShape,
    params: (i, n) => {
      const D = i[0][1];
      const f = n.ff!;
      return [
        { name: 'gamma1', shape: [D], kind: 'gain' }, { name: 'beta1', shape: [D], kind: 'bias' },
        ...attnParams(D, n),
        { name: 'gamma2', shape: [D], kind: 'gain' }, { name: 'beta2', shape: [D], kind: 'bias' },
        { name: 'W1', shape: [D, f], kind: 'weight', fanIn: D, fanOut: f }, { name: 'b1', shape: [f], kind: 'bias' },
        { name: 'W2', shape: [f, D], kind: 'weight', fanIn: f, fanOut: D }, { name: 'b2', shape: [D], kind: 'bias' },
      ];
    },
    macs: (i, _, n) => attnMacs(i[0][0], i[0][1]) + 2 * i[0][0] * i[0][1] * n.ff! + 4 * sizeOf(i[0]),
  },
  seqpool: {
    label: 'Sequence pool', group: 'Sequence', about: 'Reduces a sequence to one vector.',
    defaults: { pool: 'mean' }, arity: 1,
    fields: [{
      key: 'pool', label: 'Keep', kind: 'select',
      options: [{ value: 'mean', label: 'Mean over time' }, { value: 'last', label: 'Last step' }],
    }],
    shape: (i) => {
      need(i[0].length === 2, `Sequence pooling needs [time, features], got ${show(i[0])}`);
      return [i[0][1]];
    },
    params: none, macs: zero,
  },
};

export interface NodeInfo {
  id: string;
  type: NodeType;
  inShapes: number[][];
  shape: number[] | null;
  params: ParamSpec[];
  paramCount: number;
  macs: number;
  error: string | null;
}

export interface GraphInfo {
  order: NodeSpec[];
  nodes: Record<string, NodeInfo>;
  errors: { id: string; message: string }[];
  totalParams: number;
  trainableParams: number;
  frozenParams: number;
  totalMacs: number;
  ok: boolean;
}

/** Orders the graph, propagates shapes and collects every problem instead of stopping at the first. */
export function analyzeGraph(g: GraphSpec): GraphInfo {
  const byId = new Map(g.nodes.map((n) => [n.id, n]));
  const order: NodeSpec[] = [];
  const mark = new Map<string, 1 | 2>();
  const errors: { id: string; message: string }[] = [];
  const visit = (n: NodeSpec): void => {
    const m = mark.get(n.id);
    if (m === 2) return;
    if (m === 1) {
      errors.push({ id: n.id, message: 'This node is part of a cycle. Feed-forward graphs must be acyclic.' });
      return;
    }
    mark.set(n.id, 1);
    for (const i of n.inputs) {
      const p = byId.get(i);
      if (p) visit(p);
    }
    mark.set(n.id, 2);
    order.push(n);
  };
  g.nodes.forEach(visit);

  const nodes: Record<string, NodeInfo> = {};
  let totalParams = 0;
  let frozenParams = 0;
  let totalMacs = 0;
  for (const n of order) {
    const def = LAYERS[n.type];
    const info: NodeInfo = {
      id: n.id, type: n.type, inShapes: [], shape: null, params: [], paramCount: 0, macs: 0, error: null,
    };
    nodes[n.id] = info;
    try {
      const missing = n.inputs.filter((i) => !byId.has(i));
      need(missing.length === 0, `Input "${missing[0]}" does not exist`);
      need(def.arity === 0 || n.inputs.length > 0, 'Nothing is connected to this node');
      need(def.arity !== 1 || n.inputs.length === 1, `${def.label} takes exactly one input`);
      const ins = n.inputs.map((i) => nodes[i]?.shape ?? null);
      if (ins.some((s) => s === null)) {
        info.error = 'An earlier node has no valid shape';
        continue;
      }
      info.inShapes = ins as number[][];
      info.shape = def.shape(info.inShapes, n);
      need(info.shape.every((d) => Number.isInteger(d) && d > 0), `Output shape ${show(info.shape)} is not valid`);
      info.params = def.params(info.inShapes, n);
      info.paramCount = info.params.reduce((s, p) => s + sizeOf(p.shape), 0);
      info.macs = def.macs(info.inShapes, info.shape, n);
      totalParams += info.paramCount;
      if (n.frozen) frozenParams += info.paramCount;
      totalMacs += info.macs;
    } catch (e) {
      info.error = (e as Error).message;
      info.shape = null;
      errors.push({ id: n.id, message: info.error });
    }
  }
  if (!byId.has(g.output)) errors.push({ id: g.output, message: 'The graph has no output node' });
  return {
    order, nodes, errors, totalParams, frozenParams, trainableParams: totalParams - frozenParams, totalMacs,
    ok: errors.length === 0,
  };
}

/** A node with its type's defaults filled in. */
export function makeNode(type: NodeType, id: string, inputs: string[], extra: Partial<NodeSpec> = {}): NodeSpec {
  return { id, type, inputs, ...LAYERS[type].defaults, ...extra };
}

export interface MlpOptions {
  inputDim: number;
  hidden: number[];
  outputDim: number;
  activation: Activation;
  init?: InitScheme;
  initScale?: number;
  norm?: 'none' | 'batch' | 'layer';
  dropout?: number;
  residual?: boolean;
}

/**
 * The playground's network. Hidden layer i has id `h{i}`. With normalization
 * the order is dense → norm → activation; residual connections span layers of
 * equal width.
 */
export function buildMlp(o: MlpOptions): GraphSpec {
  const nodes: NodeSpec[] = [makeNode('input', 'x', [], { shape: [o.inputDim] })];
  let prev = 'x';
  let prevWidth = o.inputDim;
  const common = { init: o.init, initScale: o.initScale };
  o.hidden.forEach((units, i) => {
    const id = `h${i + 1}`;
    const skipFrom = prev;
    if (o.norm && o.norm !== 'none') {
      nodes.push(makeNode('dense', id, [prev], { units, activation: 'linear', ...common }));
      nodes.push(makeNode(o.norm === 'batch' ? 'batchnorm' : 'layernorm', `${id}_norm`, [id]));
      nodes.push(makeNode('activation', `${id}_act`, [`${id}_norm`], { activation: o.activation }));
      prev = `${id}_act`;
    } else {
      nodes.push(makeNode('dense', id, [prev], { units, activation: o.activation, ...common }));
      prev = id;
    }
    if (o.residual && prevWidth === units && i > 0) {
      nodes.push(makeNode('add', `${id}_add`, [prev, skipFrom]));
      prev = `${id}_add`;
    }
    if (o.dropout && o.dropout > 0) {
      nodes.push(makeNode('dropout', `${id}_drop`, [prev], { rate: o.dropout }));
      prev = `${id}_drop`;
    }
    prevWidth = units;
  });
  nodes.push(makeNode('dense', 'out', [prev], { units: o.outputDim, activation: 'linear', ...common }));
  return { nodes, output: 'out' };
}
