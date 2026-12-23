/** Network descriptions for the convolutional lab, and the geometry the interface draws. */
import { convGeometry, type Padding } from '../engine/tensor';
import { analyzeGraph, makeNode, type Activation, type GraphSpec, type NodeSpec } from '../nn/layers';

export interface Block {
  filters: number;
  kernel: number;
  stride: number;
  padding: Padding;
  pool: 'max' | 'avg' | 'none';
}

export interface CnnNet {
  blocks: Block[];
  norm: boolean;
  activation: Activation;
  head: 'flatten' | 'gap';
  /** Width of one dense layer before the output; 0 leaves it out. */
  dense: number;
}

export const defaultNet: CnnNet = {
  blocks: [
    { filters: 8, kernel: 3, stride: 1, padding: 'same', pool: 'max' },
    { filters: 16, kernel: 3, stride: 1, padding: 'same', pool: 'max' },
  ],
  norm: false, activation: 'relu', head: 'flatten', dense: 0,
};

export const CLASSES = 10;

export function buildCnn(net: CnnNet, size: number): GraphSpec {
  const nodes: NodeSpec[] = [makeNode('input', 'x', [], { shape: [size, size, 1] })];
  let prev = 'x';
  const push = (n: NodeSpec) => { nodes.push(n); prev = n.id; };
  net.blocks.forEach((b, i) => {
    const k = i + 1;
    const common = { filters: b.filters, kernel: b.kernel, stride: b.stride, padding: b.padding, init: 'heNormal' as const };
    if (net.norm) {
      // Batch norm subtracts the mean, so a bias before it would do nothing.
      push(makeNode('conv2d', `conv${k}`, [prev], { ...common, activation: 'linear', useBias: false }));
      push(makeNode('batchnorm', `norm${k}`, [prev]));
      push(makeNode('activation', `act${k}`, [prev], { activation: net.activation }));
    } else push(makeNode('conv2d', `conv${k}`, [prev], { ...common, activation: net.activation }));
    if (b.pool !== 'none') push(makeNode(b.pool === 'max' ? 'maxpool' : 'avgpool', `pool${k}`, [prev], { size: 2, stride: 2, padding: 'valid' }));
  });
  push(makeNode(net.head === 'gap' ? 'globalavgpool' : 'flatten', net.head === 'gap' ? 'gap' : 'flat', [prev]));
  if (net.dense > 0) push(makeNode('dense', 'fc', [prev], { units: net.dense, activation: net.activation, init: 'heNormal' }));
  push(makeNode('dense', 'out', [prev], { units: CLASSES, activation: 'linear' }));
  return { nodes, output: 'out' };
}

/** Width of a one-hidden-layer dense network whose parameter count comes closest to `target`. */
export function matchingWidth(target: number, inputs: number): number {
  const count = (h: number) => (inputs + 1) * h + (h + 1) * CLASSES;
  const h = Math.max(1, Math.floor((target - CLASSES) / (inputs + 1 + CLASSES)));
  return Math.abs(count(h + 1) - target) < Math.abs(count(h) - target) ? h + 1 : h;
}

export function buildDense(width: number, size: number, activation: Activation): GraphSpec {
  return {
    output: 'out', nodes: [
      makeNode('input', 'x', [], { shape: [size, size, 1] }), makeNode('flatten', 'flat', ['x']),
      makeNode('dense', 'h1', ['flat'], { units: width, activation, init: 'heNormal' }), makeNode('dense', 'out', ['h1'], { units: CLASSES, activation: 'linear' }),
    ],
  };
}

/** Both networks for a configuration, with every problem reported instead of thrown. `denseWidth` 0 matches parameter counts. */
export function plan(net: CnnNet, size: number, denseWidth = 0) {
  const cnn = buildCnn(net, size);
  const info = analyzeGraph(cnn);
  const width = denseWidth || matchingWidth(info.ok ? info.totalParams : 1000, size * size);
  const dense = buildDense(width, size, net.activation);
  return { cnn, info, dense, denseInfo: analyzeGraph(dense), width };
}

export interface Region { r0: number; r1: number; c0: number; c1: number }

/** Window an operation reads to produce output positions [a, b] along one axis. May extend past the image into padding. */
export const reads = (a: number, b: number, size: number, k: number, stride: number, padding: Padding): [number, number] => {
  const { pad } = convGeometry(size, k, stride, padding);
  return [a * stride - pad, b * stride - pad + k - 1];
};

const windowOf = (n: NodeSpec): { k: number; s: number; p: Padding } | null =>
  n.type === 'conv2d' ? { k: n.kernel!, s: n.stride!, p: n.padding! }
    : n.type === 'maxpool' || n.type === 'avgpool' ? { k: n.size!, s: n.stride ?? n.size!, p: n.padding ?? 'valid' } : null;

/**
 * Every input pixel that can influence one position of a layer, found by walking the layers backwards.
 * Coordinates outside [0, size) are padding.
 */
export function receptiveField(g: GraphSpec, id: string, row: number, col: number): Region {
  const info = analyzeGraph(g);
  const byId = new Map(g.nodes.map((n) => [n.id, n]));
  let n = byId.get(id)!;
  let q: Region = { r0: row, r1: row, c0: col, c1: col };
  while (n.type !== 'input') {
    const [H, W] = info.nodes[n.id].inShapes[0];
    const w = windowOf(n);
    if (w) {
      const [r0, r1] = reads(q.r0, q.r1, H, w.k, w.s, w.p);
      const [c0, c1] = reads(q.c0, q.c1, W, w.k, w.s, w.p);
      q = { r0, r1, c0, c1 };
    } else if (n.type === 'dense' || n.type === 'flatten' || n.type === 'globalavgpool') {
      const [h, u] = g.nodes.find((m) => m.type === 'input')!.shape!;
      return { r0: 0, r1: h - 1, c0: 0, c1: u - 1 };
    }
    n = byId.get(n.inputs[0])!;
  }
  return q;
}

/** Widest receptive field of a layer, ignoring image borders. */
export function fieldSize(g: GraphSpec, id: string): number {
  const f = receptiveField(g, id, 0, 0);
  return f.r1 - f.r0 + 1;
}

export interface Volume { shape: number[]; data: ArrayLike<number> }

export interface ConvStep {
  /** One entry per input channel, each kernel×kernel. */
  channels: { patch: number[]; kernel: number[]; products: number[]; sum: number }[];
  /** True where the window hangs over the edge and reads padding zeros. */
  padded: boolean[];
  bias: number;
  value: number;
  region: Region;
}

/** Everything that adds up to one output value of a convolution, before the activation. */
export function convStep(x: Volume, W: Volume, bias: ArrayLike<number> | null, n: Pick<NodeSpec, 'kernel' | 'stride' | 'padding'>, row: number, col: number, out: number): ConvStep {
  const [H, Wd, C] = x.shape;
  const k = n.kernel!;
  const co = W.shape[3];
  const [r0, r1] = reads(row, row, H, k, n.stride!, n.padding!);
  const [c0, c1] = reads(col, col, Wd, k, n.stride!, n.padding!);
  const padded: boolean[] = [];
  for (let u = 0; u < k; u++) for (let v = 0; v < k; v++) padded.push(r0 + u < 0 || r0 + u >= H || c0 + v < 0 || c0 + v >= Wd);
  const channels = Array.from({ length: C }, (_, c) => {
    const patch: number[] = [];
    const kernel: number[] = [];
    for (let u = 0; u < k; u++)
      for (let v = 0; v < k; v++) {
        patch.push(padded[u * k + v] ? 0 : x.data[((r0 + u) * Wd + c0 + v) * C + c]);
        kernel.push(W.data[((u * k + v) * C + c) * co + out]);
      }
    const products = patch.map((p, i) => p * kernel[i]);
    return { patch, kernel, products, sum: products.reduce((a, b) => a + b, 0) };
  });
  const b = bias ? bias[out] : 0;
  return { channels, padded, bias: b, value: channels.reduce((s, q) => s + q.sum, b), region: { r0, r1, c0, c1 } };
}

/** One channel of an [h, w, c] volume as an h×w image. */
export function channelOf(v: Volume, c: number): Float32Array {
  const [h, w, d] = v.shape;
  return Float32Array.from({ length: h * w }, (_, i) => v.data[i * d + c]);
}

/** One input-to-output kernel slice, kernel×kernel. */
export function kernelSlice(W: Volume, input: number, out: number): Float32Array {
  const [k, , ci, co] = W.shape;
  return Float32Array.from({ length: k * k }, (_, i) => W.data[(i * ci + input) * co + out]);
}

export const kernelIndex = (shape: number[], cell: number, input: number, out: number): number => (cell * shape[2] + input) * shape[3] + out;
