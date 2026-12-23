import { noGrad, softmaxRow } from '../engine/tensor';
import { defaultOptimizer, Optimizer } from '../nn/optim';
import type { LoopTask } from '../workers/loop';
import { accuracy, argmaxRows, blockModel, GraphNet, karate, labelledNodes, labelPropagation, layout, normalizedAdjacency, spreadOfNodes, type Graph } from './graph';

export interface GraphConfig {
  part: 'graph';
  graph: 'karate' | 'blocks';
  groups: number;
  size: number;
  pin: number;
  pout: number;
  signal: number;
  labelled: number;
  layers: number;
  hidden: number;
  skip: boolean;
  lr: number;
  weightDecay: number;
  steps: number;
  seed: number;
}

export const defaultGraph: GraphConfig = {
  part: 'graph', graph: 'karate', groups: 3, size: 30, pin: 0.2, pout: 0.02, signal: 0.5, labelled: 2, layers: 2, hidden: 16, skip: false, lr: 0.01, weightDecay: 0.005, steps: 200, seed: 1,
};

export interface GraphSnap {
  part: 'graph';
  fixed?: {
    n: number; edges: [number, number][]; labels: Int32Array; classes: string[]; mask: boolean[]; xy: Float64Array; adjacency: Float64Array; d: number; params: number;
    propagation: { shares: Float64Array; accuracy: number };
    /** Spread between node vectors after 0, 1, 2, … rounds of averaging with no weights at all. */
    smoothing: number[];
  };
  step: number;
  total: number;
  loss: number;
  accuracy: { gcn: number; mlp: number };
  history: { step: number[]; loss: number[]; gcn: number[]; mlp: number[] };
  probs: Float64Array;
  mlpProbs: Float64Array;
  /** Per layer: messages H W, output H, and the bias. */
  layers: { width: number; messages: Float64Array; out: Float64Array; bias: Float64Array }[];
  spread: number[];
}

export interface DepthResult { depth: number; train: number[]; test: number[]; spread: number }

export const buildGraph = (c: GraphConfig): Graph => (c.graph === 'karate' ? karate() : blockModel(c));

/** Trains one network to the end; used by the lab itself and by the depth sweep. */
class Fit {
  readonly opt: Optimizer;
  constructor(readonly net: GraphNet, readonly mask: boolean[], readonly c: GraphConfig) {
    this.opt = new Optimizer({ ...defaultOptimizer, kind: 'adamw', lr: c.lr, weightDecay: c.weightDecay });
  }
  step(): number {
    const t = this.net.targets;
    for (const p of t) p.tensor.grad = null;
    const loss = this.net.loss(this.net.forward().logits, this.mask);
    loss.backward();
    this.opt.step(t.map((p) => ({ key: p.key, data: p.tensor.data as Float64Array, grad: p.tensor.grad as Float64Array, decay: p.decay })), this.c.lr);
    return loss.item();
  }
  read() {
    const f = noGrad(() => this.net.forward());
    const { n, classes } = this.net.g;
    const probs = new Float64Array(f.logits.size);
    for (let i = 0; i < n; i++) softmaxRow(f.logits.data, i * classes.length, classes.length, probs);
    return { ...f, probs, accuracy: accuracy(argmaxRows(probs, n, classes.length), this.net.g, this.mask) };
  }
}

export class GraphLab implements LoopTask {
  readonly g: Graph;
  readonly mask: boolean[];
  readonly adjacency: Float64Array;
  readonly gcn: Fit;
  readonly mlp: Fit;
  private n = 0;
  private loss = NaN;
  private history: GraphSnap['history'] = { step: [], loss: [], gcn: [], mlp: [] };

  constructor(readonly cfg: GraphConfig) {
    this.g = buildGraph(cfg);
    this.mask = labelledNodes(this.g, cfg.labelled, cfg.seed);
    this.adjacency = normalizedAdjacency(this.g);
    this.gcn = new Fit(new GraphNet(this.g, this.adjacency, cfg), this.mask, cfg);
    this.mlp = new Fit(new GraphNet(this.g, null, cfg), this.mask, cfg);
    this.record();
  }
  private record() {
    const h = this.history;
    h.step.push(this.n);
    h.loss.push(noGrad(() => this.gcn.net.loss(this.gcn.net.forward().logits, this.mask).item()));
    h.gcn.push(this.gcn.read().accuracy);
    h.mlp.push(this.mlp.read().accuracy);
  }
  step(): boolean {
    if (this.n >= this.cfg.steps) return true;
    this.loss = this.gcn.step();
    this.mlp.step();
    this.n++;
    if (this.n % 2 === 0 || this.n === this.cfg.steps) this.record();
    return this.n >= this.cfg.steps;
  }
  snapshot(full: boolean): GraphSnap {
    const a = this.gcn.read();
    const b = this.mlp.read();
    const { g } = this;
    const shares = full ? labelPropagation(g, this.mask) : null;
    return {
      part: 'graph',
      ...(full && shares ? { fixed: {
        n: g.n, edges: g.edges, labels: g.labels, classes: g.classes, mask: this.mask, xy: layout(g), adjacency: this.adjacency, d: g.d,
        params: this.gcn.net.targets.reduce((s, p) => s + p.tensor.size, 0),
        propagation: { shares, accuracy: accuracy(argmaxRows(shares, g.n, g.classes.length), g, this.mask) }, smoothing: this.smoothing(24),
      } } : {}),
      step: this.n, total: this.cfg.steps, loss: Number.isFinite(this.loss) ? this.loss : this.history.loss[0], accuracy: { gcn: a.accuracy, mlp: b.accuracy }, history: this.history, probs: a.probs, mlpProbs: b.probs,
      layers: a.messages.map((m, l) => ({ width: m.shape[1], messages: Float64Array.from(m.data), out: Float64Array.from(a.h[l].data), bias: Float64Array.from(this.gcn.net.b[l].data) })),
      spread: a.h.map((h) => spreadOfNodes(h.data, g.n)),
    };
  }
  /** Repeated averaging alone, without any learned weight. */
  smoothing(rounds: number): number[] {
    const { n, d } = this.g;
    let h = this.g.x.slice();
    const out = [spreadOfNodes(h, n)];
    for (let r = 0; r < rounds; r++) {
      const q = new Float64Array(h.length);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const a = this.adjacency[i * n + j]; if (a) for (let k = 0; k < d; k++) q[i * d + k] += a * h[j * d + k]; }
      h = q;
      out.push(spreadOfNodes(h, n));
    }
    return out;
  }
  /** Trains a fresh network at one depth for several seeds. The page asks depth by depth, so nothing blocks for long. */
  depth(layers: number, seeds: number): DepthResult {
    const r: DepthResult = { depth: layers, train: [], test: [], spread: 0 };
    for (let s = 0; s < seeds; s++) {
      const mask = labelledNodes(this.g, this.cfg.labelled, this.cfg.seed + s);
      const f = new Fit(new GraphNet(this.g, this.adjacency, { ...this.cfg, layers, seed: this.cfg.seed + s }), mask, this.cfg);
      for (let i = 0; i < this.cfg.steps; i++) f.step();
      const q = f.read();
      r.test.push(q.accuracy);
      r.train.push(accuracy(argmaxRows(q.probs, this.g.n, this.g.classes.length), this.g, mask.map((m) => !m)));
      // The last hidden layer is what the classifier sees.
      r.spread += spreadOfNodes((layers > 1 ? q.h[layers - 2] : q.h[0]).data, this.g.n) / seeds;
    }
    return r;
  }
  call(name: string, args: unknown[]): unknown {
    if (name === 'depth') return this.depth(args[0] as number, args[1] as number);
    throw new Error(`Unknown request ${name}`);
  }
}
