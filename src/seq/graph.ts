/** Small graphs, graph convolutions and the baselines they are compared with. */
import { add, matmul, relu, softmaxCrossEntropy, Tensor } from '../engine/tensor';
import { RNG } from '../engine/rng';

export interface Graph {
  n: number;
  edges: [number, number][];
  labels: Int32Array;
  classes: string[];
  /** Node features, [n, d]. */
  x: Float64Array;
  d: number;
}

/**
 * Zachary (1977), "An information flow model for conflict and fission in small groups":
 * who met whom outside the karate club, and which side each member joined after it split.
 */
const KARATE = [
  [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 17, 19, 21, 31], [2, 3, 7, 13, 17, 19, 21, 30], [3, 7, 8, 9, 13, 27, 28, 32], [7, 12, 13], [6, 10], [6, 10, 16], [16], [], [30, 32, 33], [33],
  [], [], [], [33], [32, 33], [32, 33], [], [], [32, 33], [33], [32, 33], [], [32, 33], [25, 27, 29, 32, 33], [25, 27, 31], [31], [29, 33], [33], [31, 33], [32, 33], [32, 33], [32, 33], [33],
];
const OFFICER = new Set([9, 14, 15, 18, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]);

export function karate(): Graph {
  const n = 34;
  const edges = KARATE.flatMap((to, i) => to.map((j) => [i, j] as [number, number]));
  const x = new Float64Array(n * n);
  for (let i = 0; i < n; i++) x[i * n + i] = 1; // no attributes, so each member is only an identity
  return { n, edges, labels: Int32Array.from({ length: n }, (_, i) => (OFFICER.has(i) ? 1 : 0)), classes: ['Instructor’s side', 'President’s side'], x, d: n };
}

/** Groups of equal size; a pair is linked with probability `pin` inside a group and `pout` across groups. */
export function blockModel(o: { groups: number; size: number; pin: number; pout: number; signal: number; seed: number }): Graph {
  const r = new RNG(o.seed).fork('blocks');
  const n = o.groups * o.size;
  const labels = Int32Array.from({ length: n }, (_, i) => Math.floor(i / o.size));
  const edges: [number, number][] = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (r.next() < (labels[i] === labels[j] ? o.pin : o.pout)) edges.push([i, j]);
  const d = 8;
  const centre = Float64Array.from({ length: o.groups * d }, () => r.normal());
  const x = Float64Array.from({ length: n * d }, (_, q) => o.signal * centre[labels[Math.floor(q / d)] * d + (q % d)] + r.normal());
  return { n, edges, labels, classes: Array.from({ length: o.groups }, (_, i) => `Group ${'ABCD'[i]}`), x, d };
}

export function neighbours(g: Graph): number[][] {
  const out: number[][] = Array.from({ length: g.n }, () => []);
  for (const [i, j] of g.edges) { out[i].push(j); out[j].push(i); }
  return out.map((v) => v.sort((a, b) => a - b));
}

/** D^-1/2 (A + I) D^-1/2 with D counting the added self-loop (Kipf and Welling, 2017). */
export function normalizedAdjacency(g: Graph): Float64Array {
  const { n } = g;
  const a = new Float64Array(n * n);
  for (let i = 0; i < n; i++) a[i * n + i] = 1;
  for (const [i, j] of g.edges) a[i * n + j] = a[j * n + i] = 1;
  const deg = new Float64Array(n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) deg[i] += a[i * n + j];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) a[i * n + j] /= Math.sqrt(deg[i] * deg[j]);
  return a;
}

/** The same number of labelled nodes per class, chosen by seed. */
export function labelledNodes(g: Graph, perClass: number, seed: number): boolean[] {
  const mask = new Array<boolean>(g.n).fill(false);
  const order = new RNG(seed).fork('labelled').permutation(g.n);
  const seen = new Map<number, number>();
  for (const i of order) {
    const k = seen.get(g.labels[i]) ?? 0;
    if (k < perClass) { mask[i] = true; seen.set(g.labels[i], k + 1); }
  }
  return mask;
}

export interface GraphNetOptions { layers: number; hidden: number; skip: boolean; seed: number }

/** H' = relu(Â H W + b), with no activation on the last layer. With `mix = null` the edges are ignored and this is an MLP. */
export class GraphNet {
  readonly W: Tensor[] = [];
  readonly b: Tensor[] = [];
  private readonly x: Tensor;
  private readonly mix: Tensor | null;
  constructor(readonly g: Graph, mix: Float64Array | null, readonly o: GraphNetOptions) {
    const r = new RNG(o.seed).fork('graph-net');
    const K = g.classes.length;
    for (let l = 0; l < o.layers; l++) {
      const i = l ? o.hidden : g.d;
      const q = l === o.layers - 1 ? K : o.hidden;
      const a = Math.sqrt(6 / (i + q));
      this.W.push(new Tensor(Float64Array.from({ length: i * q }, () => r.uniform(-a, a)), [i, q], true));
      this.b.push(new Tensor(new Float64Array(q), [q], true));
    }
    this.x = new Tensor(g.x, [g.n, g.d]);
    this.mix = mix && new Tensor(mix, [g.n, g.n]);
  }
  /** `messages[l]` is H W before mixing; `h[l]` is the layer's output. */
  forward(): { logits: Tensor; messages: Tensor[]; h: Tensor[] } {
    const messages: Tensor[] = [];
    const hs: Tensor[] = [];
    let h = this.x;
    for (let l = 0; l < this.o.layers; l++) {
      const m = matmul(h, this.W[l]);
      messages.push(m);
      const z = add(this.mix ? matmul(this.mix, m) : m, this.b[l]);
      const last = l === this.o.layers - 1;
      const next = last ? z : relu(z);
      h = this.o.skip && l > 0 && !last ? add(next, h) : next;
      hs.push(h);
    }
    return { logits: h, messages, h: hs };
  }
  loss(logits: Tensor, mask: boolean[]): Tensor {
    return softmaxCrossEntropy(logits, Array.from(this.g.labels, (y, i) => (mask[i] ? y : -1)));
  }
  get targets() {
    return this.W.flatMap((w, l) => [{ key: `W${l}`, tensor: w, decay: true }, { key: `b${l}`, tensor: this.b[l], decay: false }]);
  }
}

/** Labels spread along edges until nothing changes; labelled nodes are held fixed. Returns [n, classes] shares. */
export function labelPropagation(g: Graph, mask: boolean[], rounds = 500): Float64Array {
  const K = g.classes.length;
  const near = neighbours(g);
  let f = new Float64Array(g.n * K).fill(1 / K);
  const clamp = (v: Float64Array) => mask.forEach((m, i) => { if (m) for (let k = 0; k < K; k++) v[i * K + k] = k === g.labels[i] ? 1 : 0; });
  clamp(f);
  for (let r = 0; r < rounds; r++) {
    const q = f.slice();
    for (let i = 0; i < g.n; i++) if (near[i].length) for (let k = 0; k < K; k++) { let s = 0; for (const j of near[i]) s += f[j * K + k]; q[i * K + k] = s / near[i].length; }
    clamp(q);
    let change = 0;
    for (let i = 0; i < q.length; i++) change = Math.max(change, Math.abs(q[i] - f[i]));
    f = q;
    if (change < 1e-9) break;
  }
  return f;
}

export function argmaxRows(v: ArrayLike<number>, n: number, K: number): Int32Array {
  return Int32Array.from({ length: n }, (_, i) => { let b = 0; for (let k = 1; k < K; k++) if (v[i * K + k] > v[i * K + b]) b = k; return b; });
}
export function accuracy(pred: ArrayLike<number>, g: Graph, mask: boolean[]): number {
  let right = 0;
  let n = 0;
  for (let i = 0; i < g.n; i++) if (!mask[i]) { n++; if (pred[i] === g.labels[i]) right++; }
  return n ? right / n : NaN;
}

/** Mean distance (1 − cosine similarity) over all pairs of node vectors; 0 means every node looks the same. */
export function spreadOfNodes(h: ArrayLike<number>, n: number): number {
  const d = h.length / n;
  const len = Float64Array.from({ length: n }, (_, i) => { let s = 0; for (let k = 0; k < d; k++) s += h[i * d + k] ** 2; return Math.sqrt(s); });
  let t = 0;
  let c = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    if (!len[i] || !len[j]) continue; // a node with an all-zero vector has no direction
    let s = 0;
    for (let k = 0; k < d; k++) s += h[i * d + k] * h[j * d + k];
    t += Math.max(0, 1 - s / (len[i] * len[j]));
    c++;
  }
  return c ? t / c : 0;
}

/** Fruchterman-Reingold: linked nodes attract, all nodes repel. Starts from a circle, so the result is always the same. */
export function layout(g: Graph, rounds = 400): Float64Array {
  const { n } = g;
  const p = new Float64Array(2 * n);
  // Golden-angle spiral: no two nodes coincide and no direction is favoured.
  for (let i = 0; i < n; i++) { const r = Math.sqrt((i + 0.5) / n); p[2 * i] = r * Math.cos(i * 2.399963); p[2 * i + 1] = r * Math.sin(i * 2.399963); }
  const k = 1.1 / Math.sqrt(n);
  const f = new Float64Array(2 * n);
  for (let t = 0; t < rounds; t++) {
    f.fill(0);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const dx = p[2 * i] - p[2 * j];
      const dy = p[2 * i + 1] - p[2 * j + 1];
      const q = (k * k) / Math.max(dx * dx + dy * dy, 1e-6);
      f[2 * i] += dx * q; f[2 * i + 1] += dy * q; f[2 * j] -= dx * q; f[2 * j + 1] -= dy * q;
    }
    for (const [i, j] of g.edges) {
      const dx = p[2 * i] - p[2 * j];
      const dy = p[2 * i + 1] - p[2 * j + 1];
      const q = Math.hypot(dx, dy) / k;
      f[2 * i] -= dx * q; f[2 * i + 1] -= dy * q; f[2 * j] += dx * q; f[2 * j + 1] += dy * q;
    }
    const heat = 0.12 * (1 - t / rounds) + 0.001;
    for (let i = 0; i < n; i++) {
      // A weak pull to the centre keeps separate components on the page.
      f[2 * i] -= p[2 * i] * 0.6; f[2 * i + 1] -= p[2 * i + 1] * 0.6;
      const m = Math.hypot(f[2 * i], f[2 * i + 1]) || 1;
      const s = Math.min(m, heat) / m;
      p[2 * i] += f[2 * i] * s; p[2 * i + 1] += f[2 * i + 1] * s;
    }
  }
  return p;
}
