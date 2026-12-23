/**
 * Executes a GraphSpec with the reference engine: parameter creation,
 * initialization, forward pass, hooks for inspection and intervention, and
 * serialization.
 */
import {
  Tensor, add, avgPool2d, batchNormTrain, concat, conv2d, elu, gather, gelu, layerNorm, leakyRelu, matmul,
  maskedFill, maxPool2d, mean, mul, permute, relu, reshape, sigmoid, silu, sin, sizeOf, slice, softmax, softplus, tanh,
} from '../engine/tensor';
import { RNG } from '../engine/rng';
import { analyzeGraph, type Activation, type GraphInfo, type GraphSpec, type InitScheme, type NodeSpec, type ParamSpec } from './layers';

export interface Param {
  key: string;
  node: string;
  name: string;
  kind: ParamSpec['kind'];
  tensor: Tensor;
  trainable: boolean;
}

/**
 * Called at every named site of the forward pass. Return a tensor to replace
 * the value (ablation, patching); return nothing to leave it alone.
 */
export type Hook = (node: string, site: string, t: Tensor) => Tensor | void;

export interface ForwardOptions {
  training?: boolean;
  /** Sets the running statistics of batch normalization to those of this input, then predicts as usual. */
  calibrate?: boolean;
  rng?: RNG;
  hook?: Hook;
}

export function applyActivation(x: Tensor, a: Activation | undefined): Tensor {
  switch (a) {
    case 'relu': return relu(x);
    case 'leakyRelu': return leakyRelu(x);
    case 'elu': return elu(x);
    case 'gelu': return gelu(x);
    case 'silu': return silu(x);
    case 'tanh': return tanh(x);
    case 'sigmoid': return sigmoid(x);
    case 'softplus': return softplus(x);
    case 'sin': return sin(x);
    default: return x;
  }
}

export function initWeight(p: ParamSpec, scheme: InitScheme, scale: number, rng: RNG): Float64Array {
  const n = sizeOf(p.shape);
  const w = new Float64Array(n);
  const fi = p.fanIn ?? 1;
  const fo = p.fanOut ?? 1;
  const normal = (sd: number) => {
    for (let i = 0; i < n; i++) w[i] = rng.normal(0, sd * scale);
  };
  const uniform = (lim: number) => {
    for (let i = 0; i < n; i++) w[i] = rng.uniform(-lim * scale, lim * scale);
  };
  switch (scheme) {
    case 'glorotUniform': uniform(Math.sqrt(6 / (fi + fo))); break;
    case 'glorotNormal': normal(Math.sqrt(2 / (fi + fo))); break;
    case 'heUniform': uniform(Math.sqrt(6 / fi)); break;
    case 'heNormal': normal(Math.sqrt(2 / fi)); break;
    case 'lecunNormal': normal(Math.sqrt(1 / fi)); break;
    case 'normal': normal(1); break;
    case 'zeros': break;
    case 'orthogonal': {
      const cols = p.shape[p.shape.length - 1];
      const rows = n / cols;
      orthogonal(w, rows, cols, rng);
      for (let i = 0; i < n; i++) w[i] *= scale;
    }
  }
  return w;
}

/** Fills a rows×cols block with orthonormal rows or columns, whichever are fewer (Gram–Schmidt on Gaussians). */
function orthogonal(w: Float64Array, rows: number, cols: number, rng: RNG): void {
  const tall = rows >= cols;
  const k = tall ? cols : rows;
  const len = tall ? rows : cols;
  const q: Float64Array[] = [];
  while (q.length < k) {
    const v = new Float64Array(len);
    for (let i = 0; i < len; i++) v[i] = rng.normal();
    for (let pass = 0; pass < 2; pass++)
      for (const u of q) {
        let d = 0;
        for (let i = 0; i < len; i++) d += u[i] * v[i];
        for (let i = 0; i < len; i++) v[i] -= d * u[i];
      }
    const nrm = Math.hypot(...v);
    if (nrm < 1e-8) continue;
    for (let i = 0; i < len; i++) v[i] /= nrm;
    q.push(v);
  }
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) w[r * cols + c] = tall ? q[c][r] : q[r][c];
}

export function sinusoidalPositions(T: number, D: number): Float64Array {
  const p = new Float64Array(T * D);
  for (let t = 0; t < T; t++)
    for (let i = 0; i < D; i++) {
      const w = Math.pow(10000, -(2 * Math.floor(i / 2)) / D);
      p[t * D + i] = i % 2 === 0 ? Math.sin(t * w) : Math.cos(t * w);
    }
  return p;
}

/** Small enough that token identity and position start on equal footing with the residual stream. */
const EMBEDDING_STD = 0.1;

export class Model {
  readonly spec: GraphSpec;
  readonly info: GraphInfo;
  readonly params = new Map<string, Param>();
  /** Running statistics of batch normalization: not trained, but part of the model state. */
  readonly buffers = new Map<string, Float64Array>();

  constructor(spec: GraphSpec, seed: number | RNG = 0) {
    this.spec = spec;
    this.info = analyzeGraph(spec);
    if (!this.info.ok) throw new Error(this.info.errors[0].message);
    const rng = seed instanceof RNG ? seed : new RNG(seed);
    for (const n of this.info.order) {
      for (const p of this.info.nodes[n.id].params) {
        let data: Float64Array;
        if (p.kind === 'weight') data = initWeight(p, n.init ?? 'glorotUniform', n.initScale ?? 1, rng);
        else if (p.kind === 'embedding') data = initWeight(p, 'normal', EMBEDDING_STD * (n.initScale ?? 1), rng);
        else data = new Float64Array(sizeOf(p.shape)).fill(p.kind === 'gain' ? 1 : 0);
        const key = `${n.id}/${p.name}`;
        this.params.set(key, {
          key, node: n.id, name: p.name, kind: p.kind, trainable: !n.frozen,
          tensor: new Tensor(data, p.shape, !n.frozen),
        });
      }
      if (n.type === 'batchnorm') {
        const d = this.info.nodes[n.id].shape!.at(-1)!;
        this.buffers.set(`${n.id}/mean`, new Float64Array(d));
        this.buffers.set(`${n.id}/var`, new Float64Array(d).fill(1));
      }
    }
  }

  p(node: string, name: string): Tensor {
    return this.params.get(`${node}/${name}`)!.tensor;
  }
  has(node: string, name: string): boolean {
    return this.params.has(`${node}/${name}`);
  }
  get trainable(): Param[] {
    return [...this.params.values()].filter((p) => p.trainable);
  }
  get inputNode(): NodeSpec {
    return this.info.order.find((n) => n.type === 'input')!;
  }

  setFrozen(node: string, frozen: boolean): void {
    for (const p of this.params.values())
      if (p.node === node) {
        p.trainable = !frozen;
        p.tensor.requiresGrad = !frozen;
        if (frozen) p.tensor.grad = null;
      }
  }

  zeroGrad(): void {
    for (const p of this.params.values()) p.tensor.grad = null;
  }

  /** x has shape [batch, ...input shape]. */
  forward(x: Tensor, opts: ForwardOptions = {}): Tensor {
    const vals = new Map<string, Tensor>();
    const site = (id: string, name: string, t: Tensor): Tensor => opts.hook?.(id, name, t) ?? t;
    for (const n of this.info.order) {
      const ins = n.inputs.map((i) => vals.get(i)!);
      const out = n.type === 'input' ? x : this.run(n, ins, opts, site);
      vals.set(n.id, site(n.id, 'out', out));
    }
    return vals.get(this.spec.output)!;
  }

  private run(
    n: NodeSpec, ins: Tensor[], opts: ForwardOptions, site: (id: string, s: string, t: Tensor) => Tensor,
  ): Tensor {
    const x = ins[0];
    const id = n.id;
    const act = (t: Tensor) => applyActivation(site(id, 'pre', t), n.activation);
    const affine = (t: Tensor, W: string, b: string) => {
      const y = matmul(t, this.p(id, W));
      return this.has(id, b) ? add(y, this.p(id, b)) : y;
    };
    switch (n.type) {
      case 'dense': return act(affine(x, 'W', 'b'));
      case 'activation': return act(x);
      case 'dropout': return dropout(x, n.rate ?? 0, opts);
      case 'flatten': return reshape(x, [x.shape[0], -1]);
      case 'add': return ins.slice(1).reduce((s, t) => add(s, t), x);
      case 'concat': return concat(ins, -1);
      case 'batchnorm': {
        const g = this.p(id, 'gamma');
        const b = this.p(id, 'beta');
        const mu = this.buffers.get(`${id}/mean`)!;
        const va = this.buffers.get(`${id}/var`)!;
        if (opts.training || opts.calibrate) {
          const r = batchNormTrain(x);
          const count = x.size / mu.length;
          const unbias = count > 1 ? count / (count - 1) : 1;
          const rate = opts.calibrate ? 1 : 0.1;
          for (let j = 0; j < mu.length; j++) {
            mu[j] += rate * (r.mean[j] - mu[j]);
            va[j] += rate * (r.variance[j] * unbias - va[j]);
          }
          if (!opts.calibrate) return add(mul(r.out, g), b);
        }
        const inv = va.map((v) => 1 / Math.sqrt(v + 1e-5));
        const z = mul(add(x, new Tensor(mu.map((v) => -v), [mu.length])), new Tensor(inv, [mu.length]));
        return add(mul(z, g), b);
      }
      case 'layernorm': return layerNorm(x, this.p(id, 'gamma'), this.p(id, 'beta'));
      case 'conv2d': {
        const y = conv2d(x, this.p(id, 'W'), n.stride, n.padding);
        return act(this.has(id, 'b') ? add(y, this.p(id, 'b')) : y);
      }
      case 'maxpool': return maxPool2d(x, n.size!, n.stride ?? n.size!, n.padding ?? 'valid');
      case 'avgpool': return avgPool2d(x, n.size!, n.stride ?? n.size!, n.padding ?? 'valid');
      case 'globalavgpool': return mean(reshape(x, [x.shape[0], -1, x.shape[3]]), 1);
      case 'embedding': return gather(this.p(id, 'E'), x.data, x.shape);
      case 'posenc': {
        const [, T, D] = x.shape;
        const P = n.posKind === 'learned'
          ? slice(this.p(id, 'P'), 0, 0, T)
          : new Tensor(sinusoidalPositions(T, D), [T, D]);
        return add(x, site(id, 'pos', P));
      }
      case 'rnn': return this.runRnn(n, x, site);
      case 'attention': return this.runAttention(n, x, site);
      case 'transformer': {
        const ln = (t: Tensor, k: 1 | 2) => layerNorm(t, this.p(id, `gamma${k}`), this.p(id, `beta${k}`));
        const drop = (t: Tensor) => dropout(t, n.rate ?? 0, opts);
        const ffn = (t: Tensor) => {
          const h = applyActivation(site(id, 'ffPre', affine(t, 'W1', 'b1')), n.activation);
          return affine(site(id, 'ffHidden', h), 'W2', 'b2');
        };
        if (n.normFirst !== false) {
          const a = site(id, 'attnOut', this.runAttention(n, site(id, 'norm1', ln(x, 1)), site));
          const mid = site(id, 'mid', add(x, drop(a)));
          const f = site(id, 'ffOut', ffn(site(id, 'norm2', ln(mid, 2))));
          return add(mid, drop(f));
        }
        const a = site(id, 'attnOut', this.runAttention(n, x, site));
        const mid = site(id, 'mid', ln(add(x, drop(a)), 1));
        const f = site(id, 'ffOut', ffn(mid));
        return ln(add(mid, drop(f)), 2);
      }
      case 'seqpool': {
        if (n.pool === 'last') return reshape(slice(x, 1, x.shape[1] - 1, x.shape[1]), [x.shape[0], x.shape[2]]);
        return mean(x, 1);
      }
      case 'input': return x;
    }
  }

  private runAttention(n: NodeSpec, x: Tensor, site: (id: string, s: string, t: Tensor) => Tensor): Tensor {
    const [B, T, D] = x.shape;
    const H = n.heads!;
    const dk = D / H;
    const id = n.id;
    const project = (k: string) => {
      const y = matmul(x, this.p(id, `W${k}`));
      const z = this.has(id, `b${k}`) ? add(y, this.p(id, `b${k}`)) : y;
      return site(id, k, permute(reshape(z, [B, T, H, dk]), [0, 2, 1, 3]));
    };
    const q = project('q');
    const k = project('k');
    const v = project('v');
    let scores = site(id, 'scores', mul(matmul(q, permute(k, [0, 1, 3, 2])), 1 / Math.sqrt(dk)));
    if (n.causal) {
      const keep = new Uint8Array(T * T);
      for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++) keep[i * T + j] = 1;
      scores = maskedFill(scores, keep, -1e9);
    }
    const attn = site(id, 'attn', softmax(scores));
    const heads = site(id, 'heads', matmul(attn, v)); // [B, H, T, dk]
    const merged = reshape(permute(heads, [0, 2, 1, 3]), [B, T, D]);
    const o = matmul(merged, this.p(id, 'Wo'));
    return this.has(id, 'bo') ? add(o, this.p(id, 'bo')) : o;
  }

  /** Gate order and equations follow PyTorch (GRU: r, z, n; LSTM: i, f, g, o). */
  private runRnn(n: NodeSpec, x: Tensor, site: (id: string, s: string, t: Tensor) => Tensor): Tensor {
    const [B, T] = x.shape;
    const H = n.units!;
    const id = n.id;
    const xw = add(matmul(x, this.p(id, 'W')), this.p(id, 'b'));
    const G = xw.shape[2];
    let h = Tensor.zeros([B, H]);
    let c = Tensor.zeros([B, H]);
    const seq: Tensor[] = [];
    for (let t = 0; t < T; t++) {
      const xt = reshape(slice(xw, 1, t, t + 1), [B, G]);
      const hu = add(matmul(h, this.p(id, 'U')), this.p(id, 'c'));
      const part = (s: Tensor, k: number) => slice(s, 1, k * H, (k + 1) * H);
      if (n.cell === 'rnn') h = tanh(add(xt, hu));
      else if (n.cell === 'gru') {
        const r = sigmoid(add(part(xt, 0), part(hu, 0)));
        const z = sigmoid(add(part(xt, 1), part(hu, 1)));
        const m = tanh(add(part(xt, 2), mul(r, part(hu, 2))));
        h = add(mul(add(mul(z, -1), 1), m), mul(z, h));
      } else {
        const s = add(xt, hu);
        const i = sigmoid(part(s, 0));
        const f = sigmoid(part(s, 1));
        const g = tanh(part(s, 2));
        const o = sigmoid(part(s, 3));
        c = add(mul(f, c), mul(i, g));
        h = mul(o, tanh(c));
      }
      h = site(id, `h${t}`, h);
      if (n.returnSequences) seq.push(reshape(h, [B, 1, H]));
    }
    return n.returnSequences ? concat(seq, 1) : h;
  }

  // ---- state ------------------------------------------------------------

  getState(): ModelState {
    const params: ModelState['params'] = {};
    for (const p of this.params.values()) params[p.key] = { shape: p.tensor.shape, data: Array.from(p.tensor.data) };
    const buffers: ModelState['buffers'] = {};
    for (const [k, v] of this.buffers) buffers[k] = Array.from(v);
    return { params, buffers };
  }

  setState(s: ModelState): void {
    for (const p of this.params.values()) {
      const src = s.params[p.key];
      if (!src) throw new Error(`The saved weights have no entry for ${p.key}`);
      if (src.data.length !== p.tensor.size) throw new Error(`Saved ${p.key} has shape [${src.shape}], the model needs [${p.tensor.shape}]`);
      p.tensor.data.set(src.data);
    }
    for (const [k, v] of this.buffers) if (s.buffers?.[k]) v.set(s.buffers[k]);
  }

  static fromState(spec: GraphSpec, s: ModelState): Model {
    const m = new Model(spec, 0);
    m.setState(s);
    return m;
  }

  /** All trainable parameters in one vector, in a stable order. */
  flatten(): Float64Array {
    const ps = [...this.params.values()];
    const out = new Float64Array(ps.reduce((s, p) => s + p.tensor.size, 0));
    let o = 0;
    for (const p of ps) {
      out.set(p.tensor.data, o);
      o += p.tensor.size;
    }
    return out;
  }
  unflatten(v: Float64Array): void {
    let o = 0;
    for (const p of this.params.values()) {
      p.tensor.data.set(v.subarray(o, o + p.tensor.size));
      o += p.tensor.size;
    }
  }
}

export interface ModelState {
  params: Record<string, { shape: number[]; data: number[] }>;
  buffers: Record<string, number[]>;
}

function dropout(x: Tensor, rate: number, opts: ForwardOptions): Tensor {
  if (!opts.training || rate <= 0) return x;
  if (!opts.rng) throw new Error('Dropout during training needs a random generator');
  const s = 1 / (1 - rate);
  const m = new Float64Array(x.size);
  for (let i = 0; i < m.length; i++) m[i] = opts.rng.next() < rate ? 0 : s;
  return mul(x, new Tensor(m, x.shape));
}

