/**
 * Small one-step forecasters written on the autodiff engine: simple tanh RNN, GRU, LSTM, a strided
 * 1-D convolution, and an MLP on the raw window. The recurrent equations and gate order follow PyTorch.
 * `forward` keeps every state and gate so the page can show them. `predict` is a plain-loop copy of the
 * same arithmetic for long rollouts, checked against `forward` in the tests.
 */
import { add, conv2d, matmul, mul, noGrad, relu, reshape, sigmoid, slice, tanh, Tensor } from '../engine/tensor';
import { RNG } from '../engine/rng';

export type CellKind = 'rnn' | 'gru' | 'lstm' | 'conv' | 'mlp';
export const GATES = { rnn: 1, gru: 3, lstm: 4 } as const;
export const isRecurrent = (k: CellKind): k is 'rnn' | 'gru' | 'lstm' => k in GATES;
const KERNEL = 5;

export interface ForecasterConfig {
  cell: CellKind;
  units: number;
  window: number;
  /** Add the last observed value to the output, so the network predicts a change. */
  delta: boolean;
  /** Scale of the orthogonal recurrent matrix at initialization. */
  gain: number;
  seed: number;
}

export interface ForecastParam { key: string; tensor: Tensor; decay: boolean }

export interface ForwardTrace {
  y: Tensor;
  /** h_t for recurrent cells, each [batch, units]. */
  h: Tensor[];
  /** c_t for the LSTM. */
  c: Tensor[];
  gates: Record<string, Tensor[]>;
}

/** Orthonormal rows by Gram-Schmidt on a Gaussian matrix. */
export function orthogonal(n: number, r: RNG): Float64Array {
  const q = Float64Array.from({ length: n * n }, () => r.normal());
  for (let i = 0; i < n; i++) {
    for (let pass = 0; pass < 2; pass++) for (let j = 0; j < i; j++) {
      let d = 0;
      for (let k = 0; k < n; k++) d += q[i * n + k] * q[j * n + k];
      for (let k = 0; k < n; k++) q[i * n + k] -= d * q[j * n + k];
    }
    let s = 0;
    for (let k = 0; k < n; k++) s += q[i * n + k] ** 2;
    s = Math.sqrt(s);
    for (let k = 0; k < n; k++) q[i * n + k] /= s;
  }
  return q;
}

export class Forecaster {
  readonly params = new Map<string, ForecastParam>();

  constructor(readonly cfg: ForecasterConfig) {
    const r = new RNG(cfg.seed).fork('forecaster');
    const H = cfg.units;
    const L = cfg.window;
    const glorot = (i: number, o: number, fan = i + o) => { const a = Math.sqrt(6 / fan); return (n: number) => Float64Array.from({ length: n }, () => r.uniform(-a, a)); };
    const put = (key: string, shape: number[], data: Float64Array, decay = true) => this.params.set(key, { key, tensor: new Tensor(data, shape, true), decay });
    const { cell } = cfg;
    let out = H;
    if (isRecurrent(cell)) {
      const G = GATES[cell];
      put('W', [1, G * H], glorot(1, H)(G * H));
      put('b', [G * H], new Float64Array(G * H), false);
      const U = new Float64Array(H * G * H);
      for (let g = 0; g < G; g++) {
        const q = orthogonal(H, r);
        for (let i = 0; i < H; i++) for (let j = 0; j < H; j++) U[i * G * H + g * H + j] = cfg.gain * q[i * H + j];
      }
      put('U', [H, G * H], U);
      const c = new Float64Array(G * H);
      // Start with open memory: the LSTM's forget gate and the GRU's keep gate begin near 0.73.
      if (cell === 'lstm' || cell === 'gru') c.fill(1, H, 2 * H);
      put('c', [G * H], c, false);
    } else if (cell === 'conv') {
      const he = (fan: number) => { const s = Math.sqrt(2 / fan); return (n: number) => Float64Array.from({ length: n }, () => s * r.normal()); };
      put('K1', [1, KERNEL, 1, H], he(KERNEL)(KERNEL * H));
      put('b1', [H], new Float64Array(H), false);
      put('K2', [1, KERNEL, H, H], he(KERNEL * H)(KERNEL * H * H));
      put('b2', [H], new Float64Array(H), false);
      const l1 = Math.floor((L - KERNEL) / 2) + 1;
      const l2 = Math.floor((l1 - KERNEL) / 2) + 1;
      if (l2 < 1) throw new Error('The convolution needs a window of at least 13 steps');
      out = l2 * H;
    } else {
      const he = (fan: number) => { const s = Math.sqrt(2 / fan); return (n: number) => Float64Array.from({ length: n }, () => s * r.normal()); };
      put('W1', [L, H], he(L)(L * H));
      put('b1', [H], new Float64Array(H), false);
      put('W2', [H, H], he(H)(H * H));
      put('b2', [H], new Float64Array(H), false);
    }
    put('V', [out, 1], glorot(out, 1)(out));
    put('d', [1], new Float64Array(1), false);
  }

  get count(): number {
    let n = 0;
    for (const p of this.params.values()) n += p.tensor.size;
    return n;
  }
  private p(k: string): Tensor { return this.params.get(k)!.tensor; }

  /** x is [batch, window]. */
  forward(x: Tensor): ForwardTrace {
    const [B, L] = x.shape;
    const { cell, units: H } = this.cfg;
    const h: Tensor[] = [];
    const c: Tensor[] = [];
    const gates: Record<string, Tensor[]> = {};
    let top: Tensor;
    if (isRecurrent(cell)) {
      const keep = (k: string, t: Tensor) => { (gates[k] ??= []).push(t); return t; };
      let ht = Tensor.zeros([B, H]);
      let ct = Tensor.zeros([B, H]);
      for (let t = 0; t < L; t++) {
        const xw = add(matmul(slice(x, 1, t, t + 1), this.p('W')), this.p('b'));
        const hu = add(matmul(ht, this.p('U')), this.p('c'));
        const part = (s: Tensor, k: number) => slice(s, 1, k * H, (k + 1) * H);
        if (cell === 'rnn') ht = tanh(add(xw, hu));
        else if (cell === 'gru') {
          const r = keep('Reset gate', sigmoid(add(part(xw, 0), part(hu, 0))));
          const z = keep('Keep gate', sigmoid(add(part(xw, 1), part(hu, 1))));
          const m = tanh(add(part(xw, 2), mul(r, part(hu, 2))));
          ht = add(mul(add(mul(z, -1), 1), m), mul(z, ht));
        } else {
          const s = add(xw, hu);
          const i = keep('Input gate', sigmoid(part(s, 0)));
          const f = keep('Forget gate', sigmoid(part(s, 1)));
          const g = tanh(part(s, 2));
          const o = keep('Output gate', sigmoid(part(s, 3)));
          ct = add(mul(f, ct), mul(i, g));
          ht = mul(o, tanh(ct));
          c.push(ct);
        }
        h.push(ht);
      }
      top = ht;
    } else if (cell === 'conv') {
      const a = relu(add(conv2d(reshape(x, [B, 1, L, 1]), this.p('K1'), 2, 'valid'), this.p('b1')));
      const b = relu(add(conv2d(a, this.p('K2'), 2, 'valid'), this.p('b2')));
      top = reshape(b, [B, b.size / B]);
    } else {
      const a = relu(add(matmul(x, this.p('W1')), this.p('b1')));
      top = relu(add(matmul(a, this.p('W2')), this.p('b2')));
    }
    let y = add(matmul(top, this.p('V')), this.p('d'));
    if (this.cfg.delta) y = add(y, slice(x, 1, L - 1, L));
    return { y, h, c, gates };
  }

  /** One-step predictions for `n` windows stored row by row, without building a graph. */
  predict(x: Float64Array, n: number): Float64Array {
    const { cell, units: H, window: L } = this.cfg;
    const out = new Float64Array(n);
    const V = this.p('V').data;
    const d0 = this.p('d').data[0];
    if (!isRecurrent(cell)) return Float64Array.from(noGrad(() => this.forward(new Tensor(x, [n, L]))).y.data);
    const G = GATES[cell];
    const W = this.p('W').data;
    const b = this.p('b').data;
    const U = this.p('U').data;
    const bias = this.p('c').data;
    const sig = (v: number) => 1 / (1 + Math.exp(-v));
    const h = new Float64Array(H);
    const c = new Float64Array(H);
    const u = new Float64Array(G * H);
    for (let i = 0; i < n; i++) {
      h.fill(0);
      c.fill(0);
      for (let t = 0; t < L; t++) {
        const xt = x[i * L + t];
        u.set(bias);
        for (let k = 0; k < H; k++) {
          const hk = h[k];
          const o = k * G * H;
          for (let j = 0; j < G * H; j++) u[j] += hk * U[o + j];
        }
        if (cell === 'rnn') for (let j = 0; j < H; j++) h[j] = Math.tanh(xt * W[j] + b[j] + u[j]);
        else if (cell === 'gru') for (let j = 0; j < H; j++) {
          const r = sig(xt * W[j] + b[j] + u[j]);
          const z = sig(xt * W[H + j] + b[H + j] + u[H + j]);
          h[j] = (1 - z) * Math.tanh(xt * W[2 * H + j] + b[2 * H + j] + r * u[2 * H + j]) + z * h[j];
        } else for (let j = 0; j < H; j++) {
          const s = (g: number) => xt * W[g * H + j] + b[g * H + j] + u[g * H + j];
          c[j] = sig(s(1)) * c[j] + sig(s(0)) * Math.tanh(s(2));
          h[j] = sig(s(3)) * Math.tanh(c[j]);
        }
      }
      let y = d0;
      for (let k = 0; k < H; k++) y += h[k] * V[k];
      out[i] = y + (this.cfg.delta ? x[i * L + L - 1] : 0);
    }
    return out;
  }

  /** Feeds each prediction back as the newest input. Windows are scaled values, row by row. Returns [n, H]. */
  rollout(windows: Float64Array, n: number, H: number): Float64Array {
    const L = this.cfg.window;
    const w = windows.slice();
    const out = new Float64Array(n * H);
    for (let s = 0; s < H; s++) {
      const y = this.predict(w, n);
      for (let i = 0; i < n; i++) {
        out[i * H + s] = y[i];
        w.copyWithin(i * L, i * L + 1, (i + 1) * L);
        w[(i + 1) * L - 1] = y[i];
      }
    }
    return out;
  }

  /**
   * How strongly the prediction reacts to the past, averaged over the batch: the size of its derivative with
   * respect to each input value, and, for recurrent cells, to the whole state (h, plus c for the LSTM) after each step.
   */
  sensitivity(x: Float64Array, n: number): { input: Float64Array; state: Float64Array | null } {
    const L = this.cfg.window;
    const X = new Tensor(x, [n, L], true);
    // backward() adds into existing gradient arrays, so the optimizer's are set aside first and put back after.
    const saved = [...this.params.values()].map((p) => { const g = p.tensor.grad; p.tensor.grad = null; return g; });
    const t = this.forward(X);
    t.y.backward(new Float64Array(n).fill(1));
    [...this.params.values()].forEach((p, i) => { p.tensor.grad = saved[i]; });
    const input = new Float64Array(L);
    for (let i = 0; i < n; i++) for (let s = 0; s < L; s++) input[s] += Math.abs(X.grad![i * L + s]) / n;
    if (!t.h.length) return { input, state: null };
    const H = this.cfg.units;
    const state = Float64Array.from({ length: L }, (_, s) => {
      let m = 0;
      for (let i = 0; i < n; i++) {
        let q = 0;
        for (let k = i * H; k < (i + 1) * H; k++) q += (t.h[s].grad?.[k] ?? 0) ** 2 + (t.c[s]?.grad?.[k] ?? 0) ** 2;
        m += Math.sqrt(q) / n;
      }
      return m;
    });
    return { input, state };
  }
}

