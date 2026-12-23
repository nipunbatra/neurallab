/**
 * Forward and backward pass of a stack of Transformer blocks, written by hand for
 * speed: 32-bit activations in one block of WebAssembly memory, with the matrix
 * products done by the SIMD routine in wasm.ts.
 *
 * It computes exactly what `Model` computes for `transformerGraph`, reads the same
 * parameters and writes the same gradients, so the two can be compared at any time.
 */
import type { RNG } from '../engine/rng';
import { normCdf } from '../engine/tensor';
import type { Model } from '../nn/model';
import { sinusoidalPositions } from '../nn/model';
import { blockId, type ArchConfig } from './model';
import { makeKernel, type Gemm } from './wasm';

/** A region of the shared memory: offset and length in floats. */
interface Buf { o: number; n: number }

export interface FastOptions {
  /** Fill the gradients of the model's parameters. */
  grad?: boolean;
  /** Dropout masks are drawn from this generator; without it dropout is off. */
  rng?: RNG;
  /** layers × heads multipliers on each head's output. */
  headGain?: ArrayLike<number>;
}

export interface FastResult {
  loss: number;
  /** Positions that took part in the loss, and how many were predicted correctly. */
  count: number;
  correct: number;
  /** Sequences whose every scored position was right. */
  exact: number;
}

const EPS = 1e-5;

export class FastTransformer {
  private a: ArchConfig;
  private V: number;
  private Tmax: number;
  private f: Float32Array;
  private gemm: Gemm;
  private at = 0;
  private w = new Map<string, Buf>();
  private g = new Map<string, Buf>();
  private wt = new Map<string, Buf>();
  private pos: Float64Array | null;
  private act: { x0: Buf; blocks: Record<string, Buf>[]; h: Buf; z: Buf; inv: Buf; logits: Buf; gl: Buf; gx: Buf; gm: Buf; t1: Buf; t2: Buf; t3: Buf; ts: Buf; gh: Buf; gq: Buf; gk: Buf; gv: Buf };
  private model: Model;

  /** Returns null when WebAssembly SIMD is unavailable; the caller then uses the reference engine. */
  static create(model: Model, a: ArchConfig, V: number, Tmax: number, Bmax: number): FastTransformer | null {
    const N = Bmax * Tmax;
    const params = [...model.params.values()].reduce((s, p) => s + p.tensor.size, 0);
    const wide = Math.max(a.dim, a.ff);
    const perBlock = N * (a.dim * 12 + a.ff * 2 + 2) + Bmax * a.heads * Tmax * Tmax;
    const shared = N * (a.dim * 10 + wide * 2 + V * 2 + 1) + 4 * Tmax * Math.max(Tmax, a.dim);
    const floats = params * 3 + a.layers * perBlock + shared + 4 * (64 + 32 * a.layers + 3 * model.params.size);
    const k = makeKernel(floats);
    return k ? new FastTransformer(model, a, V, Tmax, Bmax, k.f32, k.gemm) : null;
  }

  private constructor(model: Model, a: ArchConfig, V: number, Tmax: number, Bmax: number, f: Float32Array, gemm: Gemm) {
    this.model = model;
    this.a = a;
    this.V = V;
    this.Tmax = Tmax;
    this.f = f;
    this.gemm = gemm;
    const N = Bmax * Tmax;
    const D = a.dim;
    for (const p of model.params.values()) {
      this.w.set(p.key, this.alloc(p.tensor.size));
      this.g.set(p.key, this.alloc(p.tensor.size));
      if (p.kind === 'weight') this.wt.set(p.key, this.alloc(p.tensor.size));
    }
    this.pos = a.positions === 'sinusoidal' ? sinusoidalPositions(Tmax, D) : null;
    const x0 = this.alloc(N * D);
    const blocks = Array.from({ length: a.layers }, (_, l) => ({
      x: l === 0 ? x0 : this.alloc(N * D), z1: this.alloc(N * D), inv1: this.alloc(N), n1: this.alloc(N * D), q: this.alloc(N * D), k: this.alloc(N * D), v: this.alloc(N * D),
      attn: this.alloc(Bmax * a.heads * Tmax * Tmax), heads: this.alloc(N * D), m1: this.alloc(N * D), mid: this.alloc(N * D),
      z2: this.alloc(N * D), inv2: this.alloc(N), n2: this.alloc(N * D), pre: this.alloc(N * a.ff), hid: this.alloc(N * a.ff), m2: this.alloc(N * D),
    }));
    this.act = {
      x0, blocks, h: this.alloc(N * D), z: this.alloc(N * D), inv: this.alloc(N), logits: this.alloc(N * V), gl: this.alloc(N * V),
      gx: this.alloc(N * D), gm: this.alloc(N * D), t1: this.alloc(N * Math.max(D, a.ff)), t2: this.alloc(N * Math.max(D, a.ff)), t3: this.alloc(N * D), ts: this.alloc(4 * Tmax * Math.max(Tmax, D)),
      gh: this.alloc(N * D), gq: this.alloc(N * D), gk: this.alloc(N * D), gv: this.alloc(N * D),
    };
  }

  private alloc(n: number): Buf {
    const b = { o: this.at, n };
    this.at += n + ((4 - (n % 4)) % 4); // keep every buffer 16-byte aligned
    if (this.at > this.f.length) throw new Error('The Transformer needs more memory than was reserved.');
    return b;
  }

  /** C += A·B with row strides in floats. */
  private mul(A: number, rsA: number, csA: number, B: number, ldb: number, C: number, ldc: number, n: number, k: number, m: number): void {
    this.gemm(A * 4, rsA * 4, csA * 4, B * 4, ldb * 4, C * 4, ldc * 4, n, k, m);
  }

  private transpose(src: number, n: number, m: number, dst: number, ls = m, ld = n): void {
    const f = this.f;
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) f[dst + j * ld + i] = f[src + i * ls + j];
  }

  /** out = x·W + b */
  private affine(x: Buf, W: string, b: string, out: Buf, N: number, k: number, m: number): void {
    const f = this.f;
    const bias = this.w.get(b)!;
    for (let r = 0, o = out.o; r < N; r++, o += m) f.copyWithin(o, bias.o, bias.o + m);
    this.mul(x.o, k, 1, this.w.get(W)!.o, m, out.o, m, N, k, m);
  }

  /** Accumulates the gradients of an affine map; adds the gradient with respect to x into gx. */
  private affineBack(x: Buf, W: string, b: string, g: Buf, gx: Buf, N: number, k: number, m: number): void {
    const f = this.f;
    this.mul(x.o, 1, k, g.o, m, this.g.get(W)!.o, m, k, N, m);
    const gb = this.g.get(b)!.o;
    for (let r = 0, o = g.o; r < N; r++) for (let j = 0; j < m; j++, o++) f[gb + j] += f[o];
    this.mul(g.o, m, 1, this.wt.get(W)!.o, k, gx.o, k, N, m, k);
  }

  private norm(x: Buf, node: string, sfx: string, z: Buf, inv: Buf, out: Buf, N: number, D: number): void {
    const f = this.f;
    const ga = this.w.get(`${node}/gamma${sfx}`)!.o;
    const be = this.w.get(`${node}/beta${sfx}`)!.o;
    for (let r = 0; r < N; r++) {
      const o = r * D;
      let m = 0;
      for (let j = 0; j < D; j++) m += f[x.o + o + j];
      m /= D;
      let v = 0;
      for (let j = 0; j < D; j++) { const d = f[x.o + o + j] - m; v += d * d; }
      const s = 1 / Math.sqrt(v / D + EPS);
      f[inv.o + r] = s;
      for (let j = 0; j < D; j++) {
        const q = (f[x.o + o + j] - m) * s;
        f[z.o + o + j] = q;
        f[out.o + o + j] = q * f[ga + j] + f[be + j];
      }
    }
  }

  private normBack(node: string, sfx: string, z: Buf, inv: Buf, g: Buf, gx: Buf, N: number, D: number): void {
    const f = this.f;
    const ga = this.w.get(`${node}/gamma${sfx}`)!.o;
    const gga = this.g.get(`${node}/gamma${sfx}`)!.o;
    const gbe = this.g.get(`${node}/beta${sfx}`)!.o;
    for (let r = 0; r < N; r++) {
      const o = r * D;
      let gm = 0;
      let gz = 0;
      for (let j = 0; j < D; j++) {
        const q = f[g.o + o + j];
        const zj = f[z.o + o + j];
        f[gga + j] += q * zj;
        f[gbe + j] += q;
        const s = q * f[ga + j];
        gm += s;
        gz += s * zj;
      }
      gm /= D;
      gz /= D;
      const s = f[inv.o + r];
      for (let j = 0; j < D; j++) f[gx.o + o + j] += s * (f[g.o + o + j] * f[ga + j] - gm - gz * f[z.o + o + j]);
    }
  }

  private mask(b: Buf, n: number, x: Buf, rng?: RNG): boolean {
    const p = this.a.dropout;
    if (!rng || p <= 0) return false;
    const f = this.f;
    const s = 1 / (1 - p);
    for (let i = 0; i < n; i++) f[x.o + i] *= f[b.o + i] = rng.next() < p ? 0 : s;
    return true;
  }

  private copyParams(needGrad: boolean): void {
    const f = this.f;
    for (const p of this.model.params.values()) {
      const b = this.w.get(p.key)!;
      f.set(p.tensor.data, b.o);
      if (needGrad) {
        f.fill(0, this.g.get(p.key)!.o, this.g.get(p.key)!.o + b.n);
        const t = this.wt.get(p.key);
        if (t) this.transpose(b.o, p.tensor.shape[0], p.tensor.shape[1], t.o);
      }
    }
  }

  /** Loss on a batch of token ids; targets of −1 are ignored. Gradients land in `model.params`. */
  run(x: Int32Array, y: Int32Array | null, B: number, T: number, o: FastOptions = {}): FastResult {
    const { a, V, f, act } = this;
    const D = a.dim;
    const N = B * T;
    const H = a.heads;
    const dk = D / H;
    const grad = !!o.grad;
    this.copyParams(grad);

    // Embedding and positions.
    const E = this.w.get('embed/E')!.o;
    const P = this.w.get('positions/P')?.o;
    for (let r = 0; r < N; r++) {
      const e = E + x[r] * D;
      const t = r % T;
      for (let j = 0; j < D; j++) f[act.x0.o + r * D + j] = f[e + j] + (P !== undefined ? f[P + t * D + j] : this.pos ? this.pos[t * D + j] : 0);
    }

    let cur = act.x0;
    const dropped: [boolean, boolean][] = [];
    for (let l = 0; l < a.layers; l++) {
      const b = act.blocks[l];
      const id = blockId(l);
      let src = cur;
      if (a.normFirst) { this.norm(cur, id, '1', b.z1, b.inv1, b.n1, N, D); src = b.n1; }
      this.affine(src, `${id}/Wq`, `${id}/bq`, b.q, N, D, D);
      this.affine(src, `${id}/Wk`, `${id}/bk`, b.k, N, D, D);
      this.affine(src, `${id}/Wv`, `${id}/bv`, b.v, N, D, D);
      f.fill(0, b.heads.o, b.heads.o + N * D);
      this.attend(b, l, B, T, D, H, dk, o.headGain);
      this.affine(b.heads, `${id}/Wo`, `${id}/bo`, act.t3, N, D, D);
      const d1 = this.mask(b.m1, N * D, act.t3, o.rng);
      for (let i = 0; i < N * D; i++) f[act.t3.o + i] += f[cur.o + i];
      let ffIn: Buf;
      if (a.normFirst) {
        f.copyWithin(b.mid.o, act.t3.o, act.t3.o + N * D);
        this.norm(b.mid, id, '2', b.z2, b.inv2, b.n2, N, D);
        ffIn = b.n2;
      } else {
        this.norm(act.t3, id, '1', b.z1, b.inv1, b.mid, N, D);
        ffIn = b.mid;
      }
      this.affine(ffIn, `${id}/W1`, `${id}/b1`, b.pre, N, D, a.ff);
      this.activate(b.pre, b.hid, N * a.ff);
      this.affine(b.hid, `${id}/W2`, `${id}/b2`, act.t3, N, a.ff, D);
      const d2 = this.mask(b.m2, N * D, act.t3, o.rng);
      for (let i = 0; i < N * D; i++) f[act.t3.o + i] += f[b.mid.o + i];
      if (!a.normFirst) this.norm(act.t3, id, '2', b.z2, b.inv2, b.n2, N, D);
      dropped.push([d1, d2]);
      // The output is the next block's input; every block keeps its own copy for the backward pass.
      const dst = l + 1 < a.layers ? act.blocks[l + 1].x : act.h;
      const from = a.normFirst ? act.t3.o : b.n2.o;
      f.copyWithin(dst.o, from, from + N * D);
      cur = dst;
    }
    let top = cur;
    if (a.normFirst) { this.norm(cur, 'norm', '', act.z, act.inv, act.t3, N, D); top = act.t3; }
    this.affine(top, 'logits/W', 'logits/b', act.logits, N, D, V);
    if (!y) return { loss: NaN, count: 0, correct: 0, exact: 0 };

    // Softmax cross-entropy.
    let loss = 0;
    let count = 0;
    let correct = 0;
    let exact = 0;
    for (let i = 0; i < N; i++) if (y[i] >= 0) count++;
    const scale = 1 / Math.max(1, count);
    for (let b = 0; b < B; b++) {
      let ok = true;
      for (let t = 0; t < T; t++) {
        const r = b * T + t;
        const L = act.logits.o + r * V;
        const G = act.gl.o + r * V;
        if (y[r] < 0) { if (grad) f.fill(0, G, G + V); continue; }
        let mx = -Infinity;
        let arg = 0;
        for (let j = 0; j < V; j++) if (f[L + j] > mx) { mx = f[L + j]; arg = j; }
        let z = 0;
        for (let j = 0; j < V; j++) z += f[G + j] = Math.exp(f[L + j] - mx);
        loss += Math.log(z) + mx - f[L + y[r]];
        if (arg === y[r]) correct++; else ok = false;
        for (let j = 0; j < V; j++) f[G + j] *= scale / z;
        f[G + y[r]] -= scale;
      }
      if (ok) exact++;
    }
    if (grad) this.backward(x, top, B, T, dropped);
    return { loss: loss * scale, count, correct, exact };
  }

  private activate(pre: Buf, out: Buf, n: number): void {
    const f = this.f;
    const p = pre.o;
    const h = out.o;
    switch (this.a.activation) {
      case 'relu': for (let i = 0; i < n; i++) { const v = f[p + i]; f[h + i] = v > 0 ? v : 0; } break;
      case 'gelu': for (let i = 0; i < n; i++) { const v = f[p + i]; f[h + i] = v * phi(v); } break;
      case 'silu': for (let i = 0; i < n; i++) { const v = f[p + i]; f[h + i] = v / (1 + Math.exp(-v)); } break;
      case 'tanh': for (let i = 0; i < n; i++) f[h + i] = Math.tanh(f[p + i]); break;
      default: f.copyWithin(h, p, p + n);
    }
  }
  /** g *= act′(pre) */
  private activateBack(pre: Buf, out: Buf, g: Buf, n: number): void {
    const f = this.f;
    const p = pre.o;
    const h = out.o;
    const q = g.o;
    switch (this.a.activation) {
      case 'relu': for (let i = 0; i < n; i++) if (f[p + i] <= 0) f[q + i] = 0; break;
      case 'gelu': for (let i = 0; i < n; i++) { const v = f[p + i]; f[q + i] *= phi(v) + v * 0.3989422804014327 * Math.exp(-0.5 * v * v); } break;
      case 'silu': for (let i = 0; i < n; i++) { const s = 1 / (1 + Math.exp(-f[p + i])); f[q + i] *= s * (1 + f[p + i] * (1 - s)); } break;
      case 'tanh': for (let i = 0; i < n; i++) f[q + i] *= 1 - f[h + i] * f[h + i]; break;
    }
  }

  private attend(b: Record<string, Buf>, l: number, B: number, T: number, D: number, H: number, dk: number, gain?: ArrayLike<number>): void {
    const { f, act } = this;
    const s = 1 / Math.sqrt(dk);
    const kt = act.ts.o;
    for (let q = 0; q < B; q++)
      for (let h = 0; h < H; h++) {
        const row = q * T * D + h * dk;
        const A = b.attn.o + (q * H + h) * T * T;
        this.transpose(b.k.o + row, T, dk, kt, D, T);
        f.fill(0, A, A + T * T);
        this.mul(b.q.o + row, D, 1, kt, T, A, T, T, dk, T);
        for (let i = 0; i < T; i++) {
          const r = A + i * T;
          const m = this.a.causal ? i + 1 : T;
          let mx = -Infinity;
          for (let j = 0; j < m; j++) { const v = (f[r + j] *= s); if (v > mx) mx = v; }
          let z = 0;
          for (let j = 0; j < m; j++) z += f[r + j] = Math.exp(f[r + j] - mx);
          for (let j = 0; j < m; j++) f[r + j] /= z;
          for (let j = m; j < T; j++) f[r + j] = 0;
        }
        const g = gain ? gain[l * H + h] : 1;
        if (g !== 0) this.mul(A, T, 1, b.v.o + row, D, b.heads.o + row, D, T, T, dk);
        if (g !== 0 && g !== 1) for (let i = 0; i < T; i++) for (let j = 0; j < dk; j++) f[b.heads.o + row + i * D + j] *= g;
      }
  }

  private backward(x: Int32Array, top: Buf, B: number, T: number, dropped: [boolean, boolean][]): void {
    const { a, V, f, act } = this;
    const D = a.dim;
    const N = B * T;
    const H = a.heads;
    const dk = D / H;
    const ND = N * D;
    const { gx, gm, t1, t2, ts } = act;
    // gx always holds the gradient with respect to the current block's output.
    f.fill(0, gx.o, gx.o + ND);
    if (a.normFirst) {
      f.fill(0, gm.o, gm.o + ND);
      this.affineBack(top, 'logits/W', 'logits/b', act.gl, gm, N, D, V);
      this.normBack('norm', '', act.z, act.inv, gm, gx, N, D);
    } else this.affineBack(top, 'logits/W', 'logits/b', act.gl, gx, N, D, V);

    const { gh: gHeads, gq: gQ, gk: gK, gv: gV } = act;
    for (let l = a.layers - 1; l >= 0; l--) {
      const b = act.blocks[l];
      const id = blockId(l);
      // ---- feed-forward half: out = mid + drop(ffn(·)), then LN2 for post-norm
      let gSum = gx;
      if (!a.normFirst) {
        f.fill(0, gm.o, gm.o + ND);
        this.normBack(id, '2', b.z2, b.inv2, gx, gm, N, D);
        gSum = gm;
      }
      // gSum = gradient with respect to mid + drop(ffn)
      f.copyWithin(t2.o, gSum.o, gSum.o + ND);
      if (dropped[l][1]) for (let i = 0; i < ND; i++) f[t2.o + i] *= f[b.m2.o + i];
      f.fill(0, t1.o, t1.o + N * a.ff);
      this.affineBack(b.hid, `${id}/W2`, `${id}/b2`, t2, t1, N, a.ff, D);
      this.activateBack(b.pre, b.hid, t1, N * a.ff);
      if (a.normFirst) {
        f.fill(0, t2.o, t2.o + ND);
        this.affineBack(b.n2, `${id}/W1`, `${id}/b1`, t1, t2, N, D, a.ff);
        this.normBack(id, '2', b.z2, b.inv2, t2, gx, N, D); // gx is now the gradient at mid
        gSum = gx;
      } else {
        this.affineBack(b.mid, `${id}/W1`, `${id}/b1`, t1, gm, N, D, a.ff); // gm is now the gradient at mid
        f.fill(0, gx.o, gx.o + ND);
        this.normBack(id, '1', b.z1, b.inv1, gm, gx, N, D);
        gSum = gx;
      }
      // ---- attention half: gx = gradient at x + drop(attention)
      f.copyWithin(t2.o, gSum.o, gSum.o + ND);
      if (dropped[l][0]) for (let i = 0; i < ND; i++) f[t2.o + i] *= f[b.m1.o + i];
      f.fill(0, gHeads.o, gHeads.o + ND);
      this.affineBack(b.heads, `${id}/Wo`, `${id}/bo`, t2, gHeads, N, D, D);
      f.fill(0, gQ.o, gQ.o + ND);
      f.fill(0, gK.o, gK.o + ND);
      f.fill(0, gV.o, gV.o + ND);
      const s = 1 / Math.sqrt(dk);
      const vt = ts.o;
      const ga = ts.o + T * Math.max(T, D);
      for (let q = 0; q < B; q++)
        for (let h = 0; h < H; h++) {
          const row = q * T * D + h * dk;
          const A = b.attn.o + (q * H + h) * T * T;
          this.mul(A, 1, T, gHeads.o + row, D, gV.o + row, D, T, T, dk);
          this.transpose(b.v.o + row, T, dk, vt, D, T);
          f.fill(0, ga, ga + T * T);
          this.mul(gHeads.o + row, D, 1, vt, T, ga, T, T, dk, T);
          for (let i = 0; i < T; i++) {
            const m = a.causal ? i + 1 : T;
            const r = i * T;
            let d = 0;
            for (let j = 0; j < m; j++) d += f[ga + r + j] * f[A + r + j];
            for (let j = 0; j < m; j++) f[ga + r + j] = s * f[A + r + j] * (f[ga + r + j] - d);
            for (let j = m; j < T; j++) f[ga + r + j] = 0;
          }
          this.mul(ga, T, 1, b.k.o + row, D, gQ.o + row, D, T, T, dk);
          this.mul(ga, 1, T, b.q.o + row, D, gK.o + row, D, T, T, dk);
        }
      const src = a.normFirst ? b.n1 : b.x;
      const into = a.normFirst ? t2 : gx;
      if (a.normFirst) f.fill(0, t2.o, t2.o + ND);
      this.affineBack(src, `${id}/Wq`, `${id}/bq`, gQ, into, N, D, D);
      this.affineBack(src, `${id}/Wk`, `${id}/bk`, gK, into, N, D, D);
      this.affineBack(src, `${id}/Wv`, `${id}/bv`, gV, into, N, D, D);
      if (a.normFirst) this.normBack(id, '1', b.z1, b.inv1, t2, gx, N, D);
    }

    const gE = this.g.get('embed/E')!.o;
    const gP = this.g.get('positions/P')?.o;
    for (let r = 0; r < N; r++) {
      const e = gE + x[r] * D;
      const t = r % T;
      for (let j = 0; j < D; j++) {
        const v = f[gx.o + r * D + j];
        f[e + j] += v;
        if (gP !== undefined) f[gP + t * D + j] += v;
      }
    }
    for (const p of this.model.params.values()) {
      const src = this.g.get(p.key)!;
      const dst = p.tensor.ensureGrad();
      for (let i = 0; i < src.n; i++) dst[i] = f[src.o + i];
    }
  }

  /** Logits of one position after `run`, as ordinary numbers. */
  logitsAt(r: number): Float64Array {
    const o = this.act.logits.o + r * this.V;
    return Float64Array.from(this.f.subarray(o, o + this.V));
  }
  get maxTokens(): number {
    return this.Tmax;
  }
}

/** Standard normal CDF by cubic Hermite interpolation in a table; error below 1e-9 inside ±8. */
const TN = 2048;
const TR = 8;
const table = Float64Array.from({ length: TN + 1 }, (_, i) => normCdf(-TR + (2 * TR * i) / TN));
const slope = Float64Array.from({ length: TN + 1 }, (_, i) => { const v = -TR + (2 * TR * i) / TN; return ((0.3989422804014327 * Math.exp(-0.5 * v * v)) * 2 * TR) / TN; });
function phi(v: number): number {
  if (v >= TR) return 1;
  if (v <= -TR) return 0;
  const u = ((v + TR) * TN) / (2 * TR);
  const i = Math.floor(u);
  const t = u - i;
  const t2 = t * t;
  const t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * table[i] + (t3 - 2 * t2 + t) * slope[i] + (3 * t2 - 2 * t3) * table[i + 1] + (t3 - t2) * slope[i + 1];
}
