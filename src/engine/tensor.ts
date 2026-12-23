/**
 * NeuralLab reference engine: a small tensor library with reverse-mode
 * automatic differentiation, written from scratch.
 *
 * - Storage is always Float64Array, row-major. Double precision keeps
 *   finite-difference checks meaningful and makes this engine the yardstick
 *   that the float32 GPU backends are verified against.
 * - Every differentiable operation stores its parents and a closure that adds
 *   its contribution to the parents' gradients. `backward()` walks the graph
 *   in reverse topological order.
 * - Images are NHWC and convolution kernels are [kh, kw, in, out], matching
 *   TensorFlow, so weights move between engines without a transpose.
 */

let gradEnabled = true;

/** Runs `fn` without recording operations for differentiation. */
export function noGrad<T>(fn: () => T): T {
  const prev = gradEnabled;
  gradEnabled = false;
  try {
    return fn();
  } finally {
    gradEnabled = prev;
  }
}

export const sizeOf = (shape: readonly number[]): number => {
  let s = 1;
  for (const d of shape) s *= d;
  return s;
};

type Data = Float64Array;
type NumArray = ArrayLike<number>;

export class Tensor {
  readonly data: Data;
  readonly shape: number[];
  grad: Data | null = null;
  requiresGrad: boolean;
  op: string;
  parents: Tensor[] = [];
  private backwardFn: (() => void) | null = null;

  constructor(data: NumArray, shape: number[], requiresGrad = false, op = 'leaf') {
    this.data = data instanceof Float64Array ? data : Float64Array.from(data as ArrayLike<number>);
    this.shape = shape;
    this.requiresGrad = requiresGrad;
    this.op = op;
    if (this.data.length !== sizeOf(shape)) {
      throw new Error(`Tensor data has ${this.data.length} values but shape [${shape}] needs ${sizeOf(shape)}`);
    }
  }

  get size(): number {
    return this.data.length;
  }
  get rank(): number {
    return this.shape.length;
  }

  static zeros(shape: number[], requiresGrad = false): Tensor {
    return new Tensor(new Float64Array(sizeOf(shape)), shape, requiresGrad);
  }
  static full(shape: number[], value: number): Tensor {
    return new Tensor(new Float64Array(sizeOf(shape)).fill(value), shape);
  }
  static scalar(value: number): Tensor {
    return new Tensor(new Float64Array([value]), []);
  }
  static from(rows: number[][]): Tensor {
    return new Tensor(Float64Array.from(rows.flat()), [rows.length, rows[0]?.length ?? 0]);
  }

  item(): number {
    if (this.size !== 1) throw new Error(`item() needs one element, tensor has shape [${this.shape}]`);
    return this.data[0];
  }

  /** The same values, cut off from the graph. */
  detach(): Tensor {
    return new Tensor(this.data, this.shape);
  }

  ensureGrad(): Data {
    if (!this.grad) this.grad = new Float64Array(this.size);
    return this.grad;
  }

  zeroGrad(): void {
    if (this.grad) this.grad.fill(0);
  }

  /**
   * Reverse-mode sweep. Gradients accumulate in leaves across calls. Intermediate
   * results start each sweep from zero, or an earlier sweep would be passed on twice.
   */
  backward(seed?: NumArray): void {
    if (!this.requiresGrad) throw new Error('backward() called on a tensor that does not require gradients');
    const topo = topologicalOrder(this);
    for (const t of topo) if (t.backwardFn) t.zeroGrad();
    const g = this.ensureGrad();
    if (seed) for (let i = 0; i < g.length; i++) g[i] += seed[i];
    else {
      if (this.size !== 1) throw new Error('backward() without a seed needs a scalar');
      g[0] += 1;
    }
    for (let i = topo.length - 1; i >= 0; i--) {
      const t = topo[i];
      if (t.backwardFn && t.grad) t.backwardFn();
    }
  }

  // ---- method sugar -------------------------------------------------------
  add(o: Tensor | number) { return add(this, o); }
  sub(o: Tensor | number) { return sub(this, o); }
  mul(o: Tensor | number) { return mul(this, o); }
  div(o: Tensor | number) { return div(this, o); }
  neg() { return mul(this, -1); }
  matmul(o: Tensor) { return matmul(this, o); }
  pow(p: number) { return pow(this, p); }
  exp() { return exp(this); }
  log() { return log(this); }
  sqrt() { return pow(this, 0.5); }
  square() { return square(this); }
  abs() { return abs(this); }
  sin() { return sin(this); }
  cos() { return cos(this); }
  tanh() { return tanh(this); }
  sigmoid() { return sigmoid(this); }
  relu() { return relu(this); }
  softplus() { return softplus(this); }
  sum(axis?: number, keep = false) { return sum(this, axis, keep); }
  mean(axis?: number, keep = false) { return mean(this, axis, keep); }
  reshape(shape: number[]) { return reshape(this, shape); }
  transpose() { return transpose(this); }
  permute(axes: number[]) { return permute(this, axes); }
  slice(axis: number, start: number, end: number) { return slice(this, axis, start, end); }
  softmax() { return softmax(this); }
  logSoftmax() { return logSoftmax(this); }

  /** Internal: attach graph bookkeeping to a freshly computed result. */
  static make(data: Data, shape: number[], op: string, parents: Tensor[], backward: (out: Tensor) => void): Tensor {
    const out = new Tensor(data, shape, false, op);
    if (gradEnabled && parents.some((p) => p.requiresGrad)) {
      out.requiresGrad = true;
      out.parents = parents;
      out.backwardFn = () => backward(out);
    }
    return out;
  }
}

/** Parents before children, iteratively so deep graphs cannot overflow the stack. */
export function topologicalOrder(root: Tensor): Tensor[] {
  const order: Tensor[] = [];
  const seen = new Set<Tensor>();
  const stack: [Tensor, number][] = [[root, 0]];
  seen.add(root);
  while (stack.length) {
    const top = stack[stack.length - 1];
    const [node, i] = top;
    if (i < node.parents.length) {
      top[1]++;
      const p = node.parents[i];
      if (p.requiresGrad && !seen.has(p)) {
        seen.add(p);
        stack.push([p, 0]);
      }
    } else {
      order.push(node);
      stack.pop();
    }
  }
  return order;
}

const lift = (x: Tensor | number): Tensor => (typeof x === 'number' ? Tensor.scalar(x) : x);

// ---- broadcasting --------------------------------------------------------

export function broadcastShape(a: number[], b: number[]): number[] {
  const n = Math.max(a.length, b.length);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const x = a[a.length - n + i] ?? 1;
    const y = b[b.length - n + i] ?? 1;
    if (x !== y && x !== 1 && y !== 1) throw new Error(`Shapes [${a}] and [${b}] cannot be broadcast together`);
    out[i] = x === 1 ? y : x;
  }
  return out;
}

const sameShape = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);

/** For each output element, the flat index it reads from an operand of shape `from`. */
function broadcastIndex(from: number[], to: number[]): Int32Array {
  const n = sizeOf(to);
  const idx = new Int32Array(n);
  const strides = new Array<number>(to.length).fill(0);
  let s = 1;
  for (let i = to.length - 1; i >= 0; i--) {
    const d = from[from.length - to.length + i] ?? 1;
    strides[i] = d === 1 ? 0 : s;
    s *= d;
  }
  const c = new Array<number>(to.length).fill(0);
  let cur = 0;
  for (let k = 0; k < n; k++) {
    idx[k] = cur;
    for (let i = to.length - 1; i >= 0; i--) {
      c[i]++;
      cur += strides[i];
      if (c[i] < to[i]) break;
      cur -= strides[i] * to[i];
      c[i] = 0;
    }
  }
  return idx;
}

/** Trailing-dimension broadcast ([..., m] op [m]) is the common case (biases, scales). */
const isTrailing = (small: number[], big: number[]) =>
  small.length <= big.length && small.every((v, i) => v === big[big.length - small.length + i]);

type Bin = (x: number, y: number) => number;

function binary(
  a: Tensor,
  b: Tensor,
  op: string,
  f: Bin,
  dfa: (x: number, y: number, o: number) => number,
  dfb: (x: number, y: number, o: number) => number,
): Tensor {
  const A = a.data;
  const B = b.data;
  if (sameShape(a.shape, b.shape)) {
    const out = new Float64Array(A.length);
    for (let i = 0; i < out.length; i++) out[i] = f(A[i], B[i]);
    return Tensor.make(out, a.shape, op, [a, b], (o) => {
      const g = o.grad!;
      if (a.requiresGrad) {
        const ga = a.ensureGrad();
        for (let i = 0; i < g.length; i++) ga[i] += g[i] * dfa(A[i], B[i], out[i]);
      }
      if (b.requiresGrad) {
        const gb = b.ensureGrad();
        for (let i = 0; i < g.length; i++) gb[i] += g[i] * dfb(A[i], B[i], out[i]);
      }
    });
  }
  if (isTrailing(b.shape, a.shape) && B.length > 0) {
    const m = B.length;
    const out = new Float64Array(A.length);
    for (let i = 0; i < out.length; ) for (let j = 0; j < m; j++, i++) out[i] = f(A[i], B[j]);
    return Tensor.make(out, a.shape, op, [a, b], (o) => {
      const g = o.grad!;
      if (a.requiresGrad) {
        const ga = a.ensureGrad();
        for (let i = 0; i < g.length; ) for (let j = 0; j < m; j++, i++) ga[i] += g[i] * dfa(A[i], B[j], out[i]);
      }
      if (b.requiresGrad) {
        const gb = b.ensureGrad();
        for (let i = 0; i < g.length; ) for (let j = 0; j < m; j++, i++) gb[j] += g[i] * dfb(A[i], B[j], out[i]);
      }
    });
  }
  const shape = broadcastShape(a.shape, b.shape);
  const ia = broadcastIndex(a.shape, shape);
  const ib = broadcastIndex(b.shape, shape);
  const out = new Float64Array(ia.length);
  for (let i = 0; i < out.length; i++) out[i] = f(A[ia[i]], B[ib[i]]);
  return Tensor.make(out, shape, op, [a, b], (o) => {
    const g = o.grad!;
    if (a.requiresGrad) {
      const ga = a.ensureGrad();
      for (let i = 0; i < g.length; i++) ga[ia[i]] += g[i] * dfa(A[ia[i]], B[ib[i]], out[i]);
    }
    if (b.requiresGrad) {
      const gb = b.ensureGrad();
      for (let i = 0; i < g.length; i++) gb[ib[i]] += g[i] * dfb(A[ia[i]], B[ib[i]], out[i]);
    }
  });
}

export const add = (a: Tensor | number, b: Tensor | number) =>
  binary(lift(a), lift(b), 'add', (x, y) => x + y, () => 1, () => 1);
export const sub = (a: Tensor | number, b: Tensor | number) =>
  binary(lift(a), lift(b), 'sub', (x, y) => x - y, () => 1, () => -1);
export const mul = (a: Tensor | number, b: Tensor | number) =>
  binary(lift(a), lift(b), 'mul', (x, y) => x * y, (_, y) => y, (x) => x);
export const div = (a: Tensor | number, b: Tensor | number) =>
  binary(lift(a), lift(b), 'div', (x, y) => x / y, (_, y) => 1 / y, (x, y) => -x / (y * y));

// ---- elementwise unary ---------------------------------------------------

function unary(a: Tensor, op: string, f: (x: number) => number, df: (x: number, y: number) => number): Tensor {
  const A = a.data;
  const out = new Float64Array(A.length);
  for (let i = 0; i < out.length; i++) out[i] = f(A[i]);
  return Tensor.make(out, a.shape, op, [a], (o) => {
    const g = o.grad!;
    const ga = a.ensureGrad();
    for (let i = 0; i < g.length; i++) ga[i] += g[i] * df(A[i], out[i]);
  });
}

const sig = (x: number) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));
const softplusScalar = (x: number) => Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));

export const pow = (a: Tensor, p: number) => unary(a, `pow${p}`, (x) => Math.pow(x, p), (x) => p * Math.pow(x, p - 1));
export const square = (a: Tensor) => unary(a, 'square', (x) => x * x, (x) => 2 * x);
export const exp = (a: Tensor) => unary(a, 'exp', Math.exp, (_, y) => y);
export const log = (a: Tensor) => unary(a, 'log', Math.log, (x) => 1 / x);
export const abs = (a: Tensor) => unary(a, 'abs', Math.abs, (x) => Math.sign(x));
export const sin = (a: Tensor) => unary(a, 'sin', Math.sin, (x) => Math.cos(x));
export const cos = (a: Tensor) => unary(a, 'cos', Math.cos, (x) => -Math.sin(x));
export const tanh = (a: Tensor) => unary(a, 'tanh', Math.tanh, (_, y) => 1 - y * y);
export const sigmoid = (a: Tensor) => unary(a, 'sigmoid', sig, (_, y) => y * (1 - y));
export const relu = (a: Tensor) => unary(a, 'relu', (x) => (x > 0 ? x : 0), (x) => (x > 0 ? 1 : 0));
export const leakyRelu = (a: Tensor, s = 0.01) =>
  unary(a, 'leakyRelu', (x) => (x > 0 ? x : s * x), (x) => (x > 0 ? 1 : s));
export const elu = (a: Tensor) => unary(a, 'elu', (x) => (x > 0 ? x : Math.expm1(x)), (x, y) => (x > 0 ? 1 : y + 1));
export const softplus = (a: Tensor) => unary(a, 'softplus', softplusScalar, (x) => sig(x));
export const clamp = (a: Tensor, lo: number, hi: number) =>
  unary(a, 'clamp', (x) => Math.min(hi, Math.max(lo, x)), (x) => (x >= lo && x <= hi ? 1 : 0));

const INV_SQRT_2PI = 1 / Math.sqrt(2 * Math.PI);
/** Standard normal CDF via erfc (W. J. Cody style rational fit, ~1e-15 relative). */
export function normCdf(x: number): number {
  return 0.5 * erfc(-x / Math.SQRT2);
}
export function erfc(x: number): number {
  // Series for small |x|, continued fraction for large |x|.
  const z = Math.abs(x);
  let r: number;
  if (z < 2.5) {
    let term = z;
    let s = z;
    for (let n = 1; n < 120; n++) {
      term *= (-z * z) / n;
      const d = term / (2 * n + 1);
      s += d;
      if (Math.abs(d) < 1e-17 * Math.abs(s)) break;
    }
    r = 1 - (2 / Math.sqrt(Math.PI)) * s;
  } else {
    let f = 0;
    for (let k = 60; k > 0; k--) f = k / 2 / (z + f);
    r = Math.exp(-z * z) / (Math.sqrt(Math.PI) * (z + f));
  }
  return x >= 0 ? r : 2 - r;
}
export const gelu = (a: Tensor) =>
  unary(a, 'gelu', (x) => x * normCdf(x), (x) => normCdf(x) + x * INV_SQRT_2PI * Math.exp(-0.5 * x * x));
export const silu = (a: Tensor) =>
  unary(a, 'silu', (x) => x * sig(x), (x) => {
    const s = sig(x);
    return s + x * s * (1 - s);
  });

// ---- reductions ----------------------------------------------------------

const normAxis = (axis: number, rank: number) => (axis < 0 ? axis + rank : axis);

export function sum(a: Tensor, axis?: number, keep = false): Tensor {
  const A = a.data;
  if (axis === undefined) {
    let s = 0;
    for (let i = 0; i < A.length; i++) s += A[i];
    return Tensor.make(new Float64Array([s]), [], 'sum', [a], (o) => {
      const g = o.grad![0];
      const ga = a.ensureGrad();
      for (let i = 0; i < ga.length; i++) ga[i] += g;
    });
  }
  const ax = normAxis(axis, a.rank);
  const { outer, n, inner } = splitAxis(a.shape, ax);
  const out = new Float64Array(outer * inner);
  for (let o = 0, k = 0; o < outer; o++)
    for (let j = 0; j < n; j++) for (let i = 0; i < inner; i++, k++) out[o * inner + i] += A[k];
  const shape = keep ? a.shape.map((d, i) => (i === ax ? 1 : d)) : a.shape.filter((_, i) => i !== ax);
  return Tensor.make(out, shape, 'sum', [a], (t) => {
    const g = t.grad!;
    const ga = a.ensureGrad();
    for (let o = 0, k = 0; o < outer; o++)
      for (let j = 0; j < n; j++) for (let i = 0; i < inner; i++, k++) ga[k] += g[o * inner + i];
  });
}

export function mean(a: Tensor, axis?: number, keep = false): Tensor {
  const n = axis === undefined ? a.size : a.shape[normAxis(axis, a.rank)];
  return mul(sum(a, axis, keep), 1 / n);
}

function splitAxis(shape: number[], ax: number) {
  let outer = 1;
  let inner = 1;
  for (let i = 0; i < ax; i++) outer *= shape[i];
  for (let i = ax + 1; i < shape.length; i++) inner *= shape[i];
  return { outer, n: shape[ax], inner };
}

// ---- shape ---------------------------------------------------------------

export function reshape(a: Tensor, shape: number[]): Tensor {
  const s = shape.slice();
  const k = s.indexOf(-1);
  if (k >= 0) s[k] = a.size / s.reduce((p, d, i) => (i === k ? p : p * d), 1);
  return Tensor.make(a.data, s, 'reshape', [a], (o) => {
    const g = o.grad!;
    const ga = a.ensureGrad();
    for (let i = 0; i < g.length; i++) ga[i] += g[i];
  });
}

export function transpose(a: Tensor): Tensor {
  const axes = a.shape.map((_, i) => i);
  const r = a.rank;
  [axes[r - 1], axes[r - 2]] = [axes[r - 2], axes[r - 1]];
  return permute(a, axes);
}

export function permute(a: Tensor, axes: number[]): Tensor {
  const shape = axes.map((x) => a.shape[x]);
  const inStrides = new Array<number>(a.rank);
  for (let i = a.rank - 1, s = 1; i >= 0; i--) {
    inStrides[i] = s;
    s *= a.shape[i];
  }
  const strides = axes.map((x) => inStrides[x]);
  const n = a.size;
  const map = new Int32Array(n);
  const c = new Array<number>(shape.length).fill(0);
  let cur = 0;
  for (let k = 0; k < n; k++) {
    map[k] = cur;
    for (let i = shape.length - 1; i >= 0; i--) {
      c[i]++;
      cur += strides[i];
      if (c[i] < shape[i]) break;
      cur -= strides[i] * shape[i];
      c[i] = 0;
    }
  }
  const out = new Float64Array(n);
  for (let k = 0; k < n; k++) out[k] = a.data[map[k]];
  return Tensor.make(out, shape, 'permute', [a], (o) => {
    const g = o.grad!;
    const ga = a.ensureGrad();
    for (let k = 0; k < n; k++) ga[map[k]] += g[k];
  });
}

export function slice(a: Tensor, axis: number, start: number, end: number): Tensor {
  const ax = normAxis(axis, a.rank);
  const { outer, n, inner } = splitAxis(a.shape, ax);
  const m = end - start;
  const out = new Float64Array(outer * m * inner);
  for (let o = 0; o < outer; o++)
    out.set(a.data.subarray((o * n + start) * inner, (o * n + end) * inner), o * m * inner);
  const shape = a.shape.map((d, i) => (i === ax ? m : d));
  return Tensor.make(out, shape, 'slice', [a], (t) => {
    const g = t.grad!;
    const ga = a.ensureGrad();
    for (let o = 0; o < outer; o++) {
      const src = o * m * inner;
      const dst = (o * n + start) * inner;
      for (let i = 0; i < m * inner; i++) ga[dst + i] += g[src + i];
    }
  });
}

export function concat(ts: Tensor[], axis: number): Tensor {
  const ax = normAxis(axis, ts[0].rank);
  const total = ts.reduce((s, t) => s + t.shape[ax], 0);
  const shape = ts[0].shape.map((d, i) => (i === ax ? total : d));
  const { outer, inner } = splitAxis(shape, ax);
  const out = new Float64Array(sizeOf(shape));
  const offsets: number[] = [];
  let off = 0;
  for (const t of ts) {
    offsets.push(off);
    const w = t.shape[ax] * inner;
    for (let o = 0; o < outer; o++) out.set(t.data.subarray(o * w, (o + 1) * w), o * total * inner + off * inner);
    off += t.shape[ax];
  }
  return Tensor.make(out, shape, 'concat', ts, (r) => {
    const g = r.grad!;
    ts.forEach((t, k) => {
      if (!t.requiresGrad) return;
      const gt = t.ensureGrad();
      const w = t.shape[ax] * inner;
      for (let o = 0; o < outer; o++) {
        const src = o * total * inner + offsets[k] * inner;
        for (let i = 0; i < w; i++) gt[o * w + i] += g[src + i];
      }
    });
  });
}

/** Rows of a [V, D] table selected by integer ids: shape [...idsShape, D]. */
export function gather(table: Tensor, ids: ArrayLike<number>, idsShape: number[]): Tensor {
  const D = table.shape[1];
  const n = ids.length;
  const out = new Float64Array(n * D);
  for (let i = 0; i < n; i++) out.set(table.data.subarray(ids[i] * D, (ids[i] + 1) * D), i * D);
  return Tensor.make(out, [...idsShape, D], 'gather', [table], (o) => {
    const g = o.grad!;
    const gt = table.ensureGrad();
    for (let i = 0; i < n; i++) for (let j = 0, b = ids[i] * D; j < D; j++) gt[b + j] += g[i * D + j];
  });
}

/** Elements where mask is 0 are replaced by `value` and receive no gradient. */
export function maskedFill(a: Tensor, keep: NumArray, value: number): Tensor {
  const n = a.size;
  const m = keep.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = keep[i % m] ? a.data[i] : value;
  return Tensor.make(out, a.shape, 'maskedFill', [a], (o) => {
    const g = o.grad!;
    const ga = a.ensureGrad();
    for (let i = 0; i < n; i++) if (keep[i % m]) ga[i] += g[i];
  });
}

// ---- linear algebra ------------------------------------------------------

/** C += A·B for row-major blocks, i-k-j loop order for cache locality. */
function gemm(
  A: Data, ao: number, B: Data, bo: number, C: Data, co: number,
  n: number, k: number, m: number,
): void {
  for (let i = 0; i < n; i++) {
    const ci = co + i * m;
    for (let p = 0; p < k; p++) {
      const x = A[ao + i * k + p];
      if (x === 0) continue;
      const bp = bo + p * m;
      for (let j = 0; j < m; j++) C[ci + j] += x * B[bp + j];
    }
  }
}

/** Matrix product. Supports [n,k]·[k,m], [...,n,k]·[k,m] and matching batch dims. */
export function matmul(a: Tensor, b: Tensor): Tensor {
  const k = a.shape[a.rank - 1];
  if (k !== b.shape[b.rank - 2]) throw new Error(`matmul: inner dimensions differ, [${a.shape}] · [${b.shape}]`);
  const m = b.shape[b.rank - 1];
  if (b.rank === 2) {
    const n = a.size / k;
    const out = new Float64Array(n * m);
    gemm(a.data, 0, b.data, 0, out, 0, n, k, m);
    return Tensor.make(out, [...a.shape.slice(0, -1), m], 'matmul', [a, b], (o) => {
      gradMatmul(a, 0, b, 0, o.grad!, 0, n, k, m);
    });
  }
  const batch = a.shape.slice(0, -2);
  if (!sameShape(batch, b.shape.slice(0, -2)))
    throw new Error(`matmul: batch dimensions differ, [${a.shape}] · [${b.shape}]`);
  const n = a.shape[a.rank - 2];
  const B = sizeOf(batch);
  const out = new Float64Array(B * n * m);
  for (let i = 0; i < B; i++) gemm(a.data, i * n * k, b.data, i * k * m, out, i * n * m, n, k, m);
  return Tensor.make(out, [...batch, n, m], 'matmul', [a, b], (o) => {
    for (let i = 0; i < B; i++) gradMatmul(a, i * n * k, b, i * k * m, o.grad!, i * n * m, n, k, m);
  });
}

function gradMatmul(
  a: Tensor, ao: number, b: Tensor, bo: number, g: Data, go: number,
  n: number, k: number, m: number,
): void {
  const A = a.data;
  const B = b.data;
  if (a.requiresGrad) {
    const ga = a.ensureGrad();
    for (let i = 0; i < n; i++)
      for (let p = 0; p < k; p++) {
        let s = 0;
        const bp = bo + p * m;
        const gi = go + i * m;
        for (let j = 0; j < m; j++) s += g[gi + j] * B[bp + j];
        ga[ao + i * k + p] += s;
      }
  }
  if (b.requiresGrad) {
    const gb = b.ensureGrad();
    for (let i = 0; i < n; i++) {
      const gi = go + i * m;
      for (let p = 0; p < k; p++) {
        const x = A[ao + i * k + p];
        if (x === 0) continue;
        const bp = bo + p * m;
        for (let j = 0; j < m; j++) gb[bp + j] += x * g[gi + j];
      }
    }
  }
}

// ---- softmax -------------------------------------------------------------

export function softmax(a: Tensor): Tensor {
  const k = a.shape[a.rank - 1];
  const out = new Float64Array(a.size);
  for (let r = 0; r < out.length; r += k) softmaxRow(a.data, r, k, out);
  return Tensor.make(out, a.shape, 'softmax', [a], (o) => {
    const g = o.grad!;
    const ga = a.ensureGrad();
    for (let r = 0; r < out.length; r += k) {
      let dot = 0;
      for (let j = 0; j < k; j++) dot += g[r + j] * out[r + j];
      for (let j = 0; j < k; j++) ga[r + j] += out[r + j] * (g[r + j] - dot);
    }
  });
}

export function softmaxRow(src: ArrayLike<number>, off: number, k: number, dst: Data): void {
  let mx = -Infinity;
  for (let j = 0; j < k; j++) if (src[off + j] > mx) mx = src[off + j];
  let z = 0;
  for (let j = 0; j < k; j++) z += dst[off + j] = Math.exp(src[off + j] - mx);
  for (let j = 0; j < k; j++) dst[off + j] /= z;
}

export function logSoftmax(a: Tensor): Tensor {
  const k = a.shape[a.rank - 1];
  const p = new Float64Array(a.size);
  const out = new Float64Array(a.size);
  for (let r = 0; r < out.length; r += k) {
    let mx = -Infinity;
    for (let j = 0; j < k; j++) if (a.data[r + j] > mx) mx = a.data[r + j];
    let z = 0;
    for (let j = 0; j < k; j++) z += Math.exp(a.data[r + j] - mx);
    const lz = Math.log(z) + mx;
    for (let j = 0; j < k; j++) p[r + j] = Math.exp((out[r + j] = a.data[r + j] - lz));
  }
  return Tensor.make(out, a.shape, 'logSoftmax', [a], (o) => {
    const g = o.grad!;
    const ga = a.ensureGrad();
    for (let r = 0; r < out.length; r += k) {
      let s = 0;
      for (let j = 0; j < k; j++) s += g[r + j];
      for (let j = 0; j < k; j++) ga[r + j] += g[r + j] - p[r + j] * s;
    }
  });
}

// ---- convolution and pooling (NHWC) --------------------------------------

export type Padding = 'same' | 'valid';

/** Output length and leading pad along one spatial axis, TensorFlow convention. */
export function convGeometry(size: number, k: number, stride: number, padding: Padding): { out: number; pad: number } {
  if (padding === 'valid') return { out: Math.floor((size - k) / stride) + 1, pad: 0 };
  const out = Math.ceil(size / stride);
  const total = Math.max((out - 1) * stride + k - size, 0);
  return { out, pad: Math.floor(total / 2) };
}

export function conv2d(x: Tensor, w: Tensor, stride = 1, padding: Padding = 'same'): Tensor {
  const [B, H, W, C] = x.shape;
  const [kh, kw, ci, co] = w.shape;
  if (C !== ci) throw new Error(`conv2d: input has ${C} channels, kernel expects ${ci}`);
  const gh = convGeometry(H, kh, stride, padding);
  const gw = convGeometry(W, kw, stride, padding);
  const oh = gh.out;
  const ow = gw.out;
  const out = new Float64Array(B * oh * ow * co);
  const X = x.data;
  const K = w.data;
  // Visits every (output pixel, kernel cell) pair that lands inside the image.
  const visit = (f: (xi: number, ki: number, oi: number) => void) => {
    for (let b = 0; b < B; b++)
      for (let i = 0; i < oh; i++)
        for (let j = 0; j < ow; j++) {
          const oi = ((b * oh + i) * ow + j) * co;
          const y0 = i * stride - gh.pad;
          const x0 = j * stride - gw.pad;
          for (let u = 0; u < kh; u++) {
            const yy = y0 + u;
            if (yy < 0 || yy >= H) continue;
            for (let v = 0; v < kw; v++) {
              const xx = x0 + v;
              if (xx < 0 || xx >= W) continue;
              f(((b * H + yy) * W + xx) * C, (u * kw + v) * ci * co, oi);
            }
          }
        }
  };
  visit((xi, ki, oi) => {
    for (let c = 0; c < C; c++) {
      const xv = X[xi + c];
      if (xv === 0) continue;
      const kk = ki + c * co;
      for (let d = 0; d < co; d++) out[oi + d] += xv * K[kk + d];
    }
  });
  return Tensor.make(out, [B, oh, ow, co], 'conv2d', [x, w], (o) => {
    const g = o.grad!;
    const gx = x.requiresGrad ? x.ensureGrad() : null;
    const gw_ = w.requiresGrad ? w.ensureGrad() : null;
    visit((xi, ki, oi) => {
      for (let c = 0; c < C; c++) {
        const xv = X[xi + c];
        const kk = ki + c * co;
        let s = 0;
        for (let d = 0; d < co; d++) {
          const gd = g[oi + d];
          s += gd * K[kk + d];
          if (gw_) gw_[kk + d] += gd * xv;
        }
        if (gx) gx[xi + c] += s;
      }
    });
  });
}

export function maxPool2d(x: Tensor, k: number, stride = k, padding: Padding = 'valid'): Tensor {
  const [B, H, W, C] = x.shape;
  const gh = convGeometry(H, k, stride, padding);
  const gw = convGeometry(W, k, stride, padding);
  const shape = [B, gh.out, gw.out, C];
  const out = new Float64Array(sizeOf(shape)).fill(-Infinity);
  const arg = new Int32Array(out.length);
  for (let b = 0; b < B; b++)
    for (let i = 0; i < gh.out; i++)
      for (let j = 0; j < gw.out; j++) {
        const oi = ((b * gh.out + i) * gw.out + j) * C;
        for (let u = 0; u < k; u++) {
          const yy = i * stride - gh.pad + u;
          if (yy < 0 || yy >= H) continue;
          for (let v = 0; v < k; v++) {
            const xx = j * stride - gw.pad + v;
            if (xx < 0 || xx >= W) continue;
            const xi = ((b * H + yy) * W + xx) * C;
            for (let c = 0; c < C; c++)
              if (x.data[xi + c] > out[oi + c]) {
                out[oi + c] = x.data[xi + c];
                arg[oi + c] = xi + c;
              }
          }
        }
      }
  return Tensor.make(out, shape, 'maxPool2d', [x], (o) => {
    const g = o.grad!;
    const gx = x.ensureGrad();
    for (let i = 0; i < g.length; i++) gx[arg[i]] += g[i];
  });
}

export function avgPool2d(x: Tensor, k: number, stride = k, padding: Padding = 'valid'): Tensor {
  const [B, H, W, C] = x.shape;
  const gh = convGeometry(H, k, stride, padding);
  const gw = convGeometry(W, k, stride, padding);
  const shape = [B, gh.out, gw.out, C];
  const out = new Float64Array(sizeOf(shape));
  const visit = (f: (xi: number, oi: number, inv: number) => void) => {
    for (let b = 0; b < B; b++)
      for (let i = 0; i < gh.out; i++)
        for (let j = 0; j < gw.out; j++) {
          const y0 = Math.max(0, i * stride - gh.pad);
          const y1 = Math.min(H, i * stride - gh.pad + k);
          const x0 = Math.max(0, j * stride - gw.pad);
          const x1 = Math.min(W, j * stride - gw.pad + k);
          const inv = 1 / ((y1 - y0) * (x1 - x0));
          const oi = ((b * gh.out + i) * gw.out + j) * C;
          for (let yy = y0; yy < y1; yy++) for (let xx = x0; xx < x1; xx++) f(((b * H + yy) * W + xx) * C, oi, inv);
        }
  };
  visit((xi, oi, inv) => {
    for (let c = 0; c < C; c++) out[oi + c] += x.data[xi + c] * inv;
  });
  return Tensor.make(out, shape, 'avgPool2d', [x], (o) => {
    const g = o.grad!;
    const gx = x.ensureGrad();
    visit((xi, oi, inv) => {
      for (let c = 0; c < C; c++) gx[xi + c] += g[oi + c] * inv;
    });
  });
}

// ---- composites used by layers -------------------------------------------

/** Normalizes over the last axis, then applies scale and shift. */
export function layerNorm(x: Tensor, gamma: Tensor, beta: Tensor, eps = 1e-5): Tensor {
  const D = x.shape[x.rank - 1];
  const n = x.size / D;
  const X = x.data;
  const z = new Float64Array(X.length);
  const inv = new Float64Array(n);
  for (let r = 0; r < n; r++) {
    let m = 0;
    for (let j = 0; j < D; j++) m += X[r * D + j];
    m /= D;
    let v = 0;
    for (let j = 0; j < D; j++) v += (X[r * D + j] - m) ** 2;
    inv[r] = 1 / Math.sqrt(v / D + eps);
    for (let j = 0; j < D; j++) z[r * D + j] = (X[r * D + j] - m) * inv[r];
  }
  const normed = Tensor.make(z, x.shape, 'layerNorm', [x], (o) => {
    const g = o.grad!;
    const gx = x.ensureGrad();
    for (let r = 0; r < n; r++) {
      let gm = 0;
      let gz = 0;
      for (let j = 0; j < D; j++) {
        gm += g[r * D + j];
        gz += g[r * D + j] * z[r * D + j];
      }
      gm /= D;
      gz /= D;
      for (let j = 0; j < D; j++) gx[r * D + j] += inv[r] * (g[r * D + j] - gm - gz * z[r * D + j]);
    }
  });
  return add(mul(normed, gamma), beta);
}

/** Batch statistics over all axes but the last; returns the normalized tensor and the statistics. */
export function batchNormTrain(x: Tensor, eps = 1e-5): { out: Tensor; mean: Data; variance: Data } {
  const D = x.shape[x.rank - 1];
  const n = x.size / D;
  const X = x.data;
  const mu = new Float64Array(D);
  const va = new Float64Array(D);
  for (let i = 0; i < X.length; ) for (let j = 0; j < D; j++, i++) mu[j] += X[i];
  for (let j = 0; j < D; j++) mu[j] /= n;
  for (let i = 0; i < X.length; ) for (let j = 0; j < D; j++, i++) va[j] += (X[i] - mu[j]) ** 2;
  const inv = new Float64Array(D);
  for (let j = 0; j < D; j++) {
    va[j] /= n;
    inv[j] = 1 / Math.sqrt(va[j] + eps);
  }
  const z = new Float64Array(X.length);
  for (let i = 0; i < X.length; ) for (let j = 0; j < D; j++, i++) z[i] = (X[i] - mu[j]) * inv[j];
  const out = Tensor.make(z, x.shape, 'batchNorm', [x], (o) => {
    const g = o.grad!;
    const gx = x.ensureGrad();
    const gm = new Float64Array(D);
    const gz = new Float64Array(D);
    for (let i = 0; i < g.length; )
      for (let j = 0; j < D; j++, i++) {
        gm[j] += g[i];
        gz[j] += g[i] * z[i];
      }
    for (let i = 0; i < g.length; )
      for (let j = 0; j < D; j++, i++) gx[i] += inv[j] * (g[i] - gm[j] / n - (gz[j] / n) * z[i]);
  });
  return { out, mean: mu, variance: va };
}

// ---- losses --------------------------------------------------------------

/** Mean softmax cross-entropy from logits [N, K] and integer targets (−1 is ignored). */
export function softmaxCrossEntropy(logits: Tensor, targets: ArrayLike<number>): Tensor {
  const K = logits.shape[logits.rank - 1];
  const N = logits.size / K;
  const p = new Float64Array(logits.size);
  let loss = 0;
  let count = 0;
  for (let r = 0; r < N; r++) {
    softmaxRow(logits.data, r * K, K, p);
    if (targets[r] < 0) continue;
    count++;
    let mx = -Infinity;
    for (let j = 0; j < K; j++) mx = Math.max(mx, logits.data[r * K + j]);
    let z = 0;
    for (let j = 0; j < K; j++) z += Math.exp(logits.data[r * K + j] - mx);
    loss += Math.log(z) + mx - logits.data[r * K + targets[r]];
  }
  const inv = 1 / Math.max(count, 1);
  return Tensor.make(new Float64Array([loss * inv]), [], 'softmaxCrossEntropy', [logits], (o) => {
    const g = o.grad![0] * inv;
    const gl = logits.ensureGrad();
    for (let r = 0; r < N; r++) {
      if (targets[r] < 0) continue;
      for (let j = 0; j < K; j++) gl[r * K + j] += g * (p[r * K + j] - (j === targets[r] ? 1 : 0));
    }
  });
}

/** Mean binary cross-entropy from logits; targets may be soft. */
export function bceWithLogits(logits: Tensor, targets: ArrayLike<number>): Tensor {
  const n = logits.size;
  let loss = 0;
  for (let i = 0; i < n; i++) loss += softplusScalar(logits.data[i]) - targets[i] * logits.data[i];
  return Tensor.make(new Float64Array([loss / n]), [], 'bceWithLogits', [logits], (o) => {
    const g = o.grad![0] / n;
    const gl = logits.ensureGrad();
    for (let i = 0; i < n; i++) gl[i] += g * (sig(logits.data[i]) - targets[i]);
  });
}

export function mseLoss(pred: Tensor, targets: ArrayLike<number>): Tensor {
  const n = pred.size;
  let s = 0;
  for (let i = 0; i < n; i++) s += (pred.data[i] - targets[i]) ** 2;
  return Tensor.make(new Float64Array([s / n]), [], 'mse', [pred], (o) => {
    const g = (2 * o.grad![0]) / n;
    const gp = pred.ensureGrad();
    for (let i = 0; i < n; i++) gp[i] += g * (pred.data[i] - targets[i]);
  });
}

export function huberLoss(pred: Tensor, targets: ArrayLike<number>, delta = 1): Tensor {
  const n = pred.size;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.abs(pred.data[i] - targets[i]);
    s += e <= delta ? 0.5 * e * e : delta * (e - 0.5 * delta);
  }
  return Tensor.make(new Float64Array([s / n]), [], 'huber', [pred], (o) => {
    const g = o.grad![0] / n;
    const gp = pred.ensureGrad();
    for (let i = 0; i < n; i++) gp[i] += g * Math.max(-delta, Math.min(delta, pred.data[i] - targets[i]));
  });
}

/** Gaussian negative log-likelihood; pred is [N, 2] holding mean and log-variance. */
export function gaussianNLL(pred: Tensor, targets: ArrayLike<number>): Tensor {
  const n = pred.shape[0];
  const P = pred.data;
  const HALF_LOG_2PI = 0.5 * Math.log(2 * Math.PI);
  let s = 0;
  for (let i = 0; i < n; i++) {
    const lv = P[2 * i + 1];
    s += HALF_LOG_2PI + 0.5 * lv + 0.5 * (targets[i] - P[2 * i]) ** 2 * Math.exp(-lv);
  }
  return Tensor.make(new Float64Array([s / n]), [], 'gaussianNLL', [pred], (o) => {
    const g = o.grad![0] / n;
    const gp = pred.ensureGrad();
    for (let i = 0; i < n; i++) {
      const e = P[2 * i] - targets[i];
      const iv = Math.exp(-P[2 * i + 1]);
      gp[2 * i] += g * e * iv;
      gp[2 * i + 1] += g * (0.5 - 0.5 * e * e * iv);
    }
  });
}

/** Central finite-difference gradient of a scalar function with respect to one tensor. */
export function numericalGradient(f: () => number, t: Tensor, h = 1e-5): Float64Array {
  const g = new Float64Array(t.size);
  for (let i = 0; i < t.size; i++) {
    const v = t.data[i];
    t.data[i] = v + h;
    const up = f();
    t.data[i] = v - h;
    const dn = f();
    t.data[i] = v;
    g[i] = (up - dn) / (2 * h);
  }
  return g;
}
