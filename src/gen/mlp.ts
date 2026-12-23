/** A small multilayer perceptron: a differentiable pass for training and a plain-array pass for fast sampling. */
import { RNG } from '../engine/rng';
import { Tensor } from '../engine/tensor';
import { applyActivation } from '../nn/model';

export type Act = 'silu' | 'tanh' | 'leakyRelu';

const raw: Record<Act, (x: number) => number> = {
  silu: (x) => (x >= 0 ? x / (1 + Math.exp(-x)) : (x * Math.exp(x)) / (1 + Math.exp(x))),
  tanh: Math.tanh,
  leakyRelu: (x) => (x > 0 ? x : 0.2 * x),
};

export class Mlp {
  W: Tensor[] = [];
  b: Tensor[] = [];
  /** Exponential moving averages of the weights, when enabled. */
  avgW: Float64Array[] | null = null;
  avgB: Float64Array[] | null = null;
  private updates = 0;

  constructor(readonly name: string, readonly sizes: number[], readonly act: Act, rng: RNG, lastScale = 1) {
    for (let l = 0; l + 1 < sizes.length; l++) {
      const [i, o] = [sizes[l], sizes[l + 1]];
      const last = l + 2 === sizes.length;
      // He-style gain for the rectifier-like units, Glorot for tanh and the output layer.
      const sd = Math.sqrt((act === 'tanh' || last ? 2 / (i + o) : 2 / i)) * (last ? lastScale : 1);
      this.W.push(new Tensor(Float64Array.from({ length: i * o }, () => rng.normal(0, sd)), [i, o], true));
      this.b.push(new Tensor(new Float64Array(o), [o], true));
    }
  }

  get count(): number {
    return this.params().reduce((s, p) => s + p.tensor.size, 0);
  }
  params(): { key: string; tensor: Tensor; decay: boolean }[] {
    return this.W.flatMap((w, l) => [
      { key: `${this.name}.${l}.W`, tensor: w, decay: true }, { key: `${this.name}.${l}.b`, tensor: this.b[l], decay: false },
    ]);
  }

  private activate(z: Tensor): Tensor {
    // The engine's leaky slope is 0.01; adversarial nets conventionally use 0.2.
    if (this.act === 'leakyRelu') return z.relu().mul(0.8).add(z.mul(0.2));
    return applyActivation(z, this.act);
  }

  forward(x: Tensor): Tensor {
    const L = this.W.length;
    for (let l = 0; l < L; l++) {
      x = x.matmul(this.W[l]).add(this.b[l]);
      if (l < L - 1) x = this.activate(x);
    }
    return x;
  }

  /**
   * Output together with its derivative along each input direction, both still differentiable
   * in the weights. Only for the leaky rectifier, whose slope is piecewise constant.
   */
  forwardWithInputGrad(x: Tensor): { out: Tensor; tangents: Tensor[] } {
    if (this.act !== 'leakyRelu') throw new Error('Input gradients are implemented for leaky ReLU networks only');
    const [n, d] = x.shape;
    let ts = Array.from({ length: d }, (_, j) => {
      const e = new Float64Array(n * d);
      for (let i = 0; i < n; i++) e[i * d + j] = 1;
      return new Tensor(e, [n, d]);
    });
    const L = this.W.length;
    for (let l = 0; l < L; l++) {
      x = x.matmul(this.W[l]).add(this.b[l]);
      ts = ts.map((t) => t.matmul(this.W[l]));
      if (l < L - 1) {
        const slope = new Tensor(x.data.map((v) => (v > 0 ? 1 : 0.2)), x.shape);
        x = this.activate(x);
        ts = ts.map((t) => t.mul(slope));
      }
    }
    return { out: x, tangents: ts };
  }

  /** Folds the current weights into the running average used for sampling. */
  updateAverage(decay: number): void {
    if (!this.avgW) {
      this.avgW = this.W.map((w) => w.data.slice());
      this.avgB = this.b.map((w) => w.data.slice());
    }
    this.updates++;
    const k = Math.min(decay, (1 + this.updates) / (10 + this.updates));
    const mix = (a: Float64Array, w: Float64Array) => { for (let i = 0; i < a.length; i++) a[i] = k * a[i] + (1 - k) * w[i]; };
    this.W.forEach((w, l) => mix(this.avgW![l], w.data));
    this.b.forEach((w, l) => mix(this.avgB![l], w.data));
  }

  /** Forward pass on plain arrays, no graph. Uses the averaged weights when they exist. `each` sees every layer's output. */
  run(X: Float64Array, averaged = true, each?: (layer: number, H: Float64Array) => void): Float64Array {
    const f = raw[this.act];
    const L = this.W.length;
    let H = X;
    const n = X.length / this.sizes[0];
    for (let l = 0; l < L; l++) {
      const W = averaged && this.avgW ? this.avgW[l] : this.W[l].data;
      const b = averaged && this.avgB ? this.avgB[l] : this.b[l].data;
      const I = this.sizes[l];
      const O = this.sizes[l + 1];
      const Z = new Float64Array(n * O);
      for (let r = 0; r < n; r++) {
        const zo = r * O;
        for (let o = 0; o < O; o++) Z[zo + o] = b[o];
        for (let i = 0; i < I; i++) {
          const h = H[r * I + i];
          if (h === 0) continue;
          const wo = i * O;
          for (let o = 0; o < O; o++) Z[zo + o] += h * W[wo + o];
        }
        if (l < L - 1) for (let o = zo; o < zo + O; o++) Z[o] = f(Z[o]);
      }
      H = Z;
      each?.(l, H);
    }
    return H;
  }
}
