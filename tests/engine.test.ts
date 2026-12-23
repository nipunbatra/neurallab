import { describe, expect, it } from 'vitest';
import { RNG } from '../src/engine/rng';
import * as t from '../src/engine/tensor';
import { Tensor } from '../src/engine/tensor';
import { applyActivation } from '../src/nn/model';
import { lossTensor, type LossKind } from '../src/nn/trainer';
import { T, close, fixture, maxError } from './helpers';

const rng = new RNG(3);
const rand = (shape: number[], grad = true) => new Tensor(Float64Array.from({ length: t.sizeOf(shape) }, () => rng.normal()), shape, grad);

/** Analytical gradient of Σ c·f(x) against central differences, for every input. */
function gradcheck(f: (...x: Tensor[]) => Tensor, inputs: Tensor[], tol = 1e-6) {
  const probe = f(...inputs);
  const c = Float64Array.from({ length: probe.size }, () => rng.normal());
  const scalar = () => t.sum(t.mul(f(...inputs), new Tensor(c, probe.shape)));
  inputs.forEach((x) => (x.grad = null));
  scalar().backward();
  for (const x of inputs) {
    const num = t.numericalGradient(() => t.noGrad(() => scalar().item()), x);
    expect(maxError(x.grad!, num)).toBeLessThan(tol);
  }
}

describe('gradients against finite differences', () => {
  const cases: [string, () => void][] = [
    ['add, broadcast', () => gradcheck((a, b) => t.add(a, b), [rand([3, 4]), rand([4])])],
    ['mul, broadcast both ways', () => gradcheck((a, b) => t.mul(a, b), [rand([3, 1, 4]), rand([2, 1])])],
    ['sub', () => gradcheck((a, b) => t.sub(a, b), [rand([2, 3]), rand([2, 3])])],
    ['div', () => gradcheck((a, b) => t.div(a, t.add(t.square(b), 1)), [rand([2, 3]), rand([3])])],
    ['matmul 2-D', () => gradcheck(t.matmul, [rand([3, 4]), rand([4, 2])])],
    ['matmul batched × matrix', () => gradcheck(t.matmul, [rand([2, 3, 4]), rand([4, 2])])],
    ['matmul batched × batched', () => gradcheck(t.matmul, [rand([2, 2, 3, 4]), rand([2, 2, 4, 3])])],
    ['sum over an axis', () => gradcheck((a) => t.sum(a, 1), [rand([2, 3, 4])])],
    ['mean, keepdim', () => gradcheck((a) => t.mean(a, 0, true), [rand([3, 4])])],
    ['permute', () => gradcheck((a) => t.permute(a, [2, 0, 1]), [rand([2, 3, 4])])],
    ['slice', () => gradcheck((a) => t.slice(a, 1, 1, 3), [rand([2, 4, 2])])],
    ['concat', () => gradcheck((a, b) => t.concat([a, b], 1), [rand([2, 3, 2]), rand([2, 1, 2])])],
    ['gather with repeats', () => gradcheck((a) => t.gather(a, [2, 0, 2, 1], [2, 2]), [rand([3, 4])])],
    ['softmax', () => gradcheck(t.softmax, [rand([3, 5])])],
    ['logSoftmax', () => gradcheck(t.logSoftmax, [rand([3, 5])])],
    ['maskedFill', () => gradcheck((a) => t.maskedFill(a, [1, 0, 1, 1], -5), [rand([2, 4])])],
    ['conv2d, stride 2, same', () => gradcheck((x, w) => t.conv2d(x, w, 2, 'same'), [rand([2, 5, 5, 2]), rand([3, 3, 2, 3])])],
    ['maxPool2d', () => gradcheck((x) => t.maxPool2d(x, 2), [rand([1, 4, 4, 2])])],
    ['avgPool2d, same', () => gradcheck((x) => t.avgPool2d(x, 3, 2, 'same'), [rand([1, 5, 5, 2])])],
    ['layerNorm', () => gradcheck((x, g, b) => t.layerNorm(x, g, b), [rand([3, 5]), rand([5]), rand([5])])],
    ['batchNorm', () => gradcheck((x) => t.batchNormTrain(x).out, [rand([6, 3])])],
    ['exp, log, sqrt, abs', () => gradcheck((x) => t.add(t.log(t.add(t.exp(x), 1)), t.pow(t.add(t.abs(x), 0.5), 0.5)), [rand([7])])],
  ];
  it.each(cases)('%s', (_, run) => run());

  it('accumulates when a tensor is used more than once', () => {
    const x = new Tensor([3], [], true);
    x.mul(x).add(x).backward();
    expect(x.grad![0]).toBe(7);
  });
  it('handles graphs deeper than the call stack', () => {
    const x = new Tensor([1], [], true);
    let y: Tensor = x;
    for (let i = 0; i < 20000; i++) y = y.add(0);
    y.backward();
    expect(x.grad![0]).toBe(1);
  });
});

describe('against PyTorch', () => {
  it('activations and their derivatives', () => {
    const f = fixture('activations');
    for (const k of Object.keys(f.f)) {
      const x = T(f.x, true);
      const y = applyActivation(x, k as never);
      y.sum().backward();
      close(y.data, f.f[k].y.data, 1e-12);
      close(x.grad!, f.f[k].g.data, 1e-12);
    }
  });
  it('loss functions and their gradients', () => {
    const f = fixture('losses');
    for (const k of Object.keys(f)) {
      const x = T(f[k].x, true);
      const l = lossTensor(k as LossKind, x, f[k].y);
      l.backward();
      close([l.item()], [f[k].loss], 1e-12);
      close(x.grad!, f[k].g.data, 1e-12);
    }
  });
  it('convolution: five geometries, outputs and both gradients', () => {
    for (const c of fixture('conv').conv) {
      const x = T(c.x, true);
      const w = T(c.w, true);
      const y = t.conv2d(x, w, c.s, c.pad);
      expect(y.shape).toEqual(c.y.shape);
      y.square().sum().backward();
      close(y.data, c.y.data);
      close(x.grad!, c.gx.data);
      close(w.grad!, c.gw.data);
    }
  });
  it('max and average pooling', () => {
    const p = fixture('conv').pool;
    let x = T(p.x, true);
    let y = t.maxPool2d(x, 2);
    y.square().sum().backward();
    close(y.data, p.max.data);
    close(x.grad!, p.gmax.data);
    x = T(p.x, true);
    y = t.avgPool2d(x, 3, 1);
    y.square().sum().backward();
    close(y.data, p.avg.data);
    close(x.grad!, p.gavg.data);
  });
  it('layer and batch normalization', () => {
    const { ln, bn } = fixture('norm');
    const x = T(ln.x, true);
    const g = T(ln.g, true);
    const b = T(ln.b, true);
    const y = t.layerNorm(x, g, b);
    y.pow(3).sum().backward();
    close(y.data, ln.y.data);
    close(x.grad!, ln.gx.data, 1e-8);
    close(g.grad!, ln.gg.data, 1e-8);
    const xb = T(bn.x, true);
    const gb = T(bn.g, true);
    const r = t.batchNormTrain(xb);
    const yb = r.out.mul(gb).add(T(bn.b));
    yb.pow(3).sum().backward();
    close(yb.data, bn.y.data);
    close(xb.grad!, bn.gx.data, 1e-8);
    close(gb.grad!, bn.gg.data, 1e-8);
  });
});

describe('random numbers', () => {
  it('repeats exactly for the same seed and differs for another', () => {
    const a = Array.from({ length: 5 }, ((r) => () => r.next())(new RNG(42)));
    expect(Array.from({ length: 5 }, ((r) => () => r.next())(new RNG(42)))).toEqual(a);
    expect(Array.from({ length: 5 }, ((r) => () => r.next())(new RNG(43)))).not.toEqual(a);
  });
  it('resumes from a saved state, spare normal included', () => {
    const r = new RNG(1);
    r.normal();
    const s = r.getState();
    const a = [r.normal(), r.normal(), r.next()];
    r.setState(JSON.parse(JSON.stringify(s)));
    expect([r.normal(), r.normal(), r.next()]).toEqual(a);
  });
  it('has the right moments', () => {
    const r = new RNG(9);
    const n = 200000;
    let m = 0, v = 0, u = 0;
    for (let i = 0; i < n; i++) {
      const z = r.normal();
      m += z / n;
      v += (z * z) / n;
      u += r.next() / n;
    }
    expect(Math.abs(m)).toBeLessThan(0.01);
    expect(Math.abs(v - 1)).toBeLessThan(0.02);
    expect(Math.abs(u - 0.5)).toBeLessThan(0.005);
  });
});
