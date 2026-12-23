import { describe, expect, it } from 'vitest';
import { RNG } from '../src/engine/rng';
import { Tensor, numericalGradient } from '../src/engine/tensor';
import { energyDistance, modeShares, precisionCoverage } from '../src/gen/metrics';
import {
  Autoencoder, Diffusion, FlowMatching, Gan, RealNvp, Vae, defaultGen, defaultSampler, gaussianKL, makeModel, noiseSchedule, posteriorMean, type ModelKind,
} from '../src/gen/models';
import { Mlp } from '../src/gen/mlp';
import { TARGETS, makeTarget } from '../src/gen/targets';
import { GenTask, defaultView } from '../src/gen/task';
import { close } from './helpers';

const small = { ...defaultGen, width: 6, depth: 2, couplings: 3, T: 20, batch: 8 };
const batch = (n: number, seed = 1) => makeTarget('moons').sample(n, new RNG(seed));

/** Compares backpropagated and central-difference gradients on every parameter. */
function gradcheck(nets: Mlp[], loss: () => Tensor, tol = 1e-6) {
  const ps = nets.flatMap((n) => n.params());
  for (const p of ps) p.tensor.grad = null;
  loss().backward();
  for (const p of ps) {
    const g = p.tensor.grad ?? new Float64Array(p.tensor.size);
    close(g, numericalGradient(() => loss().item(), p.tensor), tol);
  }
}

describe('losses match finite differences', () => {
  const x = batch(8);
  for (const kind of ['ae', 'vae', 'diffusion', 'flow', 'nvp'] as ModelKind[])
    it(kind, () => {
      const m = makeModel({ ...small, model: kind, sigmaX: 0.5 });
      gradcheck(m.nets, () => m.loss(x, new RNG(3)).total);
    });
  it('GAN discriminator, including the R1 penalty', () => {
    const m = new Gan({ ...small, model: 'gan', r1: 2 });
    gradcheck([m.nets[1]], () => m.lossD(x, new RNG(3)).total, 1e-5);
  });
  it('GAN generator', () => {
    const m = new Gan({ ...small, model: 'gan' });
    gradcheck([m.nets[0]], () => m.loss(x, new RNG(3)).total, 1e-5);
  });
  it('R1 measures the true input gradient of the discriminator', () => {
    const m = new Gan({ ...small, model: 'gan' });
    const { tangents } = m.nets[1].forwardWithInputGrad(new Tensor(x, [8, 2]));
    const X = new Tensor(x.slice(), [8, 2]);
    const g = numericalGradient(() => m.nets[1].forward(X).sum().item(), X);
    close(Array.from(g), Array.from({ length: 16 }, (_, i) => tangents[i % 2].data[i >> 1]), 1e-7);
  });
});

it('the plain-array pass equals the differentiable pass', () => {
  for (const act of ['silu', 'tanh', 'leakyRelu'] as const) {
    const n = new Mlp('n', [2, 7, 5, 3], act, new RNG(2));
    const x = batch(9);
    close(n.run(x), n.forward(new Tensor(x, [9, 2])).data, 1e-12);
  }
});

describe('normalizing flow', () => {
  const m = new RealNvp({ ...small, model: 'nvp', couplings: 5 });
  // Move away from the near-identity initialization first.
  for (let i = 0; i < 60; i++) m.train(batch(32, i + 1));
  const x = batch(6, 99);
  const map = (p: Float64Array) => m.forward(new Tensor(p, [p.length / 2, 2])).z.data;
  it('log-determinant equals the numeric Jacobian', () => {
    const ld = m.forward(new Tensor(x, [6, 2])).logdet.data;
    const h = 1e-6;
    for (let i = 0; i < 6; i++) {
      const p = x.slice(2 * i, 2 * i + 2);
      const col = [0, 1].map((j) => {
        const a = p.slice(), b = p.slice();
        a[j] += h; b[j] -= h;
        const u = map(a), v = map(b);
        return [(u[0] - v[0]) / (2 * h), (u[1] - v[1]) / (2 * h)];
      });
      expect(Math.log(Math.abs(col[0][0] * col[1][1] - col[1][0] * col[0][1]))).toBeCloseTo(ld[i], 6);
    }
  });
  it('inverts exactly', () => {
    for (const n of m.nets) n.avgW = n.avgB = null; // compare the same weights both ways
    close(m.inverse(map(x)), x, 1e-9);
  });
  it('is a normalized density', () => {
    const G = 260, R = 6;
    const p = new Float64Array(2 * G * G);
    for (let a = 0; a < G; a++) for (let b = 0; b < G; b++) { p[2 * (a * G + b)] = -R + (2 * R * (a + 0.5)) / G; p[2 * (a * G + b) + 1] = -R + (2 * R * (b + 0.5)) / G; }
    const total = m.logProb(p).reduce((s, v) => s + Math.exp(v), 0) * ((2 * R) / G) ** 2;
    expect(total).toBeCloseTo(1, 2);
  });
  it('the training loss is the mean of logProb', () => {
    const nll = -m.logProb(x, false).reduce((a, b) => a + b, 0) / 6;
    expect(m.loss(x).total.item()).toBeCloseTo(nll, 10);
  });
});

describe('diffusion formulas', () => {
  for (const kind of ['linear', 'cosine'] as const)
    it(`${kind}: marginals and posterior`, () => {
      const s = noiseSchedule(50, kind);
      let mean = 1;
      let variance = 0;
      for (let t = 1; t <= 50; t++) {
        // Posterior by completing the square on q(x_t | x_{t-1}) q(x_{t-1} | x_0).
        if (t > 1) {
          const v0 = 1 - s.alphaBar[t - 1];
          const prec = s.alpha[t] / s.beta[t] + 1 / v0;
          expect(s.posteriorVar[t]).toBeCloseTo(1 / prec, 12);
          const [c0, ct] = posteriorMean(s, t);
          expect(c0).toBeCloseTo(Math.sqrt(s.alphaBar[t - 1]) / v0 / prec, 12);
          expect(ct).toBeCloseTo(Math.sqrt(s.alpha[t]) / s.beta[t] / prec, 12);
        }
        // The closed-form marginal equals t applications of the one-step kernel.
        mean *= Math.sqrt(s.alpha[t]);
        variance = s.alpha[t] * variance + s.beta[t];
        expect(mean).toBeCloseTo(Math.sqrt(s.alphaBar[t]), 12);
        expect(variance).toBeCloseTo(1 - s.alphaBar[t], 12);
      }
      expect(s.alphaBar[50]).toBeLessThan(0.01);
    });
  it('DDIM and DDPM recover a point mass when the noise prediction is exact', () => {
    const m = new Diffusion({ ...small, model: 'diffusion' });
    const target = [0.7, -0.4];
    m.predict = (x, t) => x.map((v, i) => (v - Math.sqrt(m.sched.alphaBar[t]) * target[i % 2]) / Math.sqrt(1 - m.sched.alphaBar[t]));
    for (const diffusion of ['ddpm', 'ddim'] as const) {
      const { x } = m.sample(20, new RNG(1), { ...defaultSampler, diffusion, steps: 5 });
      close(x, Array.from({ length: 40 }, (_, i) => target[i % 2]), 1e-9);
    }
  });
  it('flow matching integrates a known field', () => {
    const m = new FlowMatching({ ...small, model: 'flow' });
    m.velocity = (x) => x.slice(); // dx/dt = x, so x(1) = e · x(0)
    const a = m.sample(5, new RNG(1), { ...defaultSampler, ode: 'heun', steps: 200 }).x;
    const z = Float64Array.from({ length: 10 }, ((r) => () => r.normal())(new RNG(1)));
    close(a, z.map((v) => v * Math.E), 1e-4);
  });
});

it('the Gaussian KL matches a Monte Carlo estimate', () => {
  const mu = [0.8, -0.3];
  const lv = [-0.7, 0.4];
  const exact = gaussianKL(new Tensor(mu, [1, 2]), new Tensor(lv, [1, 2])).item();
  const r = new RNG(5);
  let s = 0;
  const N = 200000;
  for (let i = 0; i < N; i++)
    for (let j = 0; j < 2; j++) {
      const e = r.normal();
      const z = mu[j] + Math.exp(lv[j] / 2) * e;
      s += (-0.5 * (lv[j] + e * e) + 0.5 * z * z) / N;
    }
  expect(Math.abs(s - exact)).toBeLessThan(0.01);
});

describe('two-sample metrics', () => {
  const t = makeTarget('ring');
  const a = t.sample(600, new RNG(1));
  const b = t.sample(600, new RNG(2));
  const noise = Float64Array.from({ length: 1200 }, ((r) => () => r.normal())(new RNG(3)));
  it('energy distance is zero on identical samples, small on fresh ones and large on others', () => {
    expect(energyDistance(a, a)).toBeCloseTo(0, 12);
    const floor = energyDistance(a, b);
    expect(floor).toBeGreaterThan(0);
    expect(floor).toBeLessThan(0.02);
    expect(energyDistance(noise, b)).toBeGreaterThan(5 * floor);
  });
  it('energy distance equals the closed form for two points', () => {
    expect(energyDistance([0, 0], [3, 4])).toBeCloseTo(10, 12);
  });
  it('coverage falls when a mode is missing and precision stays high', () => {
    const real = a;
    const partial = Float64Array.from(Array.from({ length: 600 }, (_, i) => i).filter((i) => b[2 * i] > 0).flatMap((i) => [b[2 * i], b[2 * i + 1]]));
    const all = precisionCoverage(real, b);
    const half = precisionCoverage(real, partial);
    expect(all.precision).toBeGreaterThan(0.95);
    expect(all.coverage).toBeGreaterThan(0.9);
    expect(half.precision).toBeGreaterThan(0.95);
    expect(half.coverage).toBeLessThan(0.6);
    expect(precisionCoverage(real, noise).precision).toBeLessThan(0.5);
  });
  it('mode shares add up', () => {
    const m = modeShares(b, t.modes!, t.modeRadius);
    expect(m.shares.reduce((x, y) => x + y, 0) + m.stray).toBeCloseTo(1, 9);
    expect(m.stray).toBeLessThan(0.02);
    expect(Math.min(...m.shares)).toBeGreaterThan(0.05);
  });
});

it('targets are centred, scaled and seeded', () => {
  for (const { kind } of TARGETS.filter((q) => q.kind !== 'drawn')) {
    const x = makeTarget(kind).sample(8000, new RNG(4));
    let m = 0, v = 0;
    for (const q of x) { m += q / x.length; v += (q * q) / x.length; }
    expect(Math.abs(m)).toBeLessThan(0.05);
    expect(Math.abs(v - 1)).toBeLessThan(0.05);
    close(x, makeTarget(kind).sample(8000, new RNG(4)), 1e-15);
  }
});

describe('short training lowers the energy distance', () => {
  // The autoencoder is excluded: it defines no distribution, which is what the lab shows.
  const goal: Record<string, number> = { vae: 0.5, gan: 0.6, diffusion: 0.4, flow: 0.4, nvp: 0.4 };
  for (const model of Object.keys(goal) as ModelKind[])
    it(model, () => {
      const t = new GenTask({ gen: { ...defaultGen, model, width: model === 'nvp' ? 24 : 40, depth: 2, T: 40, lr: 0.004, batch: 64 }, target: 'moons', drawn: [], n: 1000, dataSeed: 3, budget: 500 }, defaultView);
      const before = t.snapshot(true).quality.energy[0];
      while (!t.step());
      const s = t.snapshot(false);
      expect(s.step).toBe(500);
      expect(s.quality.energy.at(-1)! / before).toBeLessThan(goal[model]);
      expect(s.quality.energy.at(-1)!).toBeGreaterThan(0);
    });
});

it('the reconstruction term on the page is the expectation that training minimizes', () => {
  const t = new GenTask({ gen: { ...defaultGen, model: 'vae', width: 40, depth: 2, lr: 0.004, batch: 64 }, target: 'moons', drawn: [], n: 1000, dataSeed: 3, budget: 400 }, defaultView);
  while (!t.step());
  const v = t.snapshot(false).view as { kind: 'vae'; recon: number; kl: number };
  const m = (t as unknown as { model: Vae }).model;
  const draws = Array.from({ length: 200 }, (_, i) => m.loss(t.heldout, new RNG(i)).terms);
  const mean = (k: 'Reconstruction term' | 'KL term') => draws.reduce((s, d) => s + d[k], 0) / draws.length;
  expect(Math.abs(v.recon - mean('Reconstruction term'))).toBeLessThan(0.05);
  expect(v.kl).toBeCloseTo(mean('KL term'), 8);
});

it('a one-dimensional code cannot reconstruct the plane, a two-dimensional one can', () => {
  const err = (latent: 1 | 2) => {
    const m = new Autoencoder({ ...defaultGen, model: 'ae', latent, width: 32 });
    for (let i = 0; i < 400; i++) m.train(batch(64, i));
    return m.loss(batch(500, 9999)).total.item();
  };
  expect(err(1)).toBeGreaterThan(5 * err(2));
});

it('the same configuration gives bit-identical samples', () => {
  const go = () => {
    const t = new GenTask({ gen: { ...small, model: 'diffusion' }, target: 'ring', drawn: [], n: 200, dataSeed: 1, budget: 20 }, defaultView);
    while (!t.step());
    return t.snapshot(false).sample;
  };
  expect(Array.from(go())).toEqual(Array.from(go()));
});

it('the VAE reports encoder and decoder terms on held-out data', () => {
  const m = new Vae({ ...small, model: 'vae' });
  const { mean, sd } = m.encode(batch(5));
  expect(mean.length).toBe(10);
  expect(Math.min(...sd)).toBeGreaterThan(0);
});
