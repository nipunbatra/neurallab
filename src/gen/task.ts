/** One training run of one generative model, measured live. No DOM access: the worker and the tests share it. */
import { RNG } from '../engine/rng';
import type { LoopTask } from '../workers/loop';
import { energyDistance, modeShares, precisionCoverage, selfDistance } from './metrics';
import {
  Autoencoder, Diffusion, FlowMatching, Gan, RealNvp, Vae, defaultSampler, makeModel, type Gen, type GenConfig, type SamplerConfig, type Terms,
} from './models';
import { PLANE, makeTarget, type Target, type TargetKind } from './targets';

export interface GenRun {
  gen: GenConfig;
  target: TargetKind;
  drawn: number[];
  /** Training points. */
  n: number;
  dataSeed: number;
  /** Training stops after this many steps; pressing Train again continues for as many more. */
  budget: number;
}

export interface GenView {
  /** Position between pure noise and data for the time-dependent models, 0 = noise, 1 = data. */
  u: number;
  /** Coupling layers undone in the warped-grid view. */
  layer: number;
  sampler: SamplerConfig;
}
export const defaultView: GenView = { u: 0.6, layer: 8, sampler: { ...defaultSampler } };

/** Arrows as x, y, dx, dy quadruples. */
export type ViewData =
  | { kind: 'ae'; manifold: Float32Array[]; arrows: Float32Array; codes: Float32Array; prior: { mean: number[]; sd: number[] }; error: number }
  | { kind: 'vae'; mean: Float32Array; sd: Float32Array; manifold: Float32Array[]; recon: number; kl: number; active: number[] }
  | { kind: 'gan'; judge: Float32Array; G: number; onReal: number; onFake: number }
  | { kind: 'time'; noised: Float32Array; arrows: Float32Array; level: number; signal: number; noise: number }
  | { kind: 'nvp'; logp: Float32Array; G: number; grid: Float32Array[]; train: number; heldout: number };

export interface Quality { energy: number; precision: number; coverage: number }
export interface GenSnap {
  step: number;
  params: number;
  curve: { step: number[]; terms: Record<string, number[]> };
  quality: { step: number[]; energy: number[]; precision: number[]; coverage: number[] };
  floor: Quality & { hi: number };
  /** Only in full snapshots. */
  heldout?: Float32Array;
  sampleStep: number;
  sample: Float32Array;
  sampleMs: number;
  evaluations: number;
  path: { frames: Float32Array[]; at: number[] } | null;
  modes: { shares: number[]; stray: number } | null;
  view: ViewData;
  trainMs: number;
  diverged: boolean;
}

/** Averages consecutive values into at most `max` points, merging neighbours as the run gets longer. */
class Binned {
  step: number[] = [];
  sum: Record<string, number[]> = {};
  count: number[] = [];
  private width = 5;
  constructor(private max = 240) {}
  add(step: number, v: Terms): void {
    let i = this.count.length - 1;
    if (i < 0 || this.count[i] >= this.width) {
      if (this.count.length >= this.max) this.halve();
      i = this.count.push(0) - 1;
      this.step.push(step);
      for (const k of Object.keys(v)) (this.sum[k] ??= []).push(0);
    }
    this.count[i]++;
    this.step[i] = step;
    for (const k of Object.keys(v)) this.sum[k][i] += v[k];
  }
  private halve(): void {
    const pair = (a: number[], f: (x: number, y: number) => number) => Array.from({ length: Math.ceil(a.length / 2) }, (_, i) => (2 * i + 1 < a.length ? f(a[2 * i], a[2 * i + 1]) : a[2 * i]));
    this.step = pair(this.step, (_, y) => y);
    this.count = pair(this.count, (x, y) => x + y);
    for (const k of Object.keys(this.sum)) this.sum[k] = pair(this.sum[k], (x, y) => x + y);
    this.width *= 2;
  }
  get(): GenSnap['curve'] {
    return { step: this.step.slice(), terms: Object.fromEntries(Object.entries(this.sum).map(([k, a]) => [k, a.map((v, i) => v / this.count[i])])) };
  }
}

export const N_EVAL = 800;
export const N_PATH = 260;
/** Codes drawn per held-out point to estimate the reconstruction term of a variational autoencoder. */
const CODES = 8;
const FIELD = 17;
const { x0, x1, y0, y1 } = PLANE;

/** G×G cell centres, top row first. */
export function lattice(G: number, inset = 0): Float64Array {
  const X = new Float64Array(2 * G * G);
  const w = (x1 - x0) * (1 - 2 * inset);
  for (let r = 0; r < G; r++)
    for (let c = 0; c < G; c++) {
      X[2 * (r * G + c)] = x0 + (x1 - x0) * inset + ((c + 0.5) / G) * w;
      X[2 * (r * G + c) + 1] = y1 - (y1 - y0) * inset - ((r + 0.5) / G) * w;
    }
  return X;
}

/** Lines of a square lattice over [−R, R]², as polylines ready to be pushed through a map. */
function gridLines(R: number, lines: number, res: number): Float64Array[] {
  const out: Float64Array[] = [];
  for (const swap of [0, 1])
    for (let i = 0; i < lines; i++) {
      const a = -R + (2 * R * i) / (lines - 1);
      const p = new Float64Array(2 * res);
      for (let j = 0; j < res; j++) {
        p[2 * j + swap] = a;
        p[2 * j + 1 - swap] = -R + (2 * R * j) / (res - 1);
      }
      out.push(p);
    }
  return out;
}

export class GenTask implements LoopTask {
  readonly model: Gen;
  readonly target: Target;
  readonly train: Float64Array;
  readonly heldout: Float64Array;
  view: GenView;
  private pick: RNG;
  private curve = new Binned();
  private quality: GenSnap['quality'] = { step: [], energy: [], precision: [], coverage: [] };
  private floor: GenSnap['floor'];
  private selfH: number;
  private trainMs = 0;
  private last: { step: number; key: string; at: number; cost: number; x: Float64Array; path: GenSnap['path']; ms: number; evaluations: number; modes: GenSnap['modes'] } | null = null;
  private force = true;
  private diverged = false;
  private fixedNoise: Float64Array;

  constructor(readonly run: GenRun, view: GenView = defaultView) {
    this.view = view;
    this.target = makeTarget(run.target, run.drawn);
    const r = new RNG(run.dataSeed);
    this.train = this.target.sample(run.n, r.fork('train'));
    this.heldout = this.target.sample(N_EVAL, r.fork('held-out'));
    const fresh = r.fork('floor');
    this.pick = new RNG(run.gen.seed).fork('batches');
    this.model = makeModel(run.gen);
    this.selfH = selfDistance(this.heldout);
    this.fixedNoise = Float64Array.from({ length: 2 * N_EVAL }, () => fresh.normal());
    // What the same measurements give for new samples of the true distribution.
    const reps = Array.from({ length: 6 }, () => this.measure(this.target.sample(N_EVAL, fresh)));
    const avg = (k: keyof Quality) => reps.reduce((s, q) => s + q[k], 0) / reps.length;
    this.floor = { energy: avg('energy'), precision: avg('precision'), coverage: avg('coverage'), hi: Math.max(...reps.map((q) => q.energy)) };
  }

  measure(x: Float64Array): Quality {
    return { energy: energyDistance(x, this.heldout, this.selfH), ...precisionCoverage(this.heldout, x) };
  }

  step(): boolean {
    if (this.diverged) return true;
    const B = Math.min(this.run.gen.batch, this.run.n);
    const x = new Float64Array(2 * B);
    for (let i = 0; i < B; i++) {
      const j = this.pick.int(this.run.n);
      x[2 * i] = this.train[2 * j];
      x[2 * i + 1] = this.train[2 * j + 1];
    }
    const t0 = performance.now();
    const terms = this.model.train(x);
    this.trainMs += performance.now() - t0;
    this.curve.add(this.model.step, terms);
    if (Object.values(terms).some((v) => !Number.isFinite(v))) this.diverged = this.force = true;
    const done = this.diverged || this.model.step % this.run.budget === 0;
    if (done) this.force = true;
    return done;
  }

  /** Draws a sample with fixed noise and scores it. During training this is limited to about a fifth of the time. */
  private evaluate(): void {
    const { model } = this;
    const key = JSON.stringify(this.view.sampler);
    const L = this.last;
    if (L && !this.force && L.step === model.step && L.key === key) return;
    if (L && !this.force && L.key === key && performance.now() - L.at < Math.max(300, 4 * L.cost)) return;
    this.force = false;
    const t0 = performance.now();
    if (model instanceof Autoencoder) model.fitPrior(this.train);
    const r = model.sample(N_EVAL, new RNG(this.run.gen.seed + 1000), this.view.sampler, N_PATH);
    const ms = performance.now() - t0;
    const bad = r.x.some((v) => !Number.isFinite(v));
    if (bad) this.diverged = true;
    const q = bad ? { energy: NaN, precision: NaN, coverage: NaN } : this.measure(r.x);
    const Q = this.quality;
    if (Q.step.at(-1) === model.step) for (const a of [Q.step, Q.energy, Q.precision, Q.coverage]) a.pop();
    Q.step.push(model.step);
    Q.energy.push(q.energy);
    Q.precision.push(q.precision);
    Q.coverage.push(q.coverage);
    let path = r.path ?? null;
    if (path && path.frames.length > 61) {
      const keep = Array.from({ length: 61 }, (_, i) => Math.round((i * (path!.frames.length - 1)) / 60));
      path = { frames: keep.map((i) => r.path!.frames[i]), at: keep.map((i) => r.path!.at[i]) };
    }
    const modes = this.target.modes && !bad ? modeShares(r.x, this.target.modes, this.target.modeRadius) : null;
    this.last = { step: model.step, key, at: performance.now(), cost: performance.now() - t0, x: r.x, path, ms, evaluations: r.evaluations, modes };
  }

  private arrows(f: (x: Float64Array) => Float64Array): Float32Array {
    const X = lattice(FIELD, 0.02);
    const V = f(X);
    const out = new Float32Array(X.length * 2);
    for (let i = 0; i < X.length / 2; i++) out.set([X[2 * i], X[2 * i + 1], V[2 * i], V[2 * i + 1]], 4 * i);
    return out;
  }

  private look(): ViewData {
    const m = this.model;
    const H = this.heldout;
    if (m instanceof Autoencoder) {
      const d = m.cfg.latent;
      const z = m.encode(H);
      const R = m.decode(z);
      let error = 0;
      for (let i = 0; i < R.length; i++) error += (R[i] - H[i]) ** 2 / N_EVAL;
      const mean = Array.from({ length: d }, (_, j) => { let s = 0; for (let i = j; i < z.length; i += d) s += z[i]; return s / N_EVAL; });
      const sd = mean.map((q, j) => { let s = 0; for (let i = j; i < z.length; i += d) s += (z[i] - q) ** 2; return Math.sqrt(s / N_EVAL); });
      const lines = d === 1
        ? [m.decode(Float64Array.from({ length: 300 }, (_, i) => mean[0] + sd[0] * (-3 + (6 * i) / 299)))]
        : gridLines(2.4, 13, 60).map((p) => m.decode(p.map((v, i) => mean[i % 2] + sd[i % 2] * v)));
      return { kind: 'ae', manifold: lines.map((l) => Float32Array.from(l)), arrows: this.arrows((X) => m.decode(m.encode(X)).map((v, i) => v - X[i])), codes: Float32Array.from(z), prior: { mean, sd }, error };
    }
    if (m instanceof Vae) {
      const d = m.cfg.latent;
      const q = m.encode(H);
      const { sigmaX } = m.cfg;
      let recon = 0;
      // The expectation over q(z|x), averaged over a few codes per held-out point, and the closed-form KL.
      const r = new RNG('vae codes');
      for (let k = 0; k < CODES; k++) {
        const dec = m.decode(q.mean.map((v, i) => v + q.sd[i] * r.normal()));
        for (let i = 0; i < dec.length; i++) recon += (((dec[i] - H[i]) ** 2) / (2 * sigmaX * sigmaX) + Math.log(sigmaX) + 0.5 * Math.log(2 * Math.PI)) / (N_EVAL * CODES);
      }
      const active = new Array<number>(d).fill(0);
      for (let i = 0; i < q.mean.length; i++) active[i % d] += (0.5 * (q.mean[i] ** 2 + q.sd[i] ** 2 - 1) - Math.log(q.sd[i])) / N_EVAL;
      const lines = d === 1 ? [m.decode(Float64Array.from({ length: 300 }, (_, i) => -2.6 + (5.2 * i) / 299))] : gridLines(2.4, 13, 60).map((p) => m.decode(p));
      return { kind: 'vae', mean: Float32Array.from(q.mean), sd: Float32Array.from(q.sd), manifold: lines.map((l) => Float32Array.from(l)), recon, kl: active.reduce((a, b) => a + b, 0), active };
    }
    if (m instanceof Gan) {
      const G = 48;
      const avg = (v: Float64Array) => v.reduce((a, b) => a + b, 0) / v.length;
      return { kind: 'gan', judge: Float32Array.from(m.judge(lattice(G))), G, onReal: avg(m.judge(H)), onFake: this.last ? avg(m.judge(this.last.x)) : NaN };
    }
    if (m instanceof Diffusion) {
      const t = Math.max(0, Math.min(m.sched.T, Math.round((1 - this.view.u) * m.sched.T)));
      const a = m.sched.alphaBar[t];
      return { kind: 'time', noised: Float32Array.from(m.noised(H, this.fixedNoise, () => t)), arrows: this.arrows((X) => m.score(X, Math.max(1, t))), level: t, signal: Math.sqrt(a), noise: Math.sqrt(1 - a) };
    }
    if (m instanceof FlowMatching) {
      const t = this.view.u;
      return { kind: 'time', noised: Float32Array.from(m.noised(H, this.fixedNoise, () => t)), arrows: this.arrows((X) => m.velocity(X, t)), level: t, signal: t, noise: 1 - t };
    }
    const f = m as RealNvp;
    const G = 64;
    const nll = (x: Float64Array) => -f.logProb(x).reduce((a, b) => a + b, 0) / (x.length / 2);
    const k = Math.max(0, Math.min(f.nets.length, this.view.layer));
    return {
      kind: 'nvp', logp: Float32Array.from(f.logProb(lattice(G))), G, grid: gridLines(2.4, 13, 360).map((p) => Float32Array.from(f.inverse(p, k))),
      train: nll(this.train.subarray(0, 2 * Math.min(this.run.n, N_EVAL))), heldout: nll(H),
    };
  }

  snapshot(full: boolean): GenSnap {
    this.evaluate();
    const L = this.last!;
    const Q = this.quality;
    return {
      step: this.model.step, params: this.model.params, curve: this.curve.get(),
      quality: { step: Q.step.slice(), energy: Q.energy.slice(), precision: Q.precision.slice(), coverage: Q.coverage.slice() }, floor: this.floor,
      ...(full ? { heldout: Float32Array.from(this.heldout) } : {}),
      sampleStep: L.step, sample: Float32Array.from(L.x), sampleMs: L.ms, evaluations: L.evaluations, path: L.path, modes: L.modes,
      view: this.look(), trainMs: this.trainMs, diverged: this.diverged,
    };
  }

  call(name: string, args: unknown[]): unknown {
    if (name === 'view') this.view = args[0] as GenView;
    if (name === 'settle') this.force = true;
    return undefined;
  }
}
