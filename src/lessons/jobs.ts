/** Experiments that only the guided lessons need. They run in pool workers like every other job. */
import { Trainer, defaultTrain, lossValue } from '../nn/trainer';
import { rowAccuracy } from '../architecture/score';
import { LENGTH, letterData } from '../architecture/tasks';
import { RNG } from '../engine/rng';
import { energyDistance } from '../gen/metrics';
import { defaultGen, defaultSampler, makeModel } from '../gen/models';
import { makeTarget, type TargetKind } from '../gen/targets';
import type { GraphSpec } from '../nn/layers';
import { Model, type ModelState } from '../nn/model';
import { Session, type LabConfig } from '../nn/session';

type Tick = (done: number) => void;

// ---- batch size -------------------------------------------------------------

export interface NoiseInput { config: LabConfig; warmup: number; sizes: number[]; draws: number }
export interface NoiseOutput {
  n: number;
  /** Mean of ‖g_B − g‖ / ‖g‖ over random batches of each size, at fixed weights. */
  error: number[];
  /** Share of batches whose gradient points less than 90° from the full gradient. */
  downhill: number[];
  /** What sampling theory predicts for `error`: s·√((1 − B/N)/B), with s the spread of single-example gradients. */
  theory: number[];
}

const flatGrad = (t: Trainer): Float64Array => {
  const parts = [...t.model.params.values()].map((p) => p.tensor.grad!);
  const out = new Float64Array(parts.reduce((s, g) => s + g.length, 0));
  let o = 0;
  for (const g of parts) { out.set(g, o); o += g.length; }
  return out;
};

export function gradientNoise(q: NoiseInput, tick?: Tick): NoiseOutput {
  const s = new Session(q.config);
  for (let i = 0; i < q.warmup; i++) s.stepEpoch();
  const t = s.trainer;
  const n = t.data.n;
  const all = Int32Array.from({ length: n }, (_, i) => i);
  t.computeGradients(all, false);
  const g = flatGrad(t);
  const size = Math.hypot(...g);
  // Spread of single-example gradients, measured directly.
  let spread = 0;
  for (let i = 0; i < n; i++) {
    t.computeGradients(Int32Array.of(i), false);
    const h = flatGrad(t);
    for (let k = 0; k < h.length; k++) spread += (h[k] - g[k]) ** 2;
  }
  const sigma = Math.sqrt(spread / (n - 1));
  const rng = new RNG(q.config.seed).fork('batches');
  const out: NoiseOutput = { n, error: [], downhill: [], theory: [] };
  q.sizes.forEach((raw, j) => {
    const B = Math.min(raw, n);
    let err = 0;
    let ok = 0;
    for (let d = 0; d < q.draws; d++) {
      t.computeGradients(rng.permutation(n).slice(0, B), false);
      const h = flatGrad(t);
      let e = 0;
      let dot = 0;
      for (let k = 0; k < h.length; k++) { e += (h[k] - g[k]) ** 2; dot += h[k] * g[k]; }
      err += e;
      if (dot > 0) ok++;
    }
    out.error.push(Math.sqrt(err / q.draws) / size);
    out.downhill.push(ok / q.draws);
    out.theory.push((Math.sqrt(((n - B) / n) / B) * sigma) / size);
    tick?.((j + 1) / q.sizes.length);
  });
  return out;
}

// ---- order in sequences -------------------------------------------------------

export interface LettersInput { graph: GraphSpec; task?: 'order' | 'lookup'; examples: number; epochs: number; lr: number; seed: number }
export interface LettersOutput { epoch: number[]; val: number[]; loss: number[]; state: ModelState }

/** Letters asked about in the look-up task, and the length of one example: every letter once, then the question. */
export const ASK = 'abcdefgh';
export const ASK_LENGTH = ASK.length + 1;
/**
 * Eight different letters in random order, each small or capital at random, then a question naming one of them.
 * Tokens 0–7 are small letters, 8–15 capitals and 16–23 questions. The label says whether the named letter is a capital.
 */
export function lookupData(n: number, seed: number): { X: Float64Array; y: Float64Array } {
  const r = new RNG(seed).fork('lookup');
  const K = ASK.length;
  const X = new Float64Array(n * ASK_LENGTH);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const order = r.permutation(K);
    const caps = Array.from({ length: K }, () => (r.next() < 0.5 ? 0 : 1));
    const q = Math.floor(r.uniform() * K);
    order.forEach((l, t) => { X[i * ASK_LENGTH + t] = l + K * caps[l]; });
    X[i * ASK_LENGTH + K] = 2 * K + q;
    y[i] = caps[q];
  }
  return { X, y };
}

export function learnLetters(q: LettersInput, tick?: Tick): LettersOutput {
  const make = q.task === 'lookup' ? lookupData : letterData;
  const shape = [q.task === 'lookup' ? ASK_LENGTH : LENGTH];
  const tr = make(q.examples, 1);
  const va = make(400, 100004);
  const t = new Trainer(new Model(q.graph, q.seed), 'binaryCrossEntropy', { X: tr.X, y: tr.y, n: q.examples, shape }, { ...defaultTrain, epochs: q.epochs, seed: q.seed, optimizer: { ...defaultTrain.optimizer, kind: 'adam', lr: q.lr } });
  const out: LettersOutput = { epoch: [], val: [], loss: [], state: null as never };
  const measure = () => { const o = t.predict(va.X); out.epoch.push(t.epoch); out.val.push(rowAccuracy(o, va.y, 400)); out.loss.push(lossValue('binaryCrossEntropy', o, va.y)); };
  measure();
  for (let e = 0; e < q.epochs; e++) {
    for (let b = 0; b < t.batchesPerEpoch; b++) { t.stepBatch(); if (b % 8 === 0) tick?.((e + b / t.batchesPerEpoch) / q.epochs); }
    measure();
  }
  out.state = t.model.getState();
  return out;
}

// ---- moving one distribution into another -----------------------------------------

export interface FlowInput { target: TargetKind; steps: number; width: number; seed: number; samples: number; frames: number }
export interface FlowOutput {
  frames: Float32Array[];
  at: number[];
  data: Float32Array;
  loss: { step: number[]; value: number[] };
  /** Energy distance to fresh data for the untouched noise, for the samples, and between two sets of real data. */
  distance: { noise: number; samples: number; real: number };
  params: number;
}

export function trainFlow(q: FlowInput, tick?: Tick): FlowOutput {
  const target = makeTarget(q.target);
  const rng = new RNG(q.seed).fork('lesson');
  const m = makeModel({ ...defaultGen, model: 'flow', width: q.width, seed: q.seed });
  const loss = { step: [] as number[], value: [] as number[] };
  let run = 0;
  for (let i = 1; i <= q.steps; i++) {
    run += Object.values(m.train(target.sample(defaultGen.batch, rng)))[0];
    if (i % 25 === 0) { loss.step.push(i); loss.value.push(run / 25); run = 0; tick?.(i / q.steps); }
  }
  const s = m.sample(q.samples, new RNG(q.seed).fork('draw'), { ...defaultSampler, steps: q.frames }, q.samples);
  const real = target.sample(q.samples, rng);
  const other = target.sample(q.samples, rng);
  return {
    frames: s.path!.frames, at: s.path!.at, data: Float32Array.from(real), loss, params: m.params,
    distance: { noise: energyDistance(s.path!.frames[0], real), samples: energyDistance(s.x, real), real: energyDistance(other, real) },
  };
}

