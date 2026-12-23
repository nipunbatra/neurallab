/** The Transformer lab's training task: data, model, optimizer, evaluation, generation and inspection. No DOM access. */
import { RNG } from '../engine/rng';
import { Tensor, noGrad, softmaxCrossEntropy } from '../engine/tensor';
import { Model } from '../nn/model';
import { Optimizer, clipGradients, defaultOptimizer, scheduleFactor } from '../nn/optim';
import type { LoopTask } from '../workers/loop';
import { FastTransformer, type FastResult } from './fast';
import { transformerGraph, type ArchConfig } from './model';
import { filterLogits, sampleFrom, type SampleOptions } from './sampling';
import { makeTask, type Batch, type Task, type TaskConfig } from './tasks';
import { trace, type Probe, type Trace } from './trace';

export interface TransformerConfig extends ArchConfig, TaskConfig {
  lr: number;
  weightDecay: number;
  decay: 'constant' | 'cosine';
  batch: number;
  steps: number;
}

export interface Problem {
  given: string;
  answer: string;
  predicted: string;
  ok: boolean;
}

export interface TransformerSnap {
  step: number;
  total: number;
  lr: number;
  gradNorm: number;
  trainLoss: number;
  val: { loss: number; accuracy: number; exact: number; sequences: number };
  history: { step: number[]; train: number[]; val: number[]; accuracy: number[] };
  uniform: number;
  bigram: number;
  params: number;
  /** Parameter count of each part. */
  parts: { name: string; count: number }[];
  vocab: string[];
  context: number;
  trainSize: number;
  valSize: number;
  unit: string;
  answerAt: number | null;
  engine: string;
  /** Largest relative gradient difference from the 64-bit reference engine on the first batch, or null if that engine is the one training. */
  check: number | null;
  /** What the model wrote at a few moments of training. */
  samples: { step: number; text: string }[];
  problems: Problem[];
  prompt: string;
  skipped: number;
  diverged: boolean;
  trace: Trace;
}

export interface GenerateRequest extends SampleOptions {
  prompt: string;
  n: number;
  seed: number;
  heads: string[];
}
export interface GeneratedToken {
  id: number;
  /** Leading candidates, most likely first. */
  candidates: { id: number; before: number; after: number; removedBy: 'temperature' | 'top-k' | 'top-p' | null }[];
  kept: number;
  probability: number;
}
export interface Generated {
  /** The training step whose weights wrote this. */
  step: number;
  prompt: number[];
  tokens: GeneratedToken[];
}

const SAMPLE_AT = [0, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800];

export class TransformerLab implements LoopTask {
  readonly cfg: TransformerConfig;
  readonly task: Task;
  readonly model: Model;
  readonly fast: FastTransformer | null;
  check: number | null = null;
  step_ = 0;
  total: number;
  private V: number;
  private opt: Optimizer;
  private batches: RNG;
  private drop: RNG;
  private recent: number[] = [];
  private gradNorm = NaN;
  private lr = 0;
  private val: TransformerSnap['val'] = { loss: NaN, accuracy: NaN, exact: NaN, sequences: 0 };
  private history: TransformerSnap['history'] = { step: [], train: [], val: [], accuracy: [] };
  private samples: TransformerSnap['samples'] = [];
  private diverged = false;
  private skipped = 0;
  probe: Probe;

  constructor(cfg: TransformerConfig, opts: { fast?: boolean } = {}) {
    if (cfg.dim % cfg.heads !== 0) throw new Error(`The model width ${cfg.dim} does not divide evenly into ${cfg.heads} heads.`);
    this.cfg = cfg;
    this.task = makeTask(cfg);
    this.V = this.task.vocab.tokens.length;
    this.model = new Model(transformerGraph(cfg, this.V, this.task.context), cfg.seed);
    this.total = cfg.steps;
    this.opt = new Optimizer({ ...defaultOptimizer, kind: 'adamw', lr: cfg.lr, beta2: 0.99, weightDecay: cfg.weightDecay });
    this.batches = new RNG(`batches ${cfg.seed}`);
    this.drop = new RNG(`dropout ${cfg.seed}`);
    const Bmax = Math.max(cfg.batch, ...this.task.validation.map((b) => b.B));
    this.fast = opts.fast === false ? null : this.verified(FastTransformer.create(this.model, cfg, this.V, this.task.context, Bmax));
    this.probe = { tokens: this.task.prompt, edited: null, heads: [], ffs: [], zero: null };
    this.evaluate(NaN);
  }

  /** Compares the fast pass with the reference engine on a real batch before trusting it with training. */
  private verified(fast: FastTransformer | null): FastTransformer | null {
    if (!fast) return null;
    const b = this.task.train(2, new RNG(`check ${this.cfg.seed}`));
    const ref = softmaxCrossEntropy(this.forward(b), b.y);
    ref.backward();
    const want = [...this.model.params.values()].map((p) => p.tensor.grad!.slice());
    this.model.zeroGrad();
    const got = fast.run(b.x, b.y, b.B, b.T, { grad: true });
    let worst = Math.abs(got.loss - ref.item()) / Math.max(1e-9, Math.abs(ref.item()));
    let top = 0;
    for (const g of want) for (const v of g) top = Math.max(top, Math.abs(v));
    [...this.model.params.values()].forEach((p, i) => p.tensor.grad!.forEach((v, j) => { worst = Math.max(worst, Math.abs(v - want[i][j]) / top); }));
    this.model.zeroGrad();
    this.check = worst;
    return worst < 1e-3 ? fast : null;
  }

  private forward(b: Batch, training = false): Tensor {
    return this.model.forward(new Tensor(Float64Array.from(b.x), [b.B, b.T]), { training, rng: this.drop });
  }

  /** Mean loss and accuracy on a batch, with optional silenced heads. */
  private score(b: Batch, gain?: Float64Array): FastResult {
    if (this.fast) return this.fast.run(b.x, b.y, b.B, b.T, { headGain: gain });
    const { heads: H } = this.cfg;
    const logits = noGrad(() => this.model.forward(new Tensor(Float64Array.from(b.x), [b.B, b.T]), {
      hook: (node, site, t) => {
        if (site !== 'heads' || !gain) return;
        const l = Number(node.slice(5)) - 1;
        const per = t.shape[2] * t.shape[3];
        return t.mul(new Tensor(Float64Array.from({ length: t.size }, (_, i) => gain[l * H + (Math.floor(i / per) % H)]), t.shape));
      },
    }));
    const loss = softmaxCrossEntropy(logits, b.y).item();
    let count = 0, correct = 0, exact = 0;
    for (let s = 0; s < b.B; s++) {
      let ok = true;
      for (let t = 0; t < b.T; t++) {
        const r = s * b.T + t;
        if (b.y[r] < 0) continue;
        count++;
        let a = 0;
        for (let j = 1; j < this.V; j++) if (logits.data[r * this.V + j] > logits.data[r * this.V + a]) a = j;
        if (a === b.y[r]) correct++; else ok = false;
      }
      if (ok) exact++;
    }
    return { loss, count, correct, exact };
  }

  /** Held-out loss; pass multipliers to measure the model with some heads silenced. */
  validate(gain?: Float64Array): TransformerSnap['val'] {
    let loss = 0, count = 0, correct = 0, exact = 0, sequences = 0;
    for (const b of this.task.validation) {
      const r = this.score(b, gain);
      loss += r.loss * r.count;
      count += r.count;
      correct += r.correct;
      exact += r.exact;
      sequences += b.B;
    }
    return { loss: loss / count, accuracy: correct / count, exact: exact / sequences, sequences };
  }

  private evaluate(train: number): void {
    this.val = this.validate();
    const h = this.history;
    // Halve the resolution when the curve gets long, so a long run stays light to draw.
    if (h.step.length > 600) for (const k of ['step', 'train', 'val', 'accuracy'] as const) h[k] = h[k].filter((_, i) => i % 2 === 0);
    h.step.push(this.step_);
    h.train.push(train);
    h.val.push(this.val.loss);
    h.accuracy.push(this.task.answerAt === null ? this.val.accuracy : this.val.exact);
  }

  /** One optimizer step on one random batch. */
  trainStep(): number {
    const b = this.task.train(this.cfg.batch, this.batches);
    let loss: number;
    if (this.fast) loss = this.fast.run(b.x, b.y, b.B, b.T, { grad: true, rng: this.drop }).loss;
    else {
      this.model.zeroGrad();
      const l = softmaxCrossEntropy(this.forward(b, true), b.y);
      l.backward();
      loss = l.item();
    }
    const ps = this.model.trainable;
    this.gradNorm = clipGradients(ps.map((p) => p.tensor.grad), 'norm', 1);
    const warm = Math.min(1, (this.step_ + 1) / 40);
    this.lr = this.cfg.lr * warm * (this.cfg.decay === 'cosine' ? Math.max(0.02, scheduleFactor('cosine', this.step_, this.total)) : 1);
    this.opt.step(ps.map((p) => ({ key: p.key, data: p.tensor.data, grad: p.tensor.grad, decay: p.kind === 'weight' })), this.lr);
    this.step_++;
    return loss;
  }

  step(): boolean {
    if (this.step_ >= this.total) this.total += this.cfg.steps;
    for (let i = 0; i < 5; i++) {
      const loss = this.trainStep();
      this.recent.push(loss);
      if (!Number.isFinite(loss)) { this.diverged = true; return true; }
      const every = this.step_ < 200 ? 10 : 25;
      if (this.step_ % every === 0) {
        this.evaluate(this.recent.reduce((s, v) => s + v, 0) / this.recent.length);
        this.recent = [];
      }
      if (this.task.kind === 'text' && SAMPLE_AT.includes(this.step_)) this.sample();
      if (this.step_ >= this.total) return true;
    }
    return false;
  }

  private sample(): void {
    const g = this.generate({ prompt: this.task.decode(this.task.prompt.slice(0, 12)), n: 160, temperature: 0.7, topK: 0, topP: 1, seed: 1, heads: [] });
    this.samples = [...this.samples.filter((s) => s.step !== this.step_), { step: this.step_, text: this.task.decode(g.tokens.map((t) => t.id)) }];
  }

  private nextLogits(ids: number[], gain?: Float64Array): Float64Array {
    const T = ids.length;
    if (this.fast) {
      this.fast.run(Int32Array.from(ids), null, 1, T, { headGain: gain });
      return this.fast.logitsAt(T - 1);
    }
    const out = noGrad(() => this.model.forward(new Tensor(Float64Array.from(ids), [1, T])));
    return out.data.slice((T - 1) * this.V, T * this.V);
  }

  private gains(heads: string[]): Float64Array | undefined {
    if (!heads.length) return undefined;
    const g = new Float64Array(this.cfg.layers * this.cfg.heads).fill(1);
    for (const h of heads) {
      const [l, k] = h.split(':').map(Number);
      if (l < this.cfg.layers && k < this.cfg.heads) g[l * this.cfg.heads + k] = 0;
    }
    return g;
  }

  generate(r: GenerateRequest): Generated {
    const prompt = this.task.encode(r.prompt).ids;
    if (!prompt.length) throw new Error('The prompt has no characters this model knows.');
    const rng = new RNG(`sample ${r.seed}`);
    const ids = [...prompt];
    const gain = this.gains(r.heads);
    const tokens: GeneratedToken[] = [];
    for (let i = 0; i < r.n; i++) {
      const f = filterLogits(this.nextLogits(ids.slice(-this.task.context), gain), r);
      const id = sampleFrom(f, rng);
      const rank = f.order.indexOf(id);
      tokens.push({
        id, kept: f.removedBy.filter((q) => !q).length, probability: f.after[rank],
        // The leading ten, plus the chosen token when it came from further down.
        candidates: f.order.map((t, k) => ({ id: t, before: f.before[k], after: f.after[k], removedBy: f.removedBy[k] })).filter((_, k) => k < 10 || k === rank),
      });
      ids.push(id);
    }
    return { step: this.step_, prompt, tokens };
  }

  private problems(): Problem[] {
    if (this.task.answerAt === null) return [];
    const b = this.task.validation[0];
    const n = Math.min(8, b.B);
    const from = this.task.answerAt;
    return Array.from({ length: n }, (_, i) => {
      const row = Array.from(b.x.slice(i * b.T, (i + 1) * b.T));
      const answer = Array.from(b.y.slice(i * b.T + from, (i + 1) * b.T));
      // Greedy decoding: each predicted token is fed back in, as in real use.
      const ids = row.slice(0, from + 1);
      const got: number[] = [];
      for (let k = 0; k < answer.length; k++) {
        const l = this.nextLogits(ids);
        let a = 0;
        for (let j = 1; j < this.V; j++) if (l[j] > l[a]) a = j;
        got.push(a);
        ids.push(a);
      }
      return { given: this.task.decode(row.slice(0, from + 1)), answer: this.task.decode(answer), predicted: this.task.decode(got), ok: got.every((g, k) => g === answer[k]) };
    });
  }

  setProbe(p: { prompt?: string; edited?: number[] | null; heads?: string[]; ffs?: number[]; zero?: Probe['zero'] }): void {
    if (p.prompt !== undefined) {
      const e = this.task.encode(p.prompt);
      this.skipped = e.skipped.length;
      // The model reads at most `context` tokens, so keep the most recent ones.
      const tokens = e.ids.slice(-this.task.context);
      this.probe = { ...this.probe, tokens: tokens.length ? tokens : this.task.prompt };
    }
    const { tokens } = this.probe;
    const edited = p.edited === undefined ? this.probe.edited : p.edited;
    const zero = p.zero === undefined ? this.probe.zero : p.zero;
    this.probe = {
      tokens, heads: p.heads ?? this.probe.heads, ffs: p.ffs ?? this.probe.ffs,
      edited: edited && edited.length === tokens.length && edited.every((t) => t < this.V) && edited.some((t, i) => t !== tokens[i]) ? edited : null,
      zero: zero && zero.pos < tokens.length && zero.stage <= this.cfg.layers ? zero : null,
    };
  }

  /** Held-out loss change from silencing each head alone, layers × heads. */
  headImportance(): { step: number; base: number; loss: number[] } {
    const { layers, heads } = this.cfg;
    const base = this.validate().loss;
    return { step: this.step_, base, loss: Array.from({ length: layers * heads }, (_, i) => this.validate(Float64Array.from({ length: layers * heads }, (_, j) => (i === j ? 0 : 1))).loss - base) };
  }

  call(name: string, args: unknown[]): unknown {
    switch (name) {
      case 'probe': this.setProbe(args[0] as Parameters<TransformerLab['setProbe']>[0]); return null;
      case 'generate': return this.generate(args[0] as GenerateRequest);
      case 'headImportance': return this.headImportance();
      case 'ablatedLoss': return this.validate(this.gains(args[0] as string[])).loss;
    }
    throw new Error(`Unknown request ${name}`);
  }

  snapshot(): TransformerSnap {
    if (this.task.kind === 'text' && this.samples.length === 0) this.sample();
    const parts = this.model.info.order.filter((n) => n.type !== 'input').map((n) => ({
      name: n.id === 'embed' ? 'Token embedding' : n.id === 'positions' ? 'Positions' : n.id === 'norm' ? 'Final norm' : n.id === 'logits' ? 'Output layer' : `Block ${n.id.slice(5)}`,
      count: [...this.model.params.values()].filter((p) => p.node === n.id).reduce((s, p) => s + p.tensor.size, 0),
    }));
    return {
      step: this.step_, total: this.total, lr: this.lr, gradNorm: this.gradNorm, trainLoss: this.history.train.at(-1) ?? NaN, val: this.val, history: this.history,
      uniform: this.task.uniform, bigram: this.task.bigram, params: this.model.info.totalParams, parts, vocab: this.task.vocab.tokens, context: this.task.context,
      trainSize: this.task.trainSize, valSize: this.task.valSize, unit: this.task.unit, answerAt: this.task.answerAt,
      engine: this.fast ? 'WebAssembly SIMD, 32-bit floats' : 'JavaScript reference engine, 64-bit floats', check: this.fast ? this.check : null,
      samples: this.samples, problems: this.problems(), prompt: this.task.decode(this.probe.tokens), skipped: this.skipped, diverged: this.diverged,
      trace: trace(this.model, this.cfg, this.V, this.probe),
    };
  }
}
