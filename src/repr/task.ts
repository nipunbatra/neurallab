/** The two interruptible jobs of the representation lab: building one map, and looking inside a network while it trains. */
import type { Digits } from '../data/digits';
import { RNG } from '../engine/rng';
import type { LoopTask } from '../workers/loop';
import { makeReprData, type ReprData, type ReprDataConfig } from './data';
import { defaultTsne, type EncoderConfig, type Method, type TsneConfig, type UmapConfig } from './config';
import { Encoder } from './encoders';
import { Space, alignTo, planar, score, type Scores } from './metrics';
import { Tsne, affinities } from './tsne';
import { Umap } from './umap';

export interface MapRun { mode: 'map'; data: ReprDataConfig; method: Method; tsne: TsneConfig; umap: UmapConfig; encoder: EncoderConfig;
  /** How a code with more than two dimensions is drawn. */
  draw: 'pca' | 'tsne';
  budget: number; base: string }
export interface LayerRun { mode: 'layers'; data: ReprDataConfig; encoder: EncoderConfig; checkpoints: number[]; budget: number; base: string }
export type ReprRun = MapRun | LayerRun;


/** What never changes during a run. Sent once. */
export interface Fixed { n: number; d: number; K: number; names: string[]; y: Uint8Array; t: Float32Array | null; side: number | null; X: Float32Array }
export interface Curve { name: string; step: number[]; value: number[] }

export interface MapSnap {
  mode: 'map';
  fixed?: Fixed;
  method: Method;
  step: number;
  total: number;
  /** Map coordinates, two per point. */
  xy: Float32Array;
  /** The learned representation when it has more dimensions than the map. */
  features: { dim: number; data: Float32Array } | null;
  /** Share of the variance that a PCA map shows. */
  share: number | null;
  loss: Curve | null;
  /** t-SNE only: attractions are still exaggerated. */
  early: boolean;
  quality: { step: number[]; trust: number[]; continuity: number[] };
  scores: { input: Scores; map: Scores; features: Scores | null; step: number };
  params: number;
}

export interface LayerCell { name: string; dim: number; xy: Float32Array; share: number; scores: Scores; near: Int32Array }
export interface LayerSnap {
  mode: 'layers';
  fixed?: Fixed;
  step: number;
  total: number;
  loss: Curve;
  accuracy: number | null;
  columns: { step: number; live: boolean; layers: LayerCell[] }[];
  params: number;
}
export type ReprSnap = MapSnap | LayerSnap;

const fixedOf = (d: ReprData): Fixed => ({ n: d.n, d: d.d, K: d.K, names: d.names, y: d.y, t: d.t && Float32Array.from(d.t), side: d.side, X: Float32Array.from(d.X) });

/** At most 300 evenly spaced values, each the average of its stretch. */
function thin(name: string, step: number[], value: number[]): Curve {
  const n = step.length;
  const w = Math.max(1, Math.ceil(n / 300));
  const out: Curve = { name, step: [], value: [] };
  for (let i = 0; i < n; i += w) {
    const v = value.slice(i, i + w);
    out.step.push(step[Math.min(n - 1, i + v.length - 1)]);
    out.value.push(v.reduce((a, b) => a + b, 0) / v.length);
  }
  return out;
}

/** Decides when an expensive measurement may run, so that it takes about a fifth of the time. */
class Budget {
  private next = 0;
  due(): boolean { return performance.now() >= this.next; }
  spend(f: () => void): void {
    const t = performance.now();
    f();
    const now = performance.now();
    this.next = now + 4 * (now - t);
  }
}

export class MapTask implements LoopTask {
  private data: ReprData;
  private input: Space;
  private tsne: Tsne | null = null;
  private umap: Umap | null = null;
  private enc: Encoder | null = null;
  private xy!: Float64Array;
  private features: MapSnap['features'] = null;
  private code: Space | null = null;
  /** A t-SNE map of the code that starts from its previous positions whenever the code changes. */
  private follow: Tsne | null = null;
  private share: number | null = null;
  private steps = 0;
  private kl = { step: [] as number[], value: [] as number[] };
  private quality: MapSnap['quality'] = { step: [], trust: [], continuity: [] };
  private scores!: MapSnap['scores'];
  private budget = new Budget();

  constructor(private cfg: MapRun, digits?: Digits) {
    const d = (this.data = makeReprData(cfg.data, digits));
    this.input = new Space(d.X, d.d);
    if (cfg.method === 'tsne') this.tsne = new Tsne(this.input.D, cfg.tsne, cfg.tsne.init === 'pca' ? planar(d.X, d.d).xy : null);
    else if (cfg.method === 'umap') this.umap = new Umap(d.X, d.d, { ...cfg.umap, epochs: cfg.budget });
    else if (cfg.method !== 'pca') this.enc = new Encoder(cfg.encoder, d.trainX, d.trainY, d.d, d.K, d.side);
    this.measure();
  }

  /** Reads the current coordinates from whichever method is running. `finish` spends longer on a t-SNE drawing. */
  private place(finish = false): void {
    const { X, d } = this.data;
    if (this.tsne) this.xy = this.tsne.Y.slice();
    else if (this.umap) this.xy = this.umap.Y;
    else if (this.enc) {
      const f = this.enc.features(X);
      if (f.dim === 2) { this.xy = f.data; return; }
      const p = planar(f.data, f.dim);
      this.features = { dim: f.dim, data: Float32Array.from(f.data) };
      const S = (this.code = new Space(f.data, f.dim));
      if (this.cfg.draw === 'tsne') {
        if (this.follow) this.follow.P = affinities(S.D, S.n, 30);
        else this.follow = new Tsne(S.D, { ...defaultTsne, early: 100 }, p.xy);
        for (let i = 0; i < (finish ? 400 : 50); i++) this.follow.step();
        this.xy = this.follow.Y.slice();
      } else {
        this.xy = alignTo(p.xy, this.xy ?? null);
        this.share = p.share;
      }
    } else {
      const p = planar(X, d);
      this.xy = p.xy;
      this.share = p.share;
    }
  }

  private measure(finish = false): void {
    this.budget.spend(() => {
      this.place(finish);
      const { y, K } = this.data;
      const map = score(this.input, new Space(this.xy, 2), y, K);
      const f = this.code && score(this.input, this.code, y, K);
      this.scores = { input: this.scores?.input ?? score(this.input, this.input, y, K), map, features: f, step: this.steps };
      if (this.quality.step.at(-1) !== this.steps) {
        this.quality.step.push(this.steps);
        this.quality.trust.push(map.trust);
        this.quality.continuity.push(map.continuity);
      }
    });
  }

  step(): boolean {
    if (this.cfg.method === 'pca') return true;
    let end = false;
    if (this.tsne) {
      this.tsne.step();
      this.kl.step.push(this.tsne.steps);
      this.kl.value.push(this.tsne.kl);
    } else if (this.umap) end = this.umap.step();
    else this.enc!.step();
    this.steps++;
    // The step budget can be continued with another press of the button; UMAP's schedule cannot.
    end ||= this.steps % this.cfg.budget === 0;
    if (end || this.budget.due()) this.measure(end);
    return end;
  }

  snapshot(full: boolean): MapSnap {
    const e = this.enc;
    // Encoder maps cost a full pass over the data, so they move together with the scores.
    if (!e && this.scores.step !== this.steps) this.place();
    return {
      mode: 'map', ...(full ? { fixed: fixedOf(this.data) } : {}), method: this.cfg.method, step: this.steps, total: this.cfg.budget, xy: Float32Array.from(this.xy), features: this.features, share: this.share,
      loss: this.tsne ? thin('KL divergence', this.kl.step, this.kl.value) : e ? thin(e.cfg.kind === 'contrastive' ? 'InfoNCE loss' : 'Reconstruction error', e.losses.step, e.losses.loss) : null,
      early: !!this.tsne && this.steps < this.cfg.tsne.early, quality: this.quality, scores: this.scores, params: e?.count ?? 0,
    };
  }

  call(name: string, args: unknown[]): unknown {
    if (name === 'settle') { if (this.scores.step !== this.steps) this.measure(true); return true; }
    if (name === 'views') {
      const [rows, each] = args as [number, number];
      const e = this.enc;
      if (!e) return null;
      const { d, trainX } = this.data;
      const rng = new RNG('shown views');
      const out = new Float32Array(rows * (each + 1) * d);
      for (let r = 0; r < rows; r++) {
        const x = trainX.subarray(r * d, (r + 1) * d);
        out.set(x, r * (each + 1) * d);
        for (let v = 1; v <= each; v++) out.set(e.view(x, rng), (r * (each + 1) + v) * d);
      }
      return out;
    }
    throw new Error(`Unknown request ${name}`);
  }
}

export class LayerTask implements LoopTask {
  private data: ReprData;
  private input: Space;
  private enc: Encoder;
  private saved: LayerSnap['columns'] = [];
  private live: LayerSnap['columns'][number];
  private budget = new Budget();
  private inputScores: Scores;

  constructor(private cfg: LayerRun, digits?: Digits) {
    const d = (this.data = makeReprData(cfg.data, digits));
    this.input = new Space(d.X, d.d);
    this.inputScores = score(this.input, this.input, d.y, d.K);
    this.enc = new Encoder(cfg.encoder, d.trainX, d.trainY, d.d, d.K, d.side);
    this.live = this.look();
    if (cfg.checkpoints.includes(0)) this.saved.push({ ...this.live, live: false });
  }

  private look(): LayerSnap['columns'][number] {
    const { X, y, K, n } = this.data;
    const before = this.live ?? null;
    const layers = this.enc.layers(X).map((l, i): LayerCell => {
      if (i === 0 && before) return before.layers[0];
      const S = i === 0 ? this.input : new Space(l.data, l.dim);
      const p = planar(l.data, l.dim);
      const near = new Int32Array(n * 5);
      for (let q = 0; q < n; q++) near.set(S.neighbours(q, 5), 5 * q);
      return { name: l.name, dim: l.dim, xy: Float32Array.from(alignTo(p.xy, before?.layers[i].xy ?? null)), share: p.share, scores: i === 0 ? this.inputScores : score(this.input, S, y, K), near };
    });
    return { step: this.enc.steps, live: true, layers };
  }

  step(): boolean {
    this.enc.step();
    const s = this.enc.steps;
    const end = s % this.cfg.budget === 0;
    const save = this.cfg.checkpoints.includes(s);
    if (end || save || this.budget.due()) this.budget.spend(() => { this.live = this.look(); });
    if (save) this.saved.push({ ...this.live, live: false });
    return end;
  }

  snapshot(full: boolean): LayerSnap {
    const e = this.enc;
    const last = this.saved.at(-1);
    const names = { classifier: 'Cross-entropy', contrastive: 'InfoNCE loss', autoencoder: 'Reconstruction error' };
    return {
      mode: 'layers', ...(full ? { fixed: fixedOf(this.data) } : {}), step: e.steps, total: this.cfg.budget, loss: thin(names[e.cfg.kind], e.losses.step, e.losses.loss),
      accuracy: e.cfg.kind === 'classifier' ? e.accuracy(this.data.X, this.data.y) : null,
      columns: last?.step === this.live.step ? this.saved : [...this.saved, this.live], params: e.count,
    };
  }

  call(name: string): unknown {
    if (name === 'settle' || name === 'save') {
      if (this.live.step !== this.enc.steps) this.live = this.look();
      if (name === 'save' && this.saved.at(-1)?.step !== this.live.step) {
        this.saved.push({ ...this.live, live: false });
        // The first checkpoint is the reference; beyond six columns, drop the oldest of the others.
        if (this.saved.length > 6) this.saved.splice(1, 1);
      }
      return true;
    }
    throw new Error(`Unknown request ${name}`);
  }
}

export const makeReprTask = (run: ReprRun, digits?: Digits): LoopTask => (run.mode === 'map' ? new MapTask(run, digits) : new LayerTask(run, digits));
