/** Runs the reference engine on one prompt and keeps every intermediate value the inspector draws. */
import { Tensor, layerNorm, matmul, add, noGrad, softmaxRow } from '../engine/tensor';
import type { Hook, Model } from '../nn/model';
import { blockId, type ArchConfig } from './model';

export interface Probe {
  /** The prompt as token ids. */
  tokens: number[];
  /** The prompt after replacing tokens; same length. */
  edited: number[] | null;
  /** Silenced heads as "layer:head", counted from zero. */
  heads: string[];
  /** Layers whose feed-forward output is silenced. */
  ffs: number[];
  /** Zero the residual stream at one position: stage 0 is after the embedding, stage l after block l. */
  zero: { stage: number; pos: number } | null;
}

export interface LayerTrace {
  /** Residual stream entering the block, T × D. */
  input: Float32Array;
  /** What the projections read: normalized input for pre-norm, the raw input otherwise. */
  attnIn: Float32Array;
  /** heads × T × dk */
  q: Float32Array;
  k: Float32Array;
  v: Float32Array;
  /** Scaled dot products before the mask, heads × T × T. */
  scores: Float32Array;
  attn: Float32Array;
  headOut: Float32Array;
  attnOut: Float32Array;
  /** Residual stream after attention was added (and normalized, for post-norm). */
  mid: Float32Array;
  ffIn: Float32Array;
  ffPre: Float32Array;
  ffHidden: Float32Array;
  ffOut: Float32Array;
  out: Float32Array;
}

export interface Trace {
  tokens: number[];
  T: number;
  D: number;
  H: number;
  dk: number;
  ff: number;
  V: number;
  embedding: Float32Array;
  /** Null when the model has no position information. */
  positions: Float32Array | null;
  start: Float32Array;
  layers: LayerTrace[];
  /** Next-token probabilities, T × V, after any intervention. */
  probs: Float32Array;
  /** The same without interventions. */
  baseProbs: Float32Array;
  /** Reading the residual stream early: stages × T × V probabilities. */
  lens: Float32Array;
  stages: string[];
  logits: Float32Array;
  changed: boolean;
}

const f32 = (t: Tensor) => Float32Array.from(t.data);

/** Applies the interventions of a probe at the matching sites of the forward pass. */
export function interventionHook(a: ArchConfig, p: Pick<Probe, 'heads' | 'ffs' | 'zero'>): Hook {
  const heads = new Map<string, number[]>();
  for (const h of p.heads) {
    const [l, k] = h.split(':').map(Number);
    if (l < a.layers && k < a.heads) heads.set(blockId(l), [...(heads.get(blockId(l)) ?? []), k]);
  }
  const ffs = new Set(p.ffs.filter((l) => l < a.layers).map(blockId));
  const zeroAt = p.zero && p.zero.stage <= a.layers ? (p.zero.stage === 0 ? (a.positions === 'none' ? 'embed' : 'positions') : blockId(p.zero.stage - 1)) : null;
  return (node, site, t) => {
    if (site === 'heads' && heads.has(node)) {
      const [B, H, T, dk] = t.shape;
      const m = new Float64Array(H).fill(1);
      for (const h of heads.get(node)!) m[h] = 0;
      return t.mul(new Tensor(Float64Array.from({ length: B * H * T * dk }, (_, i) => m[Math.floor(i / (T * dk)) % H]), t.shape));
    }
    if (site === 'ffOut' && ffs.has(node)) return t.mul(0);
    if (site === 'out' && node === zeroAt) {
      const [, T, D] = t.shape;
      return t.mul(new Tensor(Float64Array.from({ length: t.size }, (_, i) => (Math.floor(i / D) % T === p.zero!.pos ? 0 : 1)), t.shape));
    }
  };
}

function probabilities(logits: Float64Array, V: number): Float32Array {
  const p = new Float64Array(logits.length);
  for (let r = 0; r < logits.length; r += V) softmaxRow(logits, r, V, p);
  return Float32Array.from(p);
}

export function trace(model: Model, a: ArchConfig, V: number, probe: Probe): Trace {
  return noGrad(() => {
    const T = probe.tokens.length;
    const tokens = probe.edited ?? probe.tokens;
    const input = (ids: number[]) => new Tensor(Float64Array.from(ids), [1, T]);
    const edit = interventionHook(a, probe);
    const changed = !!probe.edited || probe.heads.length > 0 || probe.ffs.length > 0 || !!probe.zero;
    const seen = new Map<string, Tensor>();
    const out = model.forward(input(tokens), {
      hook: (node, site, t) => {
        const r = edit(node, site, t) ?? t;
        seen.set(`${node}/${site}`, r);
        return r;
      },
    });
    const base = changed ? model.forward(input(probe.tokens)) : out;
    const startNode = a.positions === 'none' ? 'embed' : 'positions';
    const at = (node: string, site: string) => seen.get(`${node}/${site}`)!;
    const layers: LayerTrace[] = [];
    const stages: string[] = ['Embedding'];
    const points: Tensor[] = [at(startNode, 'out')];
    for (let l = 0; l < a.layers; l++) {
      const id = blockId(l);
      const inp = l === 0 ? points[0] : at(blockId(l - 1), 'out');
      layers.push({
        input: f32(inp), attnIn: f32(a.normFirst ? at(id, 'norm1') : inp), q: f32(at(id, 'q')), k: f32(at(id, 'k')), v: f32(at(id, 'v')), scores: f32(at(id, 'scores')), attn: f32(at(id, 'attn')),
        headOut: f32(at(id, 'heads')), attnOut: f32(at(id, 'attnOut')), mid: f32(at(id, 'mid')), ffIn: f32(a.normFirst ? at(id, 'norm2') : at(id, 'mid')),
        ffPre: f32(at(id, 'ffPre')), ffHidden: f32(at(id, 'ffHidden')), ffOut: f32(at(id, 'ffOut')), out: f32(at(id, 'out')),
      });
      points.push(at(id, 'mid'), at(id, 'out'));
      stages.push(`Block ${l + 1}, attention`, `Block ${l + 1}, feed-forward`);
    }
    // The logit lens: apply the model's own final norm and output layer to each earlier stage.
    const lens = new Float32Array(points.length * T * V);
    points.forEach((h, s) => {
      const z = a.normFirst ? layerNorm(h, model.p('norm', 'gamma'), model.p('norm', 'beta')) : h;
      lens.set(probabilities(add(matmul(z, model.p('logits', 'W')), model.p('logits', 'b')).data, V), s * T * V);
    });
    return {
      tokens, T, D: a.dim, H: a.heads, dk: a.dim / a.heads, ff: a.ff, V, embedding: f32(at('embed', 'out')),
      positions: a.positions === 'none' ? null : f32(at('positions', 'pos')), start: f32(points[0]), layers,
      probs: probabilities(out.data, V), baseProbs: probabilities(base.data, V), lens, stages, logits: f32(out), changed,
    };
  });
}
