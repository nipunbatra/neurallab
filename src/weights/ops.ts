/** Arithmetic on saved weights. Every function returns new states and leaves its inputs alone. */
import { svd, type Vec } from '../engine/linalg';
import type { RNG } from '../engine/rng';
import type { GraphSpec } from '../nn/layers';
import { Model, type ModelState } from '../nn/model';

type Arr = ModelState['params'][string];

export function mapState(s: ModelState, f: (data: Float64Array, key: string, shape: number[]) => ArrayLike<number>): ModelState {
  return {
    params: Object.fromEntries(Object.entries(s.params).map(([k, p]) => [k, { shape: p.shape.slice(), data: Array.from(f(Float64Array.from(p.data), k, p.shape)) }])),
    buffers: Object.fromEntries(Object.entries(s.buffers).map(([k, b]) => [k, b.slice()])),
  };
}

/** Σ cᵢ·stateᵢ over parameters and batch-norm statistics. */
export function combineStates(states: ModelState[], coef: number[]): ModelState {
  const sum = (get: (s: ModelState) => number[]) => {
    const out = new Array<number>(get(states[0]).length).fill(0);
    states.forEach((s, m) => { const v = get(s); if (coef[m] !== 0) for (let i = 0; i < out.length; i++) out[i] += coef[m] * v[i]; });
    return out;
  };
  return {
    params: Object.fromEntries(Object.entries(states[0].params).map(([k, p]) => [k, { shape: p.shape.slice(), data: sum((s) => s.params[k].data) }])),
    buffers: Object.fromEntries(Object.keys(states[0].buffers).map((k) => [k, sum((s) => s.buffers[k])])),
  };
}

/** (1 − t)·a + t·b. The endpoints are returned exactly. */
export const interpolate = (a: ModelState, b: ModelState, t: number): ModelState => (t === 0 ? mapState(a, (d) => d) : t === 1 ? mapState(b, (d) => d) : combineStates([a, b], [1 - t, t]));
export const average = (states: ModelState[]): ModelState => combineStates(states, states.map(() => 1 / states.length));
/** base + Σ λᵢ (stateᵢ − base): each difference is a "task vector" (Ilharco et al., 2023). */
export const taskArithmetic = (base: ModelState, states: ModelState[], scales: number[]): ModelState =>
  combineStates([base, ...states], [1 - scales.reduce((a, b) => a + b, 0), ...scales]);

/** Highest amount by which the path's loss exceeds the straight line between its ends. */
export function barrier(ts: ArrayLike<number>, loss: ArrayLike<number>): { height: number; at: number } {
  const a = loss[0];
  const b = loss[loss.length - 1];
  let height = 0;
  let at = 0;
  for (let i = 0; i < ts.length; i++) {
    const h = loss[i] - ((1 - ts[i]) * a + ts[i] * b);
    if (h > height) { height = h; at = ts[i]; }
  }
  return { height, at };
}

// ---- perturbation, pruning, quantization ---------------------------------

/**
 * A random Gaussian direction. With `filter`, the part feeding each unit is rescaled to the norm of that
 * unit's own weights (Li et al., 2018), so a radius of 1 means "as large as the weights themselves".
 */
export function randomDirection(s: ModelState, r: RNG, filter: boolean): ModelState {
  const d = mapState(s, (w) => w.map(() => r.normal()));
  if (filter) {
    for (const [k, p] of Object.entries(d.params)) {
      const w = s.params[k].data;
      const units = p.shape[p.shape.length - 1];
      for (let u = 0; u < units; u++) {
        let a = 0;
        let b = 0;
        for (let i = u; i < w.length; i += units) { a += w[i] ** 2; b += p.data[i] ** 2; }
        const c = b > 0 ? Math.sqrt(a / b) : 0;
        for (let i = u; i < w.length; i += units) p.data[i] *= c;
      }
    }
  } else {
    let a = 0;
    let b = 0;
    for (const [k, p] of Object.entries(d.params)) p.data.forEach((v, i) => { b += v * v; a += s.params[k].data[i] ** 2; });
    const c = Math.sqrt(a / b);
    for (const p of Object.values(d.params)) for (let i = 0; i < p.data.length; i++) p.data[i] *= c;
  }
  for (const b of Object.values(d.buffers)) b.fill(0);
  return d;
}
export const perturb = (s: ModelState, d: ModelState, radius: number): ModelState => combineStates([s, d], [1, radius]);

export const isWeight = (key: string, shape: number[]) => shape.length >= 2 && !key.endsWith('/b');
export const weightKeys = (s: ModelState): string[] => Object.keys(s.params).filter((k) => isWeight(k, s.params[k].shape));

export interface Pruned { state: ModelState; zeros: number; total: number; perLayer: { key: string; zeros: number; total: number }[] }
/** Sets the smallest `share` of weights to zero. Biases and normalisation parameters are kept. */
export function prune(s: ModelState, share: number, scope: 'global' | 'layer'): Pruned {
  const keys = weightKeys(s);
  const cut = new Map<string, Set<number>>(keys.map((k) => [k, new Set()]));
  const drop = (items: { k: string; i: number; a: number }[]) => {
    items.sort((x, y) => x.a - y.a);
    for (const q of items.slice(0, Math.round(share * items.length))) cut.get(q.k)!.add(q.i);
  };
  const list = (k: string) => s.params[k].data.map((v, i) => ({ k, i, a: Math.abs(v) }));
  if (scope === 'global') drop(keys.flatMap(list));
  else for (const k of keys) drop(list(k));
  const state = mapState(s, (d, k) => (cut.has(k) ? d.map((v, i) => (cut.get(k)!.has(i) ? 0 : v)) : d));
  const perLayer = keys.map((key) => ({ key, zeros: state.params[key].data.filter((v) => v === 0).length, total: state.params[key].data.length }));
  return { state, perLayer, zeros: perLayer.reduce((a, l) => a + l.zeros, 0), total: perLayer.reduce((a, l) => a + l.total, 0) };
}

export interface Quantized { state: ModelState; bytes: number; floatBytes: number; maxError: number; maxStep: number; levels: number }
/** Symmetric uniform quantization of weights to `bits` bits. Biases stay in 32-bit floats. */
export function quantize(s: ModelState, bits: number, scope: 'tensor' | 'channel'): Quantized {
  const Q = 2 ** (bits - 1) - 1;
  let bytes = 0;
  let floatBytes = 0;
  let maxError = 0;
  let maxStep = 0;
  const state = mapState(s, (d, k, shape) => {
    floatBytes += 4 * d.length;
    if (!isWeight(k, shape)) { bytes += 4 * d.length; return d; }
    const units = scope === 'channel' ? shape[shape.length - 1] : 1;
    bytes += Math.ceil((bits * d.length) / 8) + 4 * units;
    const out = d.slice();
    for (let u = 0; u < units; u++) {
      let m = 0;
      for (let i = u; i < d.length; i += units) m = Math.max(m, Math.abs(d[i]));
      const step = m / Q;
      maxStep = Math.max(maxStep, step);
      for (let i = u; i < d.length; i += units) {
        out[i] = step > 0 ? Math.round(d[i] / step) * step : 0;
        maxError = Math.max(maxError, Math.abs(out[i] - d[i]));
      }
    }
    return out;
  });
  return { state, bytes, floatBytes, maxError, maxStep, levels: 2 * Q + 1 };
}

// ---- spectra -------------------------------------------------------------

export interface Spectrum { key: string; shape: number[]; S: Vec; /** exp of the entropy of σ²/Σσ². */ effectiveRank: number; stableRank: number }
/** Singular values of a weight tensor, read as a matrix from inputs to units. */
export function spectrum(key: string, p: Arr): Spectrum {
  const m = p.shape[p.shape.length - 1];
  const n = p.data.length / m;
  const { S } = svd(Float64Array.from(p.data), n, m);
  const e = S.map((v) => v * v);
  const tot = e.reduce((a, b) => a + b, 0) || 1;
  let H = 0;
  for (const v of e) if (v > 0) H -= (v / tot) * Math.log(v / tot);
  return { key, shape: p.shape, S, effectiveRank: Math.exp(H), stableRank: e[0] > 0 ? tot / e[0] : 0 };
}

/** Best rank-r approximation in Frobenius norm (Eckart–Young). `error` is measured directly on the result. */
export function lowRank(W: Vec, n: number, m: number, r: number): { W: Vec; S: Vec; error: number } {
  const { U, S, V, r: R } = svd(W, n, m);
  const out = new Float64Array(n * m);
  for (let k = 0; k < Math.min(r, R); k++) for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) out[i * m + j] += U[i * R + k] * S[k] * V[j * R + k];
  let e = 0;
  for (let i = 0; i < W.length; i++) e += (W[i] - out[i]) ** 2;
  return { W: out, S, error: Math.sqrt(e) };
}
export function compress(s: ModelState, rank: number): { state: ModelState; params: number; full: number } {
  let params = 0;
  let full = 0;
  const state = mapState(s, (d, k, shape) => {
    full += d.length;
    if (!isWeight(k, shape)) { params += d.length; return d; }
    const m = shape[shape.length - 1];
    const n = d.length / m;
    const r = Math.min(rank, n, m);
    params += Math.min(d.length, r * (n + m));
    return lowRank(d, n, m, r).W;
  });
  return { state, params, full };
}

// ---- compatibility -------------------------------------------------------

export interface Issue { level: 'block' | 'warn'; text: string }
export interface Described { name: string; graph: GraphSpec; state: ModelState; inputs: string[]; scaler: { kind: string; shift?: ArrayLike<number>; scale?: ArrayLike<number> }; classes: number; task: string; data: string }

/** Every reason two models cannot be combined weight by weight, and every reason to doubt the result if they can. */
export function compatibility(a: Described, b: Described): Issue[] {
  const out: Issue[] = [];
  const block = (text: string) => out.push({ level: 'block', text });
  if (a.task !== b.task) block(`${a.name} does ${a.task} and ${b.name} does ${b.task}.`);
  else if (a.classes !== b.classes) block(`${a.name} chooses between ${a.classes} classes and ${b.name} between ${b.classes}, so their outputs mean different things.`);
  if (a.inputs.join() !== b.inputs.join()) block(`The inputs differ: ${a.name} reads ${a.inputs.join(', ')} and ${b.name} reads ${b.inputs.join(', ')}. The same weight would multiply different quantities.`);
  const ka = Object.keys(a.state.params);
  const kb = new Set(Object.keys(b.state.params));
  const missing = [...ka.filter((k) => !kb.has(k)), ...[...kb].filter((k) => !a.state.params[k])];
  if (missing.length) block(`The layers differ: ${missing.slice(0, 4).join(', ')}${missing.length > 4 ? ` and ${missing.length - 4} more` : ''} ${missing.length === 1 ? 'exists' : 'exist'} in only one of the two.`);
  for (const k of ka) {
    const q = b.state.params[k];
    // A bias mismatch only repeats what the weight matrix of the same layer already says.
    const w = k.replace(/\/b$/, '/W');
    if (w !== k && b.state.params[w] && a.state.params[w] && b.state.params[w].shape.join() !== a.state.params[w].shape.join()) continue;
    if (q && q.shape.join() !== a.state.params[k].shape.join()) block(`${k} is ${a.state.params[k].shape.join('×')} in ${a.name} and ${q.shape.join('×')} in ${b.name}.`);
  }
  const act = (g: GraphSpec) => g.nodes.filter((n) => n.activation).map((n) => `${n.id}:${n.activation}`).join();
  const sig = (g: GraphSpec) => g.nodes.map((n) => `${n.id}:${n.type}:${n.inputs.join('+')}`).join();
  if (!missing.length && act(a.graph) !== act(b.graph)) block('The activation functions differ, so equal weights compute different things.');
  else if (!missing.length && sig(a.graph) !== sig(b.graph)) block('The layers are wired differently, for example with a residual connection or dropout in only one of them.');
  if (a.scaler.kind !== b.scaler.kind) block(`The input scaling differs: ${a.scaler.kind} against ${b.scaler.kind}.`);
  else {
    const far = (p?: ArrayLike<number>, q?: ArrayLike<number>) => !!p && !!q && Array.from(p).some((v, i) => Math.abs(v - q[i]) > 1e-9 * Math.max(1, Math.abs(v)));
    if (far(a.scaler.shift, b.scaler.shift) || far(a.scaler.scale, b.scaler.scale)) out.push({ level: 'warn', text: 'Each model carries its own input scaler, fitted to its own training rows. A merged model has to pick one; this page uses the first.' });
  }
  if (a.data !== b.data) out.push({ level: 'warn', text: `They were trained on different data: ${a.data} and ${b.data}. Losses here are measured on the first model's data.` });
  return out;
}

export const buildFrom = (graph: GraphSpec, s: ModelState): Model => Model.fromState(graph, s);
