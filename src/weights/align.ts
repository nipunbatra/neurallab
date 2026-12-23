/**
 * Permutation symmetry. Reordering the hidden units of a layer, together with the weights that leave it,
 * gives a different point in weight space that computes the same function.
 */
import { analyzeGraph, type GraphSpec } from '../nn/layers';
import type { ModelState } from '../nn/model';
import { mapState } from './ops';

/** Minimum-cost assignment by the Hungarian algorithm with potentials, O(n³). Returns, for each row, its column. */
export function hungarian(cost: ArrayLike<number>, n: number): Int32Array {
  const u = new Float64Array(n + 1);
  const v = new Float64Array(n + 1);
  const p = new Int32Array(n + 1); // row matched to column j, 1-based
  const way = new Int32Array(n + 1);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(n + 1).fill(Infinity);
    const used = new Uint8Array(n + 1);
    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity;
      let j1 = 0;
      for (let j = 1; j <= n; j++)
        if (!used[j]) {
          const c = cost[(i0 - 1) * n + j - 1] - u[i0] - v[j];
          if (c < minv[j]) { minv[j] = c; way[j] = j0; }
          if (minv[j] < delta) { delta = minv[j]; j1 = j; }
        }
      for (let j = 0; j <= n; j++)
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
      j0 = j1;
    } while (p[j0] !== 0);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const out = new Int32Array(n);
  for (let j = 1; j <= n; j++) out[p[j] - 1] = j - 1;
  return out;
}

export interface UnitGroup {
  /** Dense layers whose units must be reordered together. */
  layers: string[];
  size: number;
  /** Which axis of which saved array is indexed by these units. */
  axes: { key: string; axis: number }[];
  buffers: string[];
  /** True when flipping the sign of a unit is also a symmetry: odd activations and no normalisation. */
  odd: boolean;
}
const ODD = new Set(['tanh', 'sin', 'linear', undefined]);

/** Groups of interchangeable hidden units. Input and output units are fixed by the data. Null when a layer type is not supported. */
export function unitGroups(g: GraphSpec): UnitGroup[] | null {
  const info = analyzeGraph(g);
  const parent = new Map<string, string>();
  const find = (a: string): string => (parent.get(a) === a ? a : find(parent.get(a)!));
  const of = new Map<string, string>(); // node -> group root of its output axis
  for (const n of info.order) {
    if (n.type === 'input' || n.type === 'dense') { parent.set(n.id, n.id); of.set(n.id, n.id); }
    else if (['activation', 'dropout', 'batchnorm', 'layernorm'].includes(n.type)) of.set(n.id, of.get(n.inputs[0])!);
    else if (n.type === 'add') {
      const roots = n.inputs.map((i) => find(of.get(i)!));
      for (const r of roots) parent.set(find(r), find(roots[0]));
      of.set(n.id, roots[0]);
    } else return null;
  }
  const inputId = info.order.find((n) => n.type === 'input')!.id;
  const fixed = new Set([find(inputId), find(of.get(g.output)!)]);
  const groups = new Map<string, UnitGroup>();
  for (const n of info.order) {
    const root = find(of.get(n.id)!);
    if (!fixed.has(root) && !groups.has(root)) groups.set(root, { layers: [], size: info.nodes[n.id].shape!.at(-1)!, axes: [], buffers: [], odd: true });
    const q = groups.get(root);
    if (n.type === 'dense') {
      const from = groups.get(find(of.get(n.inputs[0])!));
      if (from) from.axes.push({ key: `${n.id}/W`, axis: 0 });
      if (q) {
        q.layers.push(n.id);
        for (const p of info.nodes[n.id].params) q.axes.push({ key: `${n.id}/${p.name}`, axis: p.shape.length - 1 });
      }
    } else if (q && (n.type === 'batchnorm' || n.type === 'layernorm')) {
      for (const p of info.nodes[n.id].params) q.axes.push({ key: `${n.id}/${p.name}`, axis: 0 });
      if (n.type === 'batchnorm') q.buffers.push(`${n.id}/mean`, `${n.id}/var`);
      q.odd = false;
    }
    if (q && !ODD.has(n.activation)) q.odd = false;
  }
  return [...groups.values()];
}

/** Unit i of the result is unit perm[i] of the input, with its sign flipped where sign[i] is −1. */
export function permute(s: ModelState, g: UnitGroup, perm: ArrayLike<number>, sign?: ArrayLike<number>): ModelState {
  const out = mapState(s, (d) => d);
  for (const { key, axis } of g.axes) {
    const { shape } = s.params[key];
    const dst = out.params[key].data;
    const data = dst.slice(); // a residual layer has the same units on both axes, so the axes are applied in turn
    const cols = shape.length > 1 ? shape[1] : 1;
    const rows = shape[0];
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < cols; c++) {
        const i = axis === 0 ? r : c;
        const src = axis === 0 ? perm[r] * cols + c : r * cols + perm[c];
        dst[r * cols + c] = data[src] * (sign?.[i] ?? 1);
      }
  }
  for (const b of g.buffers) out.buffers[b] = Array.from({ length: g.size }, (_, i) => s.buffers[b][perm[i]]);
  return out;
}

/** gain[i, j] = agreement between unit i of a and unit j of b, summed over the weights that touch them. */
function agreement(a: ModelState, b: ModelState, g: UnitGroup, incomingOnly = false): Float64Array {
  const n = g.size;
  const C = new Float64Array(n * n);
  for (const { key, axis } of g.axes) {
    if (incomingOnly && axis === 0 && a.params[key].shape.length > 1) continue;
    const { shape, data: x } = a.params[key];
    const y = b.params[key].data;
    const cols = shape.length > 1 ? shape[1] : 1;
    const other = shape.length > 1 ? (axis === 0 ? cols : shape[0]) : 1;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let o = 0; o < other; o++) s += axis === 0 ? x[i * cols + o] * y[j * cols + o] : x[o * cols + i] * y[o * cols + j];
        C[i * n + j] += s;
      }
  }
  return C;
}

export interface Alignment { state: ModelState; perms: { layers: string[]; perm: number[]; sign: number[] }[]; sweeps: number; distBefore: number; distAfter: number }
export function distance(a: ModelState, b: ModelState): number {
  let s = 0;
  for (const [k, p] of Object.entries(a.params)) p.data.forEach((v, i) => (s += (v - b.params[k].data[i]) ** 2));
  return Math.sqrt(s);
}

/**
 * Weight matching (Ainsworth, Hayase & Srinivasa, 2023): solve one assignment per hidden layer, holding the
 * others fixed, until no layer changes. The descent can stop at a local optimum, so it runs from two starts,
 * the network as given and a pass that matches incoming weights from the input upwards, and keeps the closer.
 * `signs` also uses the sign symmetry of odd activations.
 */
export function align(g: GraphSpec, a: ModelState, b: ModelState, signs = false): Alignment | null {
  const groups = unitGroups(g);
  if (!groups) return null;
  const run = (greedy: boolean) => {
    let cur = b;
    let dist = distance(a, b);
    const perms = groups.map((q) => ({ layers: q.layers, perm: Array.from({ length: q.size }, (_, i) => i), sign: new Array<number>(q.size).fill(1) }));
    const improve = (k: number, incoming: boolean): boolean => {
      const q = groups[k];
      const flip = signs && q.odd;
      const C = agreement(a, cur, q, incoming);
      const p = hungarian(C.map((v) => -(flip ? Math.abs(v) : v)), q.size);
      const sg = Array.from(p, (j, i) => (flip && C[i * q.size + j] < 0 ? -1 : 1));
      if (p.every((j, i) => j === i && sg[i] === 1)) return false;
      const next = permute(cur, q, p, sg);
      const d = distance(a, next);
      if (!incoming && d >= dist - 1e-12) return false;
      cur = next;
      dist = d;
      perms[k] = { layers: q.layers, perm: Array.from(p, (j) => perms[k].perm[j]), sign: Array.from(p, (j, i) => perms[k].sign[j] * sg[i]) };
      return true;
    };
    if (greedy) groups.forEach((_, k) => improve(k, true));
    let sweeps = 0;
    for (; sweeps < 60; sweeps++) if (!groups.map((_, k) => improve(k, false)).some(Boolean)) break;
    return { state: cur, perms, sweeps, distBefore: distance(a, b), distAfter: dist };
  };
  const [x, y] = [run(false), run(true)];
  return y.distAfter < x.distAfter ? y : x;
}
