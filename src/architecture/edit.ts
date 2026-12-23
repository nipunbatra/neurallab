/** Pure edits of a computation graph, and its layout. Every function returns a new graph. */
import { LAYERS, analyzeGraph, makeNode, type GraphSpec, type NodeSpec, type NodeType } from '../nn/layers';

export const consumers = (g: GraphSpec, id: string): NodeSpec[] => g.nodes.filter((n) => n.inputs.includes(id));

const PREFIX: Partial<Record<NodeType, string>> = { activation: 'act', batchnorm: 'bn', layernorm: 'ln', conv2d: 'conv', maxpool: 'pool', avgpool: 'pool', globalavgpool: 'gap', embedding: 'embed', posenc: 'pos', attention: 'attn', transformer: 'block', seqpool: 'pool' };
/** Short, readable and unique. Ids end up as variable names in exported code. */
export function freshId(g: GraphSpec, type: NodeType): string {
  const used = new Set(g.nodes.map((n) => n.id));
  const p = PREFIX[type] ?? type;
  for (let i = 1; ; i++) if (!used.has(`${p}${i}`)) return `${p}${i}`;
}

export function update(g: GraphSpec, id: string, d: Partial<NodeSpec>): GraphSpec {
  return { ...g, nodes: g.nodes.map((n) => (n.id === id ? { ...n, ...d } : n)) };
}

/** Puts a new layer directly after `after`: everything that read from `after` now reads from the new layer. */
export function insertAfter(g: GraphSpec, after: string, type: NodeType, extra: Partial<NodeSpec> = {}): { graph: GraphSpec; id: string } {
  const id = freshId(g, type);
  const node = makeNode(type, id, [after], extra);
  const nodes = g.nodes.map((n) => (n.inputs.includes(after) ? { ...n, inputs: n.inputs.map((i) => (i === after ? id : i)) } : n));
  nodes.splice(nodes.findIndex((n) => n.id === after) + 1, 0, node);
  return { graph: { nodes, output: g.output === after ? id : g.output }, id };
}

/** Adds a layer beside the main path: it reads from `after`, and nothing reads it yet. */
export function branch(g: GraphSpec, after: string, type: NodeType, extra: Partial<NodeSpec> = {}): { graph: GraphSpec; id: string } {
  const id = freshId(g, type);
  return { graph: { ...g, nodes: [...g.nodes, makeNode(type, id, [after], extra)] }, id };
}

/** Removes a layer and joins its neighbours. */
export function remove(g: GraphSpec, id: string): GraphSpec {
  const n = g.nodes.find((q) => q.id === id);
  if (!n || n.type === 'input') return g;
  const nodes = g.nodes.filter((q) => q.id !== id).map((q) => {
    if (!q.inputs.includes(id)) return q;
    const inputs = [...new Set(q.inputs.flatMap((i) => (i === id ? n.inputs : [i])))];
    return { ...q, inputs: LAYERS[q.type].arity === 1 ? inputs.slice(0, 1) : inputs };
  });
  return { nodes, output: g.output === id ? n.inputs[0] : g.output };
}

/** True if `to` can be reached from `from` by following the data. */
export function reaches(g: GraphSpec, from: string, to: string): boolean {
  const seen = new Set<string>();
  const stack = [from];
  while (stack.length) {
    const id = stack.pop()!;
    if (id === to) return true;
    if (seen.has(id)) continue;
    seen.add(id);
    for (const n of consumers(g, id)) stack.push(n.id);
  }
  return false;
}

export function canConnect(g: GraphSpec, from: string, to: string): boolean {
  const n = g.nodes.find((q) => q.id === to);
  return !!n && n.type !== 'input' && !n.inputs.includes(from) && !reaches(g, to, from);
}

export function connect(g: GraphSpec, from: string, to: string): GraphSpec {
  if (!canConnect(g, from, to)) return g;
  const n = g.nodes.find((q) => q.id === to)!;
  return update(g, to, { inputs: LAYERS[n.type].arity === 'many' ? [...n.inputs, from] : [from] });
}

export const disconnect = (g: GraphSpec, from: string, to: string): GraphSpec => update(g, to, { inputs: g.nodes.find((n) => n.id === to)!.inputs.filter((i) => i !== from) });

/** One card of the simple builder. `skip` means an `add` node carries the layer's input around it. */
export interface Item { node: NodeSpec; skip: string | null }

/** Reads a graph as a stack of layers, or returns null when it branches in any other way. */
export function toStack(g: GraphSpec): Item[] | null {
  const first = g.nodes.find((n) => n.type === 'input');
  if (!first) return null;
  const items: Item[] = [{ node: first, skip: null }];
  let at = first.id;
  let used = 1;
  while (at !== g.output) {
    const next = consumers(g, at);
    const layer = next.find((n) => n.type !== 'add');
    if (!layer || layer.inputs.length !== 1) return null;
    const after = consumers(g, layer.id);
    const sum = next.find((n) => n.type === 'add');
    if (next.length === 1) {
      items.push({ node: layer, skip: null });
      at = layer.id;
      used++;
    } else if (next.length === 2 && sum && sum.inputs.length === 2 && after.length === 1 && after[0] === sum) {
      items.push({ node: layer, skip: sum.id });
      at = sum.id;
      used += 2;
    } else return null;
  }
  return used === g.nodes.length && consumers(g, at).length === 0 ? items : null;
}

export function fromStack(items: Item[]): GraphSpec {
  const nodes: NodeSpec[] = [];
  let at = '';
  for (const { node, skip } of items) {
    nodes.push({ ...node, inputs: at ? [at] : [] });
    if (skip) nodes.push(makeNode('add', skip, [node.id, at]));
    at = skip ?? node.id;
  }
  return { nodes, output: at };
}

export function setSkip(g: GraphSpec, items: Item[], i: number, on: boolean): GraphSpec {
  return fromStack(items.map((q, k) => (k === i ? { ...q, skip: on ? freshId(g, 'add') : null } : q)));
}

export function move(items: Item[], i: number, by: -1 | 1): GraphSpec {
  const v = [...items];
  [v[i], v[i + by]] = [v[i + by], v[i]];
  return fromStack(v);
}

export interface Placed { id: string; depth: number; col: number }
export interface Route { from: string; to: string; /** Column gutter for edges that pass other layers, or null for a direct line. */ lane: number | null }

/** Rows by longest path from the input; columns so that a chain stays straight. */
export function layout(g: GraphSpec): { nodes: Placed[]; routes: Route[]; rows: number; minCol: number; maxCol: number; lanes: number } {
  const { order } = analyzeGraph(g);
  const depth = new Map<string, number>();
  for (const n of order) depth.set(n.id, Math.max(-1, ...n.inputs.map((i) => depth.get(i) ?? -1)) + 1);
  // The spine is the longest path that ends at the output. It keeps column 0.
  const byId = new Map(g.nodes.map((n) => [n.id, n]));
  const spine = new Set<string>();
  for (let id: string | undefined = byId.has(g.output) ? g.output : undefined; id && !spine.has(id);) {
    spine.add(id);
    id = byId.get(id)!.inputs.filter((i) => byId.has(i)).sort((a, b) => depth.get(b)! - depth.get(a)!)[0];
  }
  const taken = new Set<string>();
  const col = new Map<string, number>();
  for (const id of spine) { col.set(id, 0); taken.add(`${depth.get(id)}/0`); }
  for (const n of order) {
    if (col.has(n.id)) continue;
    const want = n.inputs.map((i) => col.get(i)).find((c) => c !== undefined && c !== 0) ?? 1;
    const tries = [want, 1, -1, 2, -2, 3, -3, 4, 5, 6, 7, 8];
    const c = tries.find((q) => !taken.has(`${depth.get(n.id)}/${q}`)) ?? 9;
    col.set(n.id, c);
    taken.add(`${depth.get(n.id)}/${c}`);
  }
  const nodes = order.map((n) => ({ id: n.id, depth: depth.get(n.id)!, col: col.get(n.id)! }));
  const spans: [number, number][][] = [];
  const routes: Route[] = [];
  const edges = order.flatMap((n) => n.inputs.filter((i) => byId.has(i)).map((i) => ({ from: i, to: n.id })));
  edges.sort((a, b) => depth.get(a.to)! - depth.get(a.from)! - (depth.get(b.to)! - depth.get(b.from)!));
  for (const { from, to } of edges) {
    const a = depth.get(from)!;
    const b = depth.get(to)!;
    const blocked = nodes.some((q) => q.depth > a && q.depth < b && (q.col === col.get(from) || q.col === col.get(to)));
    if (b - a <= 1 || !blocked) { routes.push({ from, to, lane: null }); continue; }
    let lane = spans.findIndex((s) => s.every(([p, q]) => b <= p || a >= q));
    if (lane < 0) { lane = spans.length; spans.push([]); }
    spans[lane].push([a, b]);
    routes.push({ from, to, lane });
  }
  const cols = nodes.map((n) => n.col);
  return { nodes, routes, rows: Math.max(0, ...nodes.map((n) => n.depth)) + 1, minCol: Math.min(0, ...cols), maxCol: Math.max(0, ...cols), lanes: spans.length };
}
