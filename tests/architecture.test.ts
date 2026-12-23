import { describe, expect, it } from 'vitest';
import { branch, canConnect, connect, disconnect, fromStack, insertAfter, layout, move, remove, setSkip, toStack, update } from '../src/architecture/edit';
import { LENGTH, LETTERS, PRESETS, check, letterData, taskShape } from '../src/architecture/tasks';
import { ArchTask, type ArchConfig } from '../src/architecture/train';
import { analyzeGraph, makeNode, type GraphSpec } from '../src/nn/layers';
import { Model, type ModelState } from '../src/nn/model';
import { Session, defaultConfig } from '../src/nn/session';
import { defaultTrain } from '../src/nn/trainer';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { parseDigits } from '../src/data/digits';

const preset = (id: string) => { const p = PRESETS.find((q) => q.id === id)!; return { p, g: p.build(taskShape(p.task, defaultConfig)) }; };
const ids = (g: GraphSpec) => g.nodes.map((n) => n.id);

describe('presets', () => {
  it.each(PRESETS.map((p) => [p.id, p] as const))('%s fits its task and counts its own parameters', (_, p) => {
    const s = taskShape(p.task, defaultConfig);
    const g = p.build(s);
    const { info, problems, notes } = check(g, s);
    expect(problems).toEqual([]);
    expect(notes).toEqual([]);
    expect([...new Model(g, 1).params.values()].reduce((t, q) => t + q.tensor.data.length, 0)).toBe(info.totalParams);
  });
  it('hand-wired attention has exactly the parameters of a Transformer block', () => {
    const n = (id: string) => analyzeGraph(preset(id).g).totalParams;
    expect(n('attention')).toBe(n('transformer'));
  });
});

describe('editing', () => {
  const { g } = preset('mlp');
  it('inserts between neighbours and undoes by removal', () => {
    const r = insertAfter(g, 'dense1', 'dropout');
    expect(r.id).toBe('dropout1');
    expect(r.graph.nodes.find((n) => n.id === 'dense2')!.inputs).toEqual(['dropout1']);
    expect(analyzeGraph(r.graph).ok).toBe(true);
    expect(remove(r.graph, 'dropout1')).toEqual(g);
  });
  it('appending after the output moves the output', () => {
    const r = insertAfter(g, 'out', 'activation');
    expect(r.graph.output).toBe(r.id);
    expect(remove(r.graph, r.id).output).toBe('out');
  });
  it('never allows a cycle or a duplicate wire', () => {
    expect(canConnect(g, 'out', 'dense1')).toBe(false);
    expect(canConnect(g, 'dense1', 'dense1')).toBe(false);
    expect(canConnect(g, 'dense1', 'dense2')).toBe(false);
    expect(canConnect(g, 'x', 'out')).toBe(true);
    expect(canConnect(g, 'dense1', 'x')).toBe(false);
    expect(connect(g, 'out', 'dense1')).toBe(g);
  });
  it('a one-input layer swaps its source, a merge gains one', () => {
    expect(connect(g, 'x', 'dense2').nodes.find((n) => n.id === 'dense2')!.inputs).toEqual(['x']);
    const b = branch(g, 'dense2', 'concat');
    const m = connect(b.graph, 'x', b.id);
    expect(analyzeGraph(m).nodes[b.id].shape).toEqual([14]);
    expect(disconnect(m, 'x', b.id)).toEqual(b.graph);
  });
  it('stack view round-trips, with and without skips', () => {
    for (const id of ['mlp', 'resmlp', 'cnn', 'gru', 'transformer']) {
      const { g } = preset(id);
      const items = toStack(g);
      expect(items, id).not.toBeNull();
      const back = fromStack(items!);
      expect(analyzeGraph(back).totalParams).toBe(analyzeGraph(g).totalParams);
      expect(toStack(back)).toEqual(items!.map((i) => ({ ...i, node: { ...i.node, inputs: back.nodes.find((n) => n.id === i.node.id)!.inputs } })));
    }
    for (const id of ['widedeep', 'rescnn', 'attention']) expect(toStack(preset(id).g), id).toBeNull();
  });
  it('a skip connection adds the input back, and changes no parameter count', () => {
    const items = toStack(g)!;
    const s = setSkip(g, items, 2, true);
    const [a, b] = [new Model(g, 3), new Model(s, 3)];
    expect(ids(s)).toContain('add1');
    expect(analyzeGraph(s).totalParams).toBe(analyzeGraph(g).totalParams);
    expect(b.params.size).toBe(a.params.size);
    expect(ids(setSkip(s, toStack(s)!, 2, false))).toEqual(ids(g));
  });
  it('moves layers', () => expect(ids(move(toStack(g)!, 1, 1))).toEqual(['x', 'dense2', 'dense1', 'out']));
});

describe('checks', () => {
  it('explains a wrong output and repairs it', () => {
    const s = taskShape('digits', defaultConfig);
    const g: GraphSpec = { nodes: [makeNode('input', 'x', [], { shape: s.input }), makeNode('conv2d', 'conv1', ['x'])], output: 'conv1' };
    const { problems } = check(g, s);
    expect(problems[0].message).toMatch(/ends with 14 × 14 × 8.*10 numbers/);
    expect(check(problems[0].fix!.graph, s).problems).toEqual([]);
    const t = taskShape('letters', defaultConfig);
    const e = check({ nodes: [makeNode('input', 'x', [], { shape: t.input }), makeNode('embedding', 'embed1', ['x'], { vocab: 8, dim: 6 })], output: 'embed1' }, t).problems[0];
    expect(check(e.fix!.graph, t).problems).toEqual([]);
  });
  it('reports heads that do not divide, unused layers and frozen networks', () => {
    const s = taskShape('letters', defaultConfig);
    const g = preset('transformer').g;
    expect(check(update(g, 'block1', { heads: 3 }), s).problems[0]).toMatchObject({ id: 'block1' });
    expect(check(branch(g, 'embed1', 'seqpool').graph, s).notes[0].message).toMatch(/Nothing uses/);
    expect(check({ ...g, nodes: g.nodes.map((n) => ({ ...n, frozen: true })) }, s).problems[0].message).toMatch(/frozen/);
  });
});

describe('layout', () => {
  it.each(PRESETS.map((p) => [p.id, p] as const))('%s: data flows down and nothing overlaps', (_, p) => {
    const g = p.build(taskShape(p.task, defaultConfig));
    const L = layout(g);
    const at = new Map(L.nodes.map((n) => [n.id, n]));
    expect(new Set(L.nodes.map((n) => `${n.depth}/${n.col}`)).size).toBe(g.nodes.length);
    for (const n of g.nodes) for (const i of n.inputs) expect(at.get(i)!.depth).toBeLessThan(at.get(n.id)!.depth);
    expect(L.routes).toHaveLength(g.nodes.reduce((s, n) => s + n.inputs.length, 0));
  });
});

describe('letters', () => {
  it('has fixed vowel counts and balanced labels that follow the rule', () => {
    const { X, y } = letterData(2000, 4);
    let ones = 0;
    for (let i = 0; i < 2000; i++) {
      const w = Array.from(X.subarray(i * LENGTH, (i + 1) * LENGTH), (v) => LETTERS[v]).join('');
      expect([...w].filter((q) => q === 'a')).toHaveLength(2);
      expect([...w].filter((q) => q === 'e')).toHaveLength(2);
      expect(y[i]).toBe(w.lastIndexOf('e') > w.lastIndexOf('a') ? 1 : 0);
      ones += y[i];
    }
    expect(Math.abs(ones / 2000 - 0.5)).toBeLessThan(0.04);
  });
});

const config = (id: string, d: Partial<ArchConfig> & { epochs: number; lr?: number }): ArchConfig => {
  const { p, g } = preset(id);
  return { graph: g, task: p.task, lab: defaultConfig, seed: 1, examples: 1000, base: '', train: { ...defaultTrain, epochs: d.epochs, optimizer: { ...defaultTrain.optimizer, kind: 'adam', lr: d.lr ?? 0.01 } }, ...d } as ArchConfig;
};
const run = async (c: ArchConfig, digits?: ReturnType<typeof parseDigits>) => {
  const t = await new ArchTask(c, digits, null).init();
  while (!(await t.step())) { /* train */ }
  return t.snapshot();
};

const weights = (s: ModelState, node: string) => { const k = Object.keys(s.params).filter((q) => q.startsWith(node)); expect(k.length).toBe(2); return k.map((q) => s.params[q].data); };

describe('training', () => {
  it('matches the playground step for step on table data', async () => {
    const lab = { ...defaultConfig, graph: preset('resmlp').g, seed: 7, train: { ...defaultTrain, epochs: 3 } };
    const t = await new ArchTask({ graph: lab.graph, task: 'table', lab, seed: 7, examples: 0, base: '', train: lab.train }, undefined, null).init();
    while (!(await t.step())) { /* train */ }
    const s = new Session(lab);
    for (let i = 0; i < 3; i++) s.stepEpoch();
    const h = (await t.snapshot()).history.at(-1)!;
    expect(h.val).toBeCloseTo(s.evaluate(1).loss, 12);
    expect(h.valMetric).toBeCloseTo(s.evaluate(1).metric, 12);
  });
  it('a frozen layer keeps its weights and reports no gradient', async () => {
    const c = config('mlp', { epochs: 5 });
    c.graph = update(c.graph, 'dense1', { frozen: true });
    const before = new Model(c.graph, 1).getState();
    const t = await new ArchTask(c, undefined, null).init();
    while (!(await t.step())) { /* train */ }
    const after = await t.call('state');
    expect((await t.snapshot()).layers.dense1.grad).toBe(0);
    expect(weights(after, 'dense1')).toEqual(weights(before, 'dense1'));
    expect(weights(after, 'dense2')).not.toEqual(weights(before, 'dense2'));
  });
  it('digit images train on the reference engine too', async () => {
    const raw = readFileSync('public/data/digits.bin');
    const digits = parseDigits(new Uint8Array(raw[0] === 0x1f ? gunzipSync(raw) : raw));
    const c = config('cnn', { epochs: 3, lr: 0.005, examples: 400 });
    c.graph = update(update(c.graph, 'conv1', { filters: 4 }), 'conv2', { filters: 8 });
    expect((await run(c, digits)).history.at(-1)!.valMetric).toBeGreaterThan(0.6);
  }, 30000);
});
