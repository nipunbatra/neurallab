/** Hyperparameter sweeps: which settings to vary, the list of runs they expand to, and what those runs cost. */
import { RNG } from '../engine/rng';
import { ACTIVATIONS, INITS, analyzeGraph, type Activation, type InitScheme } from '../nn/layers';
import { OPTIMIZERS, type OptimizerKind } from '../nn/optim';
import { graphFor, outputDim, prepare, type LabConfig } from '../nn/session';

export type Value = number | string;
export interface Param {
  id: string;
  label: string;
  /** Column heading. */
  short: string;
  /** Allowed choices; numbers when absent. */
  choices?: { value: string; label: string }[];
  int?: boolean;
  min?: number;
  max?: number;
  defaults: Value[];
  get(c: LabConfig): Value;
  set(c: LabConfig, v: Value): LabConfig;
  /** False when the setting has no effect, e.g. hidden width of a hand-drawn graph. */
  applies?(c: LabConfig): boolean;
}

const mlp = (c: LabConfig) => !c.graph;
const num = (v: Value) => Number(v);
const train = (c: LabConfig, p: Partial<LabConfig['train']>): LabConfig => ({ ...c, train: { ...c.train, ...p } });
const opt = (c: LabConfig, p: Partial<LabConfig['train']['optimizer']>): LabConfig => train(c, { optimizer: { ...c.train.optimizer, ...p } });
const net = (c: LabConfig, p: Partial<LabConfig['net']>): LabConfig => ({ ...c, net: { ...c.net, ...p } });

export const PARAMS: Param[] = [
  { id: 'lr', label: 'Learning rate', short: 'Rate', min: 1e-6, max: 10, defaults: [0.001, 0.003, 0.01, 0.03, 0.1], get: (c) => c.train.optimizer.lr, set: (c, v) => opt(c, { lr: num(v) }) },
  { id: 'batch', label: 'Batch size', short: 'Batch', int: true, min: 1, max: 4096, defaults: [4, 16, 64, 256], get: (c) => c.train.batchSize, set: (c, v) => train(c, { batchSize: num(v) }) },
  { id: 'width', label: 'Units per hidden layer', short: 'Units', int: true, min: 1, max: 256, defaults: [2, 4, 8, 16, 32], get: (c) => c.net.hidden[0] ?? 0, set: (c, v) => net(c, { hidden: (c.net.hidden.length ? c.net.hidden : [0]).map(() => num(v)) }), applies: mlp },
  { id: 'depth', label: 'Hidden layers', short: 'Layers', int: true, min: 0, max: 12, defaults: [0, 1, 2, 3, 4], get: (c) => c.net.hidden.length, set: (c, v) => net(c, { hidden: new Array<number>(num(v)).fill(c.net.hidden[0] ?? 8) }), applies: mlp },
  { id: 'activation', label: 'Activation', short: 'Activation', choices: ACTIVATIONS, defaults: ['tanh', 'relu', 'gelu', 'sigmoid'], get: (c) => c.net.activation, set: (c, v) => net(c, { activation: v as Activation }), applies: mlp },
  { id: 'init', label: 'Initialization', short: 'Init', choices: INITS, defaults: ['glorotUniform', 'heNormal', 'zeros'], get: (c) => c.net.init, set: (c, v) => net(c, { init: v as InitScheme }), applies: mlp },
  { id: 'dropout', label: 'Dropout', short: 'Dropout', min: 0, max: 0.9, defaults: [0, 0.1, 0.3, 0.5], get: (c) => c.net.dropout, set: (c, v) => net(c, { dropout: num(v) }), applies: mlp },
  { id: 'optimizer', label: 'Optimizer', short: 'Optimizer', choices: OPTIMIZERS, defaults: ['sgd', 'momentum', 'rmsprop', 'adam'], get: (c) => c.train.optimizer.kind, set: (c, v) => opt(c, { kind: v as OptimizerKind }) },
  { id: 'decay', label: 'Weight decay', short: 'Decay', min: 0, max: 10, defaults: [0, 0.001, 0.01, 0.1], get: (c) => c.train.optimizer.weightDecay, set: (c, v) => opt(c, { weightDecay: num(v) }) },
  { id: 'l1', label: 'L1 penalty', short: 'L1', min: 0, max: 1, defaults: [0, 0.0001, 0.001, 0.01], get: (c) => c.train.l1, set: (c, v) => train(c, { l1: num(v) }) },
  { id: 'augment', label: 'Input jitter', short: 'Jitter', min: 0, max: 2, defaults: [0, 0.1, 0.3], get: (c) => c.train.augment ?? 0, set: (c, v) => train(c, { augment: num(v) }) },
  { id: 'points', label: 'Data points', short: 'Points', int: true, min: 10, max: 5000, defaults: [50, 100, 200, 400, 800], get: (c) => c.data.n, set: (c, v) => ({ ...c, data: { ...c.data, n: num(v) } }), applies: (c) => c.data.kind !== 'csv' && c.data.kind !== 'custom' },
  { id: 'noise', label: 'Data noise', short: 'Noise', min: 0, max: 1, defaults: [0, 0.2, 0.4, 0.6], get: (c) => c.data.noise, set: (c, v) => ({ ...c, data: { ...c.data, noise: num(v) } }), applies: (c) => c.data.kind !== 'csv' && c.data.kind !== 'custom' },
];

export const paramOf = (id: string): Param => PARAMS.find((p) => p.id === id)!;
export const valueLabel = (p: Param, v: Value): string => p.choices?.find((c) => c.value === v)?.label ?? String(v);

/** Reads "0.01, 0.03" and reports the first entry that does not fit the setting. */
export function parseValues(p: Param, text: string): { values: Value[]; error: string } {
  const parts = text.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length) return { values: [], error: 'Enter at least one value.' };
  const values: Value[] = [];
  for (const s of parts) {
    const v = Number(s);
    if (!Number.isFinite(v)) return { values, error: `“${s}” is not a number.` };
    if (p.int && !Number.isInteger(v)) return { values, error: `${p.label} must be a whole number, not ${s}.` };
    if ((p.min !== undefined && v < p.min) || (p.max !== undefined && v > p.max)) return { values, error: `${p.label} must lie between ${p.min} and ${p.max}.` };
    if (!values.includes(v)) values.push(v);
  }
  return { values, error: '' };
}

export interface Axis { param: string; values: Value[] }
export interface Trial { cell: number; values: Record<string, Value>; seed: number; config: LabConfig }

/** Every combination of the axis values, or `samples` distinct ones chosen at random, each repeated over `seeds`. */
export function plan(base: LabConfig, axes: Axis[], seeds: number, o: { random?: number; resample?: boolean } = {}): Trial[] {
  let cells: Record<string, Value>[] = [{}];
  for (const a of axes) cells = cells.flatMap((c) => a.values.map((v) => ({ ...c, [a.param]: v })));
  if (o.random && o.random < cells.length) {
    const keep = new Set(new RNG(base.seed + 77).permutation(cells.length).slice(0, o.random));
    cells = cells.filter((_, i) => keep.has(i));
  }
  // One seed of every setting before a second of any, so a budget that runs out still covers the grid.
  return Array.from({ length: seeds }, (_, s) => cells.map((values, cell) => {
    let config = structuredClone(base);
    // Depth goes first: it rebuilds the list of layers that width then fills.
    const order = Object.keys(values).sort((a, b) => Number(b === 'depth') - Number(a === 'depth'));
    for (const k of order) {
      // Zero hidden layers means none: a width must not bring one back.
      if (k === 'width' && values.depth === 0) continue;
      config = paramOf(k).set(config, values[k]);
    }
    config.seed = base.seed + s;
    config.train = { ...config.train, seed: base.train.seed + s };
    if (o.resample) config.data = { ...config.data, seed: base.data.seed + s };
    return { cell, values, seed: s, config };
  })).flat();
}

/** Forward and backward multiply-adds for the whole run, taking a backward pass as twice a forward one. */
export function cost(c: LabConfig): number {
  const p = prepare({ ...c, data: { ...c.data, n: Math.min(c.data.n, 40) } });
  const g = graphFor(c, p.d, outputDim(p.ds.task, p.ds.classes, c.loss));
  const n = Math.max(1, Math.round((c.data.points?.length ?? c.data.n) * (1 - c.data.valFrac - c.data.testFrac)));
  return 3 * analyzeGraph(g).totalMacs * n * c.train.epochs;
}

/** Settings that differ between runs, as dotted paths with one value per run. */
export function differences(configs: LabConfig[]): { path: string; values: string[] }[] {
  const flat = configs.map((c) => { const o = new Map<string, string>(); walk(c, '', o); return o; });
  const keys = [...new Set(flat.flatMap((f) => [...f.keys()]))];
  return keys.map((path) => ({ path, values: flat.map((f) => f.get(path) ?? '–') })).filter((r) => r.values.some((v) => v !== r.values[0]));
}
function walk(v: unknown, path: string, out: Map<string, string>): void {
  if (v === null || v === undefined) return;
  if (Array.isArray(v)) { out.set(path, path.endsWith('points') ? `${v.length} rows` : path.endsWith('nodes') ? `${v.length} nodes` : v.join(', ')); return; }
  if (typeof v === 'object') { for (const [k, q] of Object.entries(v)) walk(q, path ? `${path}.${k}` : k, out); return; }
  out.set(path, String(v));
}

/** The same for two runs that differ only in their random seeds. */
export function recipeKey(c: LabConfig): string {
  return JSON.stringify({ ...c, seed: 0, train: { ...c.train, seed: 0 }, data: { ...c.data, seed: 0 } });
}
