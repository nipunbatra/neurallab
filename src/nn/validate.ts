/**
 * Checks configurations and runs that come from outside: shared links and imported
 * files. Everything the interface relies on is verified here, once, so a damaged file
 * ends in a sentence and not in a broken page.
 */
import { DATASETS, FEATURES, SHIFTS } from '../data/tabular';
import { merge } from '../lib/share';
import { ACTIVATIONS, analyzeGraph, INITS, LAYERS } from './layers';
import { OPTIMIZERS, SCHEDULES } from './optim';
import { defaultConfig, type HistoryPoint, type LabConfig } from './session';

const fail = (what: string): never => { throw new Error(`The configuration has an invalid ${what}.`); };
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

function number(v: unknown, what: string, lo: number, hi: number, whole = false): void {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < lo || v > hi || (whole && !Number.isInteger(v))) fail(`${what}: ${JSON.stringify(v)}`);
}
function oneOf(v: unknown, what: string, allowed: readonly unknown[]): void {
  if (!allowed.includes(v)) fail(`${what}: ${JSON.stringify(v)}`);
}
function strings(v: unknown, what: string): void {
  if (v !== undefined && !(Array.isArray(v) && v.every((s) => typeof s === 'string'))) fail(what);
}

/** Fills gaps from the defaults and returns a configuration that is safe to use, or throws with the reason. */
export function checkConfig(input: unknown): LabConfig {
  if (!isObject(input)) return fail('format');
  const c = merge(defaultConfig, input);
  if (![c.data, c.net, c.train, c.train?.optimizer].every(isObject)) return fail('structure');
  const d = c.data;
  oneOf(d.kind, 'dataset', [...DATASETS.map((q) => q.kind), 'custom', 'csv']);
  number(d.n, 'number of points', 4, 100000, true);
  number(d.seed, 'data seed', 0, 2 ** 53, true);
  number(d.classes, 'number of classes', 2, 100, true);
  number(d.dims, 'number of input dimensions', 1, 1000, true);
  for (const k of ['noise', 'balance', 'outliers', 'labelNoise', 'valFrac', 'testFrac', 'shiftAmount'] as const) number(d[k], `value for ${k}`, 0, 1);
  oneOf(d.shift, 'shift', SHIFTS.map((s) => s.value));
  oneOf(d.csvTask, 'task', [undefined, 'classification', 'regression']);
  strings(d.names, 'list of column names');
  strings(d.classNames, 'list of class names');
  if (d.targetName !== undefined && typeof d.targetName !== 'string') fail('target name');
  if (d.kind === 'custom' || d.kind === 'csv') {
    if (!Array.isArray(d.points) || !d.points.length) return fail('list of data points');
    const width = isObject(d.points[0]) && Array.isArray(d.points[0].x) ? d.points[0].x.length : 0;
    const whole = d.csvTask !== 'regression';
    for (const p of d.points) {
      if (!isObject(p) || !Array.isArray(p.x) || !width || p.x.length !== width) return fail('list of data points');
      for (const v of p.x) number(v, 'coordinate', -Infinity, Infinity);
      number(p.y, 'target', whole ? 0 : -Infinity, whole ? 1000 : Infinity, whole);
    }
    if (d.names && d.names.length !== width) fail('list of column names');
  }

  if (!Array.isArray(c.features)) return fail('list of inputs');
  for (const f of c.features) oneOf(f, 'input', FEATURES.map((q) => q.id));
  oneOf(c.scaler, 'input scaling', ['none', 'standard', 'minmax']);
  oneOf(c.loss, 'loss', ['auto', 'mse', 'huber', 'gaussianNLL', 'crossEntropy']);
  number(c.seed, 'weight seed', 0, 2 ** 53, true);

  const n = c.net;
  if (!Array.isArray(n.hidden) || n.hidden.length > 64) return fail('list of layers');
  for (const u of n.hidden) number(u, 'layer width', 1, 4096, true);
  oneOf(n.activation, 'activation', ACTIVATIONS.map((a) => a.value));
  oneOf(n.init, 'initialization', INITS.map((a) => a.value));
  oneOf(n.norm, 'normalization', ['none', 'batch', 'layer']);
  number(n.initScale, 'initialization scale', 0, 1e6);
  number(n.dropout, 'dropout rate', 0, 0.99);
  if (typeof n.residual !== 'boolean') fail('residual setting');

  if (c.graph !== null && c.graph !== undefined) {
    const g = c.graph;
    if (!isObject(g) || !Array.isArray(g.nodes) || typeof g.output !== 'string') return fail('network graph');
    for (const q of g.nodes) if (!isObject(q) || typeof q.id !== 'string' || !(String(q.type) in LAYERS) || !Array.isArray(q.inputs)) return fail('network graph');
    if (!g.nodes.some((q) => q.id === g.output) || !g.nodes.some((q) => q.type === 'input')) return fail('network graph');
    try { analyzeGraph(g); } catch { return fail('network graph'); }
  }

  const t = c.train;
  oneOf(t.optimizer.kind, 'optimizer', OPTIMIZERS.map((o) => o.value));
  oneOf(t.schedule, 'schedule', SCHEDULES.map((s) => s.value));
  oneOf(t.clip, 'clipping mode', ['none', 'norm', 'value']);
  for (const [k, v] of Object.entries(t.optimizer)) if (k !== 'kind') number(v, `optimizer setting ${k}`, 0, 1e6);
  number(t.batchSize, 'batch size', 1, 1e6, true);
  number(t.epochs, 'number of epochs', 1, 1e7, true);
  number(t.clipLimit, 'clipping limit', 0, 1e9);
  number(t.l1, 'L1 penalty', 0, 1e6);
  number(t.augment ?? 0, 'input jitter', 0, 1e6);
  number(t.patience, 'patience', 1, 1e7, true);
  number(t.seed, 'shuffling seed', 0, 2 ** 53, true);
  if (typeof t.earlyStopping !== 'boolean') fail('early-stopping setting');
  return c;
}

/** JSON writes NaN as null. Turns those back into NaN and rejects anything that is not a number. */
export function readNumber(v: unknown): number {
  if (v === null || v === undefined) return NaN;
  if (typeof v !== 'number') throw new Error('A run in this file has text where a number belongs.');
  return v;
}

export function readHistory(v: unknown): HistoryPoint[] {
  if (!Array.isArray(v)) throw new Error('A run in this file is missing its history.');
  return v.map((h) => {
    if (!isObject(h)) throw new Error('A run in this file has a damaged history.');
    const p = Object.fromEntries((['epoch', 'step', 'train', 'val', 'trainMetric', 'valMetric', 'gradNorm', 'lr'] as const).map((k) => [k, readNumber(h[k])])) as unknown as HistoryPoint;
    if (h.test !== undefined) { p.test = readNumber(h.test); p.testMetric = readNumber(h.testMetric); }
    return p;
  });
}
