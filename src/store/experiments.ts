/** Experiment records, kept in this browser's IndexedDB and exportable as portable JSON. */
import { createStore, del, entries, set, setMany, type UseStore } from 'idb-keyval';
import { create } from 'zustand';
import type { HistoryPoint, Interventions, LabConfig } from '../nn/session';
import type { TrainerState } from '../nn/trainer';
import { checkConfig, readHistory, readNumber } from '../nn/validate';

export interface Checkpoint extends Partial<Interventions> {
  id: string;
  name: string;
  epoch: number;
  val: number;
  state: TrainerState;
}

export interface Run {
  id: string;
  name: string;
  createdAt: string;
  lab: string;
  group?: string;
  note?: string;
  config: LabConfig;
  architecture: string;
  dataset: string;
  seed: number;
  params: number;
  epochs: number;
  steps: number;
  durationMs: number;
  engine: string;
  task: 'classification' | 'regression';
  history: HistoryPoint[];
  final: { train: number; val: number; trainMetric: number; valMetric: number; test?: number; testMetric?: number };
  /** Epoch at which the test set was opened, if it ever was. */
  testOpenedAt?: number | null;
  /** Number of different models scored on this test set before this run was saved, this one included. */
  testLooks?: number;
  message?: string | null;
  checkpoints: Checkpoint[];
}

export const FORMAT = 'neurallab-experiments';
export const VERSION = 1;

let db: UseStore | null = null;
const store = () => (db ??= createStore('neurallab', 'runs'));

interface ExperimentsState {
  runs: Run[];
  loaded: boolean;
  /** Storage can be unavailable (private windows, blocked cookies); runs then live only in memory. */
  persistent: boolean;
  load(): Promise<void>;
  save(r: Run): Promise<void>;
  remove(ids: string[]): Promise<void>;
  importJson(text: string): Promise<number>;
}

const byDate = (a: Run, b: Run) => b.createdAt.localeCompare(a.createdAt);

export const useExperiments = create<ExperimentsState>()((setState, get) => ({
  runs: [], loaded: false, persistent: true,
  async load() {
    if (get().loaded) return;
    try {
      const all = (await entries<string, Run>(store())).map(([, r]) => r);
      const mem = get().runs.filter((r) => !all.some((a) => a.id === r.id));
      setState({ runs: [...mem, ...all].sort(byDate), loaded: true });
    } catch {
      setState({ loaded: true, persistent: false });
    }
  },
  async save(r) {
    setState((s) => ({ runs: [r, ...s.runs.filter((q) => q.id !== r.id)].sort(byDate) }));
    try {
      await set(r.id, r, store());
    } catch {
      setState({ persistent: false });
    }
  },
  async remove(ids) {
    setState((s) => ({ runs: s.runs.filter((r) => !ids.includes(r.id)) }));
    await Promise.all(ids.map((id) => del(id, store()).catch(() => undefined)));
  },
  async importJson(text) {
    const runs = parseExport(text);
    const have = new Set(get().runs.map((r) => r.id));
    const fresh = runs.map((r) => (have.has(r.id) ? { ...r, id: newId(), name: `${r.name} (imported)` } : r));
    setState((s) => ({ runs: [...fresh, ...s.runs].sort(byDate) }));
    await setMany(fresh.map((r) => [r.id, r]), store()).catch(() => setState({ persistent: false }));
    return fresh.length;
  },
}));

export const newId = (): string => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

export const exportJson = (runs: Run[]): string => JSON.stringify({ format: FORMAT, version: VERSION, exportedAt: new Date().toISOString(), runs });

export function parseExport(text: string): Run[] {
  let j: { format?: string; version?: number; runs?: Run[] };
  try {
    j = JSON.parse(text);
  } catch {
    throw new Error('This file is not valid JSON.');
  }
  if (j?.format !== FORMAT || !Array.isArray(j.runs)) throw new Error('This file is not a NeuralLab experiment export.');
  if ((j.version ?? 0) > VERSION) throw new Error(`This file was written by a newer version of NeuralLab (format ${j.version}).`);
  return j.runs.map(readRun);
}

/** Checks one imported run and restores what JSON cannot hold. Throws with the reason if it is unusable. */
function readRun(r: Run): Run {
  if (typeof r !== 'object' || r === null || typeof r.id !== 'string' || !r.config) throw new Error('A run in this file is missing its configuration or history.');
  const text = (v: unknown, or: string) => (typeof v === 'string' ? v : or);
  const f: Partial<Run['final']> = r.final;
  if (typeof f !== 'object' || f === null) throw new Error(`The run "${text(r.name, r.id)}" is missing its final scores.`);
  const date = new Date(text(r.createdAt, ''));
  const states = Array.isArray(r.checkpoints) ? r.checkpoints : [];
  if (!states.every((c) => typeof c?.state === 'object' && c.state && Array.isArray(c.state.order) && Array.isArray(c.state.rng) && c.state.model?.params)) throw new Error(`The run "${text(r.name, r.id)}" has a damaged checkpoint.`);
  return {
    ...r, config: checkConfig(r.config), name: text(r.name, 'Imported run'), createdAt: (Number.isNaN(date.getTime()) ? new Date() : date).toISOString(), lab: text(r.lab, 'imported'),
    architecture: text(r.architecture, ''), dataset: text(r.dataset, ''), engine: text(r.engine, ''), task: r.task === 'regression' ? 'regression' : 'classification',
    seed: readNumber(r.seed), params: readNumber(r.params), epochs: readNumber(r.epochs), steps: readNumber(r.steps), durationMs: readNumber(r.durationMs),
    history: readHistory(r.history),
    final: { train: readNumber(f.train), val: readNumber(f.val), trainMetric: readNumber(f.trainMetric), valMetric: readNumber(f.valMetric), ...(f.test !== undefined ? { test: readNumber(f.test), testMetric: readNumber(f.testMetric) } : {}) },
    checkpoints: states.map((c, i) => ({ ...c, state: { ...c.state, rng: c.state.rng.map((g) => g.map(readNumber)) as TrainerState['rng'] }, id: text(c.id, `${r.id}-${i}`), name: text(c.name, `Checkpoint ${i + 1}`), epoch: readNumber(c.epoch), val: readNumber(c.val) })),
  };
}
