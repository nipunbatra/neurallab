import { create } from 'zustand';
import type { ModelState } from '../../nn/model';
import { Session, defaultConfig, type LabConfig } from '../../nn/session';
import type { TrainerState } from '../../nn/trainer';
import { architecture, datasetLabel, usePlayground } from '../../store/playground';
import { newId } from '../../store/experiments';
import type { Described } from '../../weights/ops';
import type { PlanConfig } from '../../weights/plans';
import { go } from '../../lib/router';

export type Origin = 'here' | 'playground' | 'saved' | 'made';
export interface Entry { id: string; name: string; note: string; origin: Origin; config: LabConfig; state: ModelState }

interface WeightStore {
  models: Entry[];
  a: string | null;
  b: string | null;
  plan: PlanConfig;
  setPlan(p: Partial<PlanConfig>): void;
  pick(which: 'a' | 'b', id: string): void;
  /** Replaces the networks trained here and keeps every other one. */
  trained(m: Omit<Entry, 'id' | 'origin'>[]): void;
  add(m: Omit<Entry, 'id'>): Entry;
  remove(id: string): void;
}

const startConfig: LabConfig = {
  ...defaultConfig,
  data: { ...defaultConfig.data, kind: 'spirals', n: 500, noise: 0.15 },
  net: { ...defaultConfig.net, hidden: [32, 32] },
  train: { ...defaultConfig.train, epochs: 200 },
};

const settle = (models: Entry[], a: string | null, b: string | null) => {
  const has = (id: string | null) => models.some((m) => m.id === id);
  const x = has(a) ? a : models[0]?.id ?? null;
  const y = has(b) && b !== x ? b : models.find((m) => m.id !== x)?.id ?? null;
  return { models, a: x, b: y };
};

export const useWeights = create<WeightStore>()((set) => ({
  models: [], a: null, b: null,
  plan: { config: startConfig, plan: 'seeds', count: 3, shared: 0.2 },
  setPlan: (p) => set((s) => ({ plan: { ...s.plan, ...p } })),
  pick: (which, id) => set((s) => (which === 'a' ? { a: id, b: s.b === id ? s.a : s.b } : { b: id, a: s.a === id ? s.b : s.a })),
  trained: (m) => set((s) => {
    const fresh = m.map((q): Entry => ({ ...q, id: newId(), origin: 'here' }));
    // For branches, the shared start comes first and the interesting pair follows it.
    const from = fresh.length > 2 && fresh[0].name === 'Base' ? 1 : 0;
    return settle([...fresh, ...s.models.filter((e) => e.origin !== 'here')], fresh[from]?.id ?? null, fresh[from + 1]?.id ?? null);
  }),
  add: (m) => {
    const e: Entry = { ...m, id: newId() };
    set((s) => settle([...s.models, e], s.a, s.b));
    return e;
  },
  remove: (id) => set((s) => settle(s.models.filter((m) => m.id !== id), s.a, s.b)),
}));

/** One session per data, design and scaler. It supplies the data and evaluates whatever weights are put into it. */
const sessions = new Map<string, Session>();
export function bench(c: LabConfig): Session {
  const key = JSON.stringify([c.data, c.features, c.scaler, c.net, c.graph ?? null, c.loss]);
  let s = sessions.get(key);
  if (!s) {
    if (sessions.size > 12) sessions.delete(sessions.keys().next().value!);
    sessions.set(key, (s = new Session(c)));
  }
  return s;
}
export interface Score { train: number; val: number; trainMetric: number; valMetric: number }
export function score(c: LabConfig, state: ModelState): Score {
  const s = bench(c);
  s.trainer.model.setState(state);
  const a = s.evaluate(0);
  const b = s.evaluate(1);
  return { train: a.loss, val: b.loss, trainMetric: a.metric, valMetric: b.metric };
}
export const fieldOf = (c: LabConfig, state: ModelState, size = 60) => {
  const s = bench(c);
  s.trainer.model.setState(state);
  return s.outputField(s.info.task === 'regression' ? 160 : size);
};
export const describeEntry = (e: Entry): Described => {
  const s = bench(e.config);
  const d = e.config.data;
  return {
    name: e.name, graph: s.info.graph, state: e.state, inputs: s.info.inputNames, scaler: s.prep.scaler, classes: s.info.classes, task: s.info.task,
    data: `${datasetLabel(e.config)} with ${s.prep.ds.n} points${d.kind === 'csv' || d.kind === 'custom' ? '' : `, noise ${d.noise}, seed ${d.seed}`}`,
  };
};
export const designOf = (e: Entry) => architecture(bench(e.config).info.graph);

export async function addPlayground(): Promise<Entry> {
  const p = usePlayground.getState();
  p.start();
  const t = await p.getState();
  return useWeights.getState().add({ name: `Playground, epoch ${t.epoch}`, note: Object.values(p.ablated).some((u) => u.length) ? 'Current playground network, with its silenced units switched back on' : 'Current playground network', origin: 'playground', config: structuredClone(usePlayground.getState().config), state: t.model });
}
/** Continues any of these networks in the playground, with a fresh optimizer. */
export function openInPlayground(e: Pick<Entry, 'config' | 'state'>): void {
  const t = new Session(e.config).trainer;
  t.model.setState(e.state);
  usePlayground.getState().configure(structuredClone(e.config), { state: t.getState() as TrainerState });
  go('playground');
}
