import { create } from 'zustand';
import { DATASETS } from '../data/tabular';
import { analyzeGraph, LAYERS, type GraphSpec } from '../nn/layers';
import { defaultConfig, type Capture, type HistoryPoint, type Interventions, type LabConfig, type SessionInfo, type Snapshot, type SplitReport } from '../nn/session';
import type { TrainConfig, TrainerState } from '../nn/trainer';
import type { PlayRequest } from '../workers/playground.worker';
import { newId, useExperiments, type Checkpoint, type Run } from './experiments';

export type Selection =
  | { kind: 'layer'; id: string }
  | { kind: 'unit'; id: string; unit: number }
  | { kind: 'weight'; id: string; from: number; to: number };

interface PlayState {
  config: LabConfig;
  info: SessionInfo | null;
  snap: Snapshot | null;
  history: HistoryPoint[];
  running: boolean;
  error: string | null;
  engine: string;
  selection: Selection | null;
  speed: number;
  testOpen: boolean;
  testOpenedAt: number | null;
  /** How many different models have been scored on each test set in this visit. Reusing a test set to choose between models biases it. */
  testLooks: Record<string, string[]>;
  frozen: string[];
  ablated: Record<string, number[]>;
  checkpoints: Checkpoint[];
  start(): void;
  configure(c: LabConfig, keep?: { state?: TrainerState; history?: HistoryPoint[]; play?: boolean; clear?: boolean } & Partial<Interventions>): void;
  patch(f: (c: LabConfig) => LabConfig): void;
  setTrain(p: Partial<TrainConfig>): void;
  send(m: PlayRequest): void;
  toggle(): void;
  setSpeed(n: number): void;
  select(s: Selection | null): void;
  setAblated(id: string, units: number[]): void;
  setFrozen(id: string, on: boolean): void;
  openTest(): void;
  report(split: 0 | 1 | 2): Promise<SplitReport>;
  getState(): Promise<TrainerState>;
  checkpoint(): Promise<Checkpoint>;
  restore(c: Checkpoint): void;
  saveRun(name?: string): Promise<Run>;
}

let worker: Worker | null = null;
let rpc = 0;
/** Counts configurations, so replies about an earlier one can be told apart. */
let version = 0;
const waiting = new Map<number, (v: never) => void>();

export const usePlayground = create<PlayState>()((set, get) => {
  const ask = <T,>(m: { type: 'state' } | { type: 'capture' } | { type: 'report'; split: 0 | 1 | 2 }): Promise<T> =>
    new Promise((resolve) => {
      const id = ++rpc;
      waiting.set(id, resolve as (v: never) => void);
      get().send({ ...m, rpc: id } as PlayRequest);
    });

  const capture = async (): Promise<Capture> => {
    const c = await ask<Capture | undefined>({ type: 'capture' });
    if (!c) throw new Error('There is no network to save. Correct the settings first.');
    return c;
  };

  const ensure = (): Worker => {
    if (worker) return worker;
    worker = new Worker(new URL('../workers/playground.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e) => {
      const m = e.data;
      if (m.version !== version && m.type !== 'rpc') return;
      if (m.type === 'info') set({ info: m.info, engine: m.engine, error: null });
      else if (m.type === 'extended') set((s) => ({ config: { ...s.config, train: { ...s.config.train, epochs: m.epochs } } }));
      else if (m.type === 'snapshot') {
        const snap = m.snapshot as Snapshot;
        set((s) => ({ snap, running: m.running, history: [...s.history.slice(0, snap.historyStart), ...snap.history] }));
        // Acknowledge after the browser has painted. A hidden tab never paints, so fall back to a timer.
        let done = false;
        const ack = () => { if (!done) { done = true; worker!.postMessage({ type: 'ack' }); } };
        requestAnimationFrame(ack);
        setTimeout(ack, 200);
      } else if (m.type === 'rpc') {
        waiting.get(m.rpc)?.(m.value as never);
        waiting.delete(m.rpc);
      } else if (m.type === 'error') set({ error: m.message, running: false, ...(m.empty ? { info: null, snap: null, history: [] } : {}) });
    };
    worker.onerror = (e) => set({ error: e.message || 'The training worker stopped unexpectedly.', running: false });
    return worker;
  };

  return {
    config: structuredClone(defaultConfig), info: null, snap: null, history: [], running: false, error: null, engine: '', selection: null, speed: 2,
    testOpen: false, testOpenedAt: null, testLooks: {}, frozen: [], ablated: {}, checkpoints: [],
    start() {
      if (!get().info) get().configure(get().config);
    },
    configure(config, keep = {}) {
      const s = get();
      const clear = keep.clear !== false;
      const frozen = keep.frozen ?? (clear ? [] : s.frozen);
      const ablated = keep.ablated ?? (clear ? {} : s.ablated);
      set({
        config, error: null, running: !!keep.play, history: [], testOpen: false, testOpenedAt: null,
        frozen, ablated, ...(clear ? { selection: null } : {}),
        // Weights saved for other data, or for another network, no longer fit.
        ...(clear || made(config) !== made(s.config) ? { checkpoints: [] } : {}),
      });
      ensure().postMessage({ type: 'configure', version: ++version, config, state: keep.state, history: keep.history, play: keep.play, frozen, ablated } satisfies PlayRequest);
    },
    patch(f) {
      const s = get();
      const next = f(s.config);
      const arch = (c: LabConfig) => JSON.stringify([c.net, c.graph, c.features, c.data.kind, c.loss]);
      s.configure(next, { play: s.running, clear: arch(next) !== arch(s.config) });
    },
    setTrain(p) {
      const s = get();
      const train = { ...s.config.train, ...p };
      set({ config: { ...s.config, train } });
      s.send({ type: 'train', train });
    },
    send(m) { ensure().postMessage(m); },
    toggle() {
      const s = get();
      if (!s.info) return;
      s.send({ type: s.running ? 'pause' : 'play' });
      set({ running: !s.running });
    },
    setSpeed(speed) { set({ speed }); get().send({ type: 'speed', speed }); },
    select(selection) { set({ selection }); },
    setAblated(id, units) {
      set((s) => ({ ablated: { ...s.ablated, [id]: units } }));
      get().send({ type: 'ablate', id, units });
    },
    setFrozen(id, on) {
      set((s) => ({ frozen: on ? [...new Set([...s.frozen, id])] : s.frozen.filter((f) => f !== id) }));
      get().send({ type: 'freeze', id, on });
    },
    openTest() {
      set((s) => {
        const key = testKey(s.config);
        const { data: _, ...model } = s.config;
        const looks = new Set([...(s.testLooks[key] ?? []), JSON.stringify(model)]);
        return { testOpen: true, testOpenedAt: s.testOpenedAt ?? s.snap?.epoch ?? 0, testLooks: { ...s.testLooks, [key]: [...looks] } };
      });
      get().send({ type: 'test', open: true });
    },
    report: (split) => ask<SplitReport>({ type: 'report', split }),
    getState: () => ask<TrainerState>({ type: 'state' }),
    async checkpoint() {
      const c = toCheckpoint(await capture());
      set((s) => ({ checkpoints: [...s.checkpoints, c] }));
      return c;
    },
    restore(c) {
      const frozen = c.frozen ?? [], ablated = c.ablated ?? {};
      set({ running: false, frozen, ablated });
      get().send({ type: 'restore', state: c.state, frozen, ablated });
    },
    async saveRun(name) {
      const s = get();
      const info = s.info!;
      const now = await capture();
      const last = toCheckpoint(now);
      const kept = [...s.checkpoints.slice(-5), last];
      set((q) => ({ checkpoints: [...q.checkpoints, last] }));
      const run: Run = {
        id: newId(), name: name ?? describe(s.config), createdAt: new Date().toISOString(), lab: 'playground', config: structuredClone(s.config),
        architecture: architecture(info.graph), dataset: datasetLabel(s.config), seed: s.config.seed, params: analyzeGraph(info.graph).totalParams,
        epochs: now.epoch, steps: now.step, durationMs: now.trainMs, engine: s.engine, task: info.task, history: now.history, note: interventionNote(info.graph, now), testOpenedAt: s.testOpenedAt, testLooks: testLooks(s),
        final: now.now, message: now.message, checkpoints: kept,
      };
      await useExperiments.getState().save(run);
      return run;
    },
  };
});

/** What a checkpoint depends on besides its own contents: the examples, the inputs made from them, and the layers. */
const made = (c: LabConfig): string => JSON.stringify([c.data, c.features, c.scaler, c.net, c.graph, c.loss]);

const toCheckpoint = (c: Capture): Checkpoint => ({ id: newId(), name: `Epoch ${c.epoch}`, epoch: c.epoch, val: c.now.val, state: c.state, frozen: c.frozen, ablated: c.ablated });

/** Imported and drawn data keep their test rows whatever the seed, so the seed does not make a new test set. */
const testKey = (c: LabConfig): string => JSON.stringify(c.data.points ? { ...c.data, seed: 0 } : c.data);
export const testLooks = (s: Pick<PlayState, 'config' | 'testLooks'>): number => s.testLooks[testKey(s.config)]?.length ?? 0;

/** Says in words what was changed by hand, or nothing if nothing was. */
export function interventionNote(g: GraphSpec, i: Interventions): string | undefined {
  const name = (id: string) => (g.nodes.some((n) => n.id === id) ? id.replace(/^h(\d+)$/, 'Hidden $1') : id);
  const off = Object.entries(i.ablated).filter(([, u]) => u.length).map(([id, u]) => `${name(id)} unit${u.length > 1 ? 's' : ''} ${u.map((k) => k + 1).join(', ')}`);
  return [off.length && `Silenced: ${off.join('; ')}.`, i.frozen.length && `Frozen: ${i.frozen.map(name).join(', ')}.`].filter(Boolean).join(' ') || undefined;
}

export const datasetLabel = (c: LabConfig): string =>
  c.data.kind === 'custom' ? 'Your points' : c.data.kind === 'csv' ? 'Imported CSV' : DATASETS.find((d) => d.kind === c.data.kind)!.label;

export function architecture(g: GraphSpec): string {
  return g.nodes
    .filter((n) => n.type !== 'input')
    .map((n) => (n.type === 'dense' ? String(n.units) : n.type === 'conv2d' ? `conv${n.filters}` : LAYERS[n.type].label.toLowerCase()))
    .join(' → ');
}

export const describe = (c: LabConfig): string =>
  `${datasetLabel(c)}, ${c.graph ? 'custom graph' : c.net.hidden.length ? `${c.net.hidden.join('-')} ${c.net.activation}` : 'no hidden layer'}`;
