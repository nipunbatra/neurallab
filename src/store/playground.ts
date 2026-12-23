import { create } from 'zustand';
import { DATASETS } from '../data/tabular';
import { analyzeGraph, LAYERS, type GraphSpec } from '../nn/layers';
import { defaultConfig, type HistoryPoint, type LabConfig, type SessionInfo, type Snapshot, type SplitReport } from '../nn/session';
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
  configure(c: LabConfig, keep?: { state?: TrainerState; play?: boolean; clear?: boolean }): void;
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
const waiting = new Map<number, (v: never) => void>();

export const usePlayground = create<PlayState>()((set, get) => {
  const ask = <T,>(m: { type: 'state' } | { type: 'report'; split: 0 | 1 | 2 }): Promise<T> =>
    new Promise((resolve) => {
      const id = ++rpc;
      waiting.set(id, resolve as (v: never) => void);
      get().send({ ...m, rpc: id } as PlayRequest);
    });

  const ensure = (): Worker => {
    if (worker) return worker;
    worker = new Worker(new URL('../workers/playground.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e) => {
      const m = e.data;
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
      } else if (m.type === 'error') set({ error: m.message, running: false });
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
      set({
        config, error: null, running: !!keep.play, history: [], testOpen: false, testOpenedAt: null,
        ...(clear ? { frozen: [], ablated: {}, checkpoints: [], selection: null } : {}),
      });
      ensure().postMessage({ type: 'configure', config, state: keep.state, play: keep.play, frozen: clear ? [] : s.frozen, ablated: clear ? {} : s.ablated } satisfies PlayRequest);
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
        const key = JSON.stringify(s.config.data);
        const { data: _, ...model } = s.config;
        const looks = new Set([...(s.testLooks[key] ?? []), JSON.stringify(model)]);
        return { testOpen: true, testOpenedAt: s.testOpenedAt ?? s.snap?.epoch ?? 0, testLooks: { ...s.testLooks, [key]: [...looks] } };
      });
      get().send({ type: 'test', open: true });
    },
    report: (split) => ask<SplitReport>({ type: 'report', split }),
    getState: () => ask<TrainerState>({ type: 'state' }),
    async checkpoint() {
      const state = await get().getState();
      const s = get();
      const c: Checkpoint = { id: newId(), name: `Epoch ${state.epoch}`, epoch: state.epoch, val: s.snap?.now.val ?? NaN, state };
      set({ checkpoints: [...s.checkpoints, c] });
      return c;
    },
    restore(c) {
      set({ running: false });
      get().send({ type: 'restore', state: c.state });
    },
    async saveRun(name) {
      const s = get();
      const last = await s.checkpoint();
      const test = s.testOpen ? await s.report(2) : null;
      const now = get().snap!;
      const info = s.info!;
      const run: Run = {
        id: newId(), name: name ?? describe(s.config), createdAt: new Date().toISOString(), lab: 'playground', config: structuredClone(s.config),
        architecture: architecture(info.graph), dataset: datasetLabel(s.config), seed: s.config.seed, params: analyzeGraph(info.graph).totalParams,
        epochs: now.epoch, steps: now.step, durationMs: now.trainMs, engine: s.engine, task: info.task, history: get().history, testOpenedAt: s.testOpenedAt, testLooks: testLooks(s),
        final: {
          ...now.now,
          ...(test ? { test: test.classification?.nll ?? test.regression?.mse, testMetric: test.classification?.accuracy ?? test.regression?.rmse } : {}),
        },
        message: now.message, checkpoints: get().checkpoints.filter((c) => c.id === last.id || get().checkpoints.length <= 6),
      };
      await useExperiments.getState().save(run);
      return run;
    },
  };
});

export const testLooks = (s: Pick<PlayState, 'config' | 'testLooks'>): number => s.testLooks[JSON.stringify(s.config.data)]?.length ?? 0;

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
