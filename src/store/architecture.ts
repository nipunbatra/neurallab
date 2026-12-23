import { create } from 'zustand';
import { fit, PRESETS, taskShape, type TaskId } from '../architecture/tasks';
import type { GraphSpec } from '../nn/layers';
import { defaultTrain, type TrainConfig } from '../nn/trainer';
import { usePlayground } from './playground';

interface ArchState {
  task: TaskId;
  graph: GraphSpec;
  preset: string | null;
  past: GraphSpec[];
  future: GraphSpec[];
  selected: string | null;
  view: 'stack' | 'graph';
  train: TrainConfig;
  seed: number;
  examples: number;
  /** Replaces the graph and remembers the old one for undo. */
  commit(g: GraphSpec, select?: string | null): void;
  load(task: TaskId, graph: GraphSpec, preset?: string | null): void;
  undo(): void;
  redo(): void;
  select(id: string | null): void;
  setView(v: 'stack' | 'graph'): void;
  setTrain(t: Partial<TrainConfig>): void;
  set(p: Partial<Pick<ArchState, 'seed' | 'examples'>>): void;
}

const EPOCHS: Record<TaskId, number> = { table: 200, digits: 10, letters: 15 };
const EXAMPLES: Record<TaskId, number> = { table: 0, digits: 2000, letters: 1000 };
const settings = (task: TaskId): TrainConfig => ({ ...structuredClone(defaultTrain), epochs: EPOCHS[task], optimizer: { ...defaultTrain.optimizer, kind: 'adam', lr: task === 'digits' ? 0.003 : 0.01 } });
const shapeNow = (task: TaskId) => taskShape(task, usePlayground.getState().config);
const first = PRESETS[0];

export const useArchitecture = create<ArchState>()((set, get) => ({
  task: first.task, graph: first.build(shapeNow(first.task)), preset: first.id, past: [], future: [], selected: null, view: 'stack', train: settings(first.task), seed: 1, examples: 0,
  commit: (graph, select) => set((s) => ({ graph, past: [...s.past.slice(-60), s.graph], future: [], preset: null, selected: select === undefined ? (graph.nodes.some((n) => n.id === s.selected) ? s.selected : null) : select })),
  load: (task, graph, preset = null) => set((s) => ({
    task, graph: fit(graph, shapeNow(task)), preset, selected: null, past: s.task === task ? [...s.past.slice(-60), s.graph] : [], future: [],
    ...(s.task === task ? {} : { train: settings(task), examples: EXAMPLES[task] }),
  })),
  undo: () => { const { past, future, graph } = get(); if (past.length) set({ graph: past[past.length - 1], past: past.slice(0, -1), future: [graph, ...future], preset: null }); },
  redo: () => { const { past, future, graph } = get(); if (future.length) set({ graph: future[0], future: future.slice(1), past: [...past, graph], preset: null }); },
  select: (selected) => set({ selected }),
  setView: (view) => set({ view }),
  setTrain: (t) => set((s) => ({ train: { ...s.train, ...t } })),
  set: (p) => set(p),
}));
