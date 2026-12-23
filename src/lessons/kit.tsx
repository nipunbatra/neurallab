import { useState, type ReactNode } from 'react';
import { generate } from '../data/tabular';
import { useBatch, type Batch } from '../lib/jobs';
import { meanBand } from '../lib/bands';
import type { Job, ResultOf, SessionJob, SessionResult } from '../nn/jobs';
import { defaultConfig, type LabConfig } from '../nn/session';
import { FieldPlot, type PlotPoint } from '../ui/plots';

export interface Experiment {
  controls: ReactNode;
  start(): void;
  running: boolean;
  progress: number;
  error: string | null;
  stop(): void;
  /** The settings differ from the ones behind the results on screen. */
  stale: boolean;
  /** How much work a run is, in words. */
  work: string;
  results: ReactNode | null;
  /** What this run showed, with its own numbers. Null until everything has finished. */
  observed: ReactNode | null;
}

export interface Lesson {
  id: string;
  title: string;
  about: string;
  idea: ReactNode;
  predict: { q: string; options: string[]; answer: number; because: string };
  useExperiment(): Experiment;
  why: ReactNode;
  general: ReactNode;
  open: { label: string; path: string; query?: string; config?: LabConfig };
}

export interface Runs<S, J extends Job> {
  s: S;
  set(p: Partial<S>): void;
  /** Settings behind the results on screen. */
  ran: S | null;
  batch: Batch<J>;
  /** Finished results, in job order. */
  out: (ResultOf<J> | null)[];
  done: boolean;
  shell(o: { controls: ReactNode; work: string; results: ReactNode | null; observed: ReactNode | null }): Experiment;
}

/** Settings, a pool of runs, and the memory of which settings produced the results. */
export function useRuns<S extends object, J extends Job>(initial: S, jobs: (s: S) => J[]): Runs<S, J> {
  const [s, setS] = useState(initial);
  const [ran, setRan] = useState<S | null>(null);
  const batch = useBatch<J>();
  const done = !!ran && !batch.running && batch.results.length > 0 && batch.results.every(Boolean);
  return {
    s, set: (p) => setS((q) => ({ ...q, ...p })), ran, batch, out: batch.results, done,
    shell: (o) => ({
      ...o, start: () => { setRan(s); void batch.run(jobs(s)); }, running: batch.running, progress: batch.progress, error: batch.error, stop: batch.stop,
      stale: !!ran && JSON.stringify(ran) !== JSON.stringify(s), results: ran ? o.results : null, observed: done ? o.observed : null,
    }),
  };
}

export const config = (data: Partial<LabConfig['data']>, net: Partial<LabConfig['net']>, train: Partial<Omit<LabConfig['train'], 'optimizer'>> & { lr?: number; kind?: LabConfig['train']['optimizer']['kind']; weightDecay?: number } = {}, seed = 1): LabConfig => {
  const { lr, kind, weightDecay, ...t } = train;
  const o = defaultConfig.train.optimizer;
  return {
    ...defaultConfig, seed, data: { ...defaultConfig.data, ...data }, net: { ...defaultConfig.net, ...net },
    train: { ...defaultConfig.train, seed, ...t, optimizer: { ...o, kind: kind ?? 'adam', lr: lr ?? 0.01, weightDecay: weightDecay ?? 0 } },
  };
};
export const session = (c: LabConfig, o: Partial<SessionJob> = {}): SessionJob => ({ kind: 'session', config: c, points: 120, ...o });
export const mean = (v: number[]): number => v.reduce((a, b) => a + b, 0) / v.length;
export const curve = (runs: (SessionResult | null)[], k: 'train' | 'val' | 'valMetric' = 'train') => meanBand(runs.filter((r): r is SessionResult => !!r).map((r) => ({ x: r.history.map((h) => h.epoch), y: r.history.map((h) => h[k]) })));

const PLANE = { x0: -4, x1: 4, y0: -4, y1: 4 };
/** Data and the output of one finished run. */
export function Picture({ job, result, label }: { job: SessionJob; result: SessionResult | null; label: string }) {
  const ds = generate(job.config.data);
  const points: PlotPoint[] = [];
  for (let i = 0; i < ds.n; i++) if (ds.split[i] < 2) points.push({ x: ds.X[i * ds.d], y: ds.X[i * ds.d + 1], k: ds.y[i], hollow: ds.split[i] === 1 });
  return <FieldPlot domain={PLANE} field={result?.field ?? null} G={result?.fieldSize ?? 0} K={ds.classes} points={points} boundary radius={3} axes={false} label={label} />;
}
