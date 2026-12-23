/** Self-contained experiments that run to completion in a pool worker. No DOM access. */
import { Session, type Domain, type HistoryPoint, type LabConfig } from './session';
import type { TrainerState } from './trainer';
import { JOBS, type JobMap } from './jobs-extra';

export interface SessionJob {
  kind: 'session';
  config: LabConfig;
  /** Resolution of the returned output field; 0 skips it. */
  field?: number;
  /** Where to draw that field; the span of the data if absent. */
  domain?: Domain;
  /** Evaluate the test split once, after training has finished. */
  test?: boolean;
  /** Return the final weights and optimizer state. */
  state?: boolean;
  /** Keep at most this many points on the curves. */
  points?: number;
}

export interface SessionResult {
  history: HistoryPoint[];
  final: { train: number; val: number; trainMetric: number; valMetric: number; test?: number; testMetric?: number };
  field?: Float32Array;
  fieldSize?: number;
  params: number;
  epochs: number;
  steps: number;
  ms: number;
  message: string | null;
  diverged: boolean;
  state?: TrainerState;
  deadShare: number;
  signalRatio: number;
}

export type Job = SessionJob | { [K in keyof JobMap]: { kind: K } & JobMap[K]['input'] }[keyof JobMap];
export type ResultOf<J extends Job> = J extends SessionJob ? SessionResult : J extends { kind: infer K extends keyof JobMap } ? JobMap[K]['output'] : never;

/** Even thinning that always keeps the first and last points. */
export function thin<T>(v: T[], max: number): T[] {
  if (v.length <= max) return v;
  return Array.from({ length: max }, (_, i) => v[Math.round((i * (v.length - 1)) / (max - 1))]);
}

export function runSession(j: SessionJob, tick?: (done: number) => void): SessionResult {
  const s = new Session(j.config);
  const total = j.config.train.epochs;
  let last = performance.now();
  while (!s.done) {
    s.stepEpoch();
    if (tick && performance.now() - last > 120) {
      last = performance.now();
      tick(s.trainer.epoch / total);
    }
  }
  const a = s.evaluate(0);
  const b = s.evaluate(1);
  const t = j.test ? s.evaluate(2) : null;
  const snap = s.snapshot(false, 8);
  const hidden = snap.stats.slice(0, -1);
  const units = hidden.reduce((n, l) => n + l.units, 0);
  return {
    history: thin(s.history, j.points ?? 160),
    final: { train: a.loss, val: b.loss, trainMetric: a.metric, valMetric: b.metric, ...(t ? { test: t.loss, testMetric: t.metric } : {}) },
    ...(j.field ? { field: s.outputField(s.info.task === 'regression' ? 160 : j.field, j.domain), fieldSize: s.info.task === 'regression' ? 160 : j.field } : {}),
    params: s.trainer.model.info.totalParams, epochs: s.trainer.epoch, steps: s.trainer.step, ms: s.trainMs, message: s.message,
    diverged: !!s.message?.startsWith('Training diverged'),
    ...(j.state ? { state: s.trainer.getState() } : {}),
    deadShare: units ? hidden.reduce((n, l) => n + l.dead.filter((d) => d > 0.99).length, 0) / units : 0,
    signalRatio: hidden.length > 1 ? hidden[0].signal / hidden[hidden.length - 1].signal : 1,
  };
}

export function runJob<J extends Job>(j: J, tick?: (done: number) => void): ResultOf<J> {
  if (j.kind === 'session') return runSession(j as SessionJob, tick) as ResultOf<J>;
  return (JOBS[j.kind] as (i: unknown, t?: (d: number) => void) => unknown)(j, tick) as ResultOf<J>;
}
