/** Runs independent experiments across a small pool of workers, with progress, a time budget and cancellation. */
import { useCallback, useEffect, useRef, useState } from 'react';
import type { Job, ResultOf } from '../nn/jobs';

export const poolSize = (): number => Math.max(1, Math.min(6, (navigator.hardwareConcurrency || 4) - 1));

export interface BatchOptions<R> {
  onResult?(r: R, index: number): void;
  /** Completed jobs plus the fractional progress of running ones. */
  onProgress?(done: number, total: number): void;
  signal?: AbortSignal;
  /** Stop starting new jobs after this many milliseconds. Running ones finish. */
  budgetMs?: number;
}

/** Resolves with one entry per job; entries are null when a budget or an abort prevented the job from running. */
export function runJobs<J extends Job>(jobs: J[], o: BatchOptions<ResultOf<J>> = {}): Promise<(ResultOf<J> | null)[]> {
  return new Promise((resolve, reject) => {
    const out = new Array<ResultOf<J> | null>(jobs.length).fill(null);
    const part = new Map<number, number>();
    const pool: Worker[] = [];
    let next = 0;
    let done = 0;
    let settled = false;
    const t0 = performance.now();
    const finish = (err?: Error) => {
      if (settled) return;
      settled = true;
      for (const w of pool) w.terminate();
      if (err) reject(err);
      else resolve(out);
    };
    if (jobs.length === 0) return resolve(out);
    o.signal?.addEventListener('abort', () => finish());
    const report = () => o.onProgress?.(done + [...part.values()].reduce((a, b) => a + b, 0), jobs.length);
    let idle = 0;
    const n = Math.min(poolSize(), jobs.length);
    const give = (w: Worker) => {
      if (next >= jobs.length || (o.budgetMs !== undefined && performance.now() - t0 > o.budgetMs)) {
        if (++idle === n) finish();
        return;
      }
      const id = next++;
      w.postMessage({ id, job: jobs[id] });
    };
    for (let i = 0; i < n; i++) {
      const w = new Worker(new URL('../workers/jobs.worker.ts', import.meta.url), { type: 'module' });
      pool.push(w);
      w.onmessage = (e: MessageEvent<{ id: number; value?: ResultOf<J>; error?: string; progress?: number }>) => {
        const m = e.data;
        if (settled) return;
        if (m.error !== undefined) return finish(new Error(m.error));
        if (m.progress !== undefined) { part.set(m.id, m.progress); report(); return; }
        part.delete(m.id);
        done++;
        out[m.id] = m.value!;
        o.onResult?.(m.value!, m.id);
        report();
        give(w);
      };
      w.onerror = (e) => finish(new Error(e.message || 'A worker stopped unexpectedly.'));
      give(w);
    }
  });
}

export interface Batch<J extends Job> {
  running: boolean;
  progress: number;
  error: string | null;
  results: (ResultOf<J> | null)[];
  jobs: J[];
  run(jobs: J[], o?: Omit<BatchOptions<ResultOf<J>>, 'signal'>): Promise<(ResultOf<J> | null)[]>;
  stop(): void;
}

/** React wrapper: results appear as they finish, and leaving the page cancels the batch. */
export function useBatch<J extends Job>(): Batch<J> {
  const [s, set] = useState({ running: false, progress: 0, error: null as string | null, results: [] as (ResultOf<J> | null)[], jobs: [] as J[] });
  const ctl = useRef<AbortController | null>(null);
  useEffect(() => () => ctl.current?.abort(), []);
  const run = useCallback(async (jobs: J[], o: Omit<BatchOptions<ResultOf<J>>, 'signal'> = {}) => {
    ctl.current?.abort();
    const c = new AbortController();
    ctl.current = c;
    set({ running: true, progress: 0, error: null, results: new Array(jobs.length).fill(null), jobs });
    const mine = () => ctl.current === c && !c.signal.aborted;
    try {
      const out = await runJobs(jobs, {
        ...o, signal: c.signal,
        onProgress: (d, t) => { if (mine()) set((q) => ({ ...q, progress: d / t })); o.onProgress?.(d, t); },
        onResult: (r, i) => { if (mine()) set((q) => { const results = q.results.slice(); results[i] = r; return { ...q, results }; }); o.onResult?.(r, i); },
      });
      if (ctl.current === c) set((q) => ({ ...q, running: false }));
      return out;
    } catch (e) {
      if (ctl.current === c) set((q) => ({ ...q, running: false, error: (e as Error).message }));
      return [];
    }
  }, []);
  const stop = useCallback(() => { ctl.current?.abort(); set((q) => ({ ...q, running: false })); }, []);
  return { ...s, run, stop };
}
