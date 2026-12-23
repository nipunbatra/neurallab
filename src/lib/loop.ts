import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { LoopReply, LoopRequest } from '../workers/loop';

export interface Loop<S> {
  snap: S | null;
  running: boolean;
  done: boolean;
  error: string | null;
  /** What the worker is preparing, for example "Loading digits". */
  busy: string | null;
  /** Milliseconds spent computing since the last reset. */
  ms: number;
  /** Counts how often the task was built. Results kept outside the task belong to one build only. */
  built: number;
  toggle(): void;
  play(): void;
  pause(): void;
  step(n?: number): void;
  reset(): void;
  /** Ask the running task for something. With `refresh`, a new snapshot follows when training is paused. */
  call<T = unknown>(name: string, args?: unknown[], refresh?: boolean): Promise<T>;
}

/**
 * Owns a worker built with `serve`. The task is rebuilt whenever `config` changes by value.
 * `merge` folds an incremental snapshot into the previous one; the default replaces it.
 */
export function useLoop<S, C = unknown>(create: () => Worker, config: C, o: { merge?(prev: S | null, next: S, full: boolean): S; autoplay?: boolean; paused?: boolean } = {}): Loop<S> {
  const worker = useRef<Worker | null>(null);
  const waiting = useRef(new Map<number, { ok(v: unknown): void; no(e: Error): void }>());
  const seq = useRef(0);
  const opts = useRef(o);
  opts.current = o;
  const [state, set] = useState({ snap: null as S | null, running: false, done: false, error: null as string | null, busy: 'Starting' as string | null, ms: 0, built: 0 });
  const live = useRef(false);
  live.current = state.running;
  const post = useCallback((m: LoopRequest) => worker.current?.postMessage(m), []);
  const key = JSON.stringify(config);
  const played = useRef(false);

  useEffect(() => {
    const w = create();
    worker.current = w;
    w.onmessage = (e: MessageEvent<LoopReply>) => {
      const m = e.data;
      if (m.type === 'snapshot') {
        set((s) => ({ snap: opts.current.merge ? opts.current.merge(m.full ? null : s.snap, m.snap as S, m.full) : (m.snap as S), running: m.running, done: m.done, error: null, busy: null, ms: m.ms, built: s.built + (m.full ? 1 : 0) }));
        // A hidden tab never paints, so fall back to a timer.
        let acked = false;
        const ack = () => { if (!acked) { acked = true; w.postMessage({ type: 'ack' }); } };
        requestAnimationFrame(ack);
        setTimeout(ack, 200);
      } else if (m.type === 'value') {
        const q = waiting.current.get(m.id);
        waiting.current.delete(m.id);
        if (m.error) q?.no(new Error(m.error));
        else q?.ok(m.value);
      } else if (m.type === 'busy') set((s) => ({ ...s, busy: m.label }));
      else set((s) => ({ ...s, error: m.message, running: false, busy: null }));
    };
    w.onerror = (e) => set((s) => ({ ...s, error: e.message || 'The worker stopped unexpectedly. Reload the page.', running: false, busy: null }));
    return () => { w.terminate(); worker.current = null; waiting.current.clear(); played.current = false; };
  }, []);

  useEffect(() => {
    if (o.paused) return;
    post({ type: 'configure', config: JSON.parse(key), play: live.current || (!!opts.current.autoplay && !played.current) });
    played.current = true;
    set((s) => ({ ...s, busy: s.snap ? s.busy : 'Preparing' }));
  }, [key, o.paused]);

  const api = useMemo(() => ({
    play: () => { set((s) => ({ ...s, running: true })); post({ type: 'play' }); },
    pause: () => { set((s) => ({ ...s, running: false })); post({ type: 'pause' }); },
    step: (n = 1) => post({ type: 'step', n }),
    reset: () => post({ type: 'reset' }),
    call: <T,>(name: string, args: unknown[] = [], refresh = false) => new Promise<T>((ok, no) => {
      const id = ++seq.current;
      waiting.current.set(id, { ok: ok as (v: unknown) => void, no });
      post({ type: 'call', id, name, args, refresh });
    }),
  }), []);
  return { ...state, ...api, toggle: state.running ? api.pause : api.play };
}
