/// <reference lib="webworker" />
/**
 * Runs one interruptible training task inside a worker. The page acknowledges every
 * snapshot, so a slow device skips frames instead of queueing them, and training
 * never blocks scrolling or typing.
 */
export interface LoopTask {
  /** One small unit of real work, ideally under 50 ms. Return true when training is finished. */
  step(): boolean | void | Promise<boolean | void>;
  /** Plain data for the page. `full` asks for everything, not only what changed since the last snapshot. */
  snapshot(full: boolean): unknown | Promise<unknown>;
  /** Runs when training comes to rest, before the page sees the result. A place for scores too slow to update at every step. */
  rest?(): void | Promise<void>;
  /** Extra requests from the page, such as an intervention or a sample. */
  call?(name: string, args: unknown[]): unknown;
  dispose?(): void;
}

export type LoopRequest =
  | { type: 'configure'; config: unknown; play?: boolean }
  | { type: 'play' } | { type: 'pause' } | { type: 'reset' } | { type: 'ack' }
  | { type: 'step'; n: number }
  | { type: 'call'; id: number; name: string; args: unknown[]; refresh?: boolean };

export type LoopReply =
  | { type: 'snapshot'; snap: unknown; running: boolean; done: boolean; full: boolean; ms: number }
  | { type: 'value'; id: number; value?: unknown; error?: string }
  | { type: 'busy'; label: string }
  | { type: 'error'; message: string };

const FRAME_MS = 60;

export function serve<C>(make: (config: C, busy: (label: string) => void) => LoopTask | Promise<LoopTask>): void {
  let task: LoopTask | null = null;
  let config: C;
  let running = false;
  let done = false;
  let acked = true;
  let ms = 0;
  let epoch = 0; // increments on configure, so an old loop stops itself
  let queue: Promise<void> = Promise.resolve();
  const post = (m: LoopReply) => (self as unknown as Worker).postMessage(m);
  const send = async (full: boolean) => {
    if (!task) return;
    const snap = await task.snapshot(full);
    acked = false;
    post({ type: 'snapshot', snap, running, done, full, ms });
  };
  const wait = (t: number) => new Promise((r) => setTimeout(r, t));

  /** Serialises messages and training slices, so state never changes halfway through a step. */
  const enqueue = (f: () => void | Promise<void>) => {
    queue = queue.then(f).catch((e: Error) => {
      running = false;
      post({ type: 'error', message: e.message || String(e) });
    });
  };

  const slice = async (id: number) => {
    if (id !== epoch || !running || !task) return;
    const t0 = performance.now();
    do {
      if (await task.step()) { done = true; running = false; }
    } while (running && performance.now() - t0 < FRAME_MS);
    ms += performance.now() - t0;
    if (acked || !running) await send(false);
    if (running) schedule(id);
  };
  const schedule = (id: number) => { void wait(0).then(() => enqueue(() => slice(id))); };
  const build = async (play: boolean) => {
    epoch++;
    task?.dispose?.();
    task = null;
    task = await make(config, (label) => post({ type: 'busy', label }));
    done = false;
    ms = 0;
    running = play;
    await send(true);
    if (running) schedule(epoch);
  };

  self.onmessage = (ev: MessageEvent<LoopRequest>) => {
    const m = ev.data;
    if (m.type === 'ack') { acked = true; return; }
    if (m.type === 'pause') running = false; // takes effect between steps, before the queue drains
    enqueue(async () => {
      switch (m.type) {
        case 'configure': config = m.config as C; await build(!!m.play); break;
        case 'reset': await build(false); break;
        case 'play':
          if (!task || running) break;
          running = true;
          done = false;
          schedule(++epoch);
          break;
        case 'pause': running = false; await task?.rest?.(); await send(false); break;
        case 'step': {
          running = false;
          const t0 = performance.now();
          for (let i = 0; i < m.n && task; i++) if (await task.step()) { done = true; break; }
          ms += performance.now() - t0;
          await task?.rest?.();
          await send(false);
          break;
        }
        case 'call':
          try {
            const value = await task?.call?.(m.name, m.args);
            post({ type: 'value', id: m.id, value });
            if (m.refresh && !running) await send(false);
          } catch (e) {
            post({ type: 'value', id: m.id, error: (e as Error).message });
          }
          break;
      }
    });
  };
}
