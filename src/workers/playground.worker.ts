/// <reference lib="webworker" />
/** Runs a playground Session off the main thread. All training and measurement happens here. */
import { Session, type LabConfig, type SplitReport } from '../nn/session';
import type { TrainConfig, TrainerState } from '../nn/trainer';

export type PlayRequest =
  | { type: 'configure'; config: LabConfig; frozen?: string[]; ablated?: Record<string, number[]>; state?: TrainerState; play?: boolean }
  | { type: 'train'; train: TrainConfig }
  | { type: 'play' } | { type: 'pause' } | { type: 'ack' } | { type: 'stepBatch' } | { type: 'stepEpoch' } | { type: 'reset' }
  | { type: 'speed'; speed: number }
  | { type: 'param'; key: string; index: number; value: number }
  | { type: 'ablate'; id: string; units: number[] }
  | { type: 'freeze'; id: string; on: boolean }
  | { type: 'test'; open: boolean }
  | { type: 'restore'; state: TrainerState }
  | { type: 'state'; rpc: number } | { type: 'report'; rpc: number; split: 0 | 1 | 2 };

let s: Session | null = null;
let running = false;
let acked = true;
let speed = 2;
let timer: ReturnType<typeof setTimeout> | undefined;

const post = (m: unknown) => (self as unknown as Worker).postMessage(m);

function send(full: boolean): void {
  if (!s) return;
  acked = false;
  post({ type: 'snapshot', snapshot: s.snapshot(full, running ? 40 : 80), running });
}

/** Epochs per drawn frame and the shortest frame, for each speed setting. */
const PACE: Record<number, { epochs: number; ms: number }> = { 1: { epochs: 1, ms: 110 }, 2: { epochs: 2, ms: 45 }, 3: { epochs: 1e9, ms: 0 } };

function loop(): void {
  if (!running || !s) return;
  // The page acknowledges each frame, so a slow device skips frames instead of queueing them.
  if (!acked) {
    timer = setTimeout(loop, 3);
    return;
  }
  const t0 = performance.now();
  const { epochs, ms } = PACE[speed];
  let n = 0;
  do {
    s.stepEpoch();
    n++;
  } while (!s.done && n < epochs && performance.now() - t0 < 55);
  if (s.done) running = false;
  send(false);
  if (running) timer = setTimeout(loop, Math.max(0, ms - (performance.now() - t0)));
}

function guard(f: () => void): void {
  try {
    f();
  } catch (e) {
    running = false;
    post({ type: 'error', message: (e as Error).message });
  }
}

self.onmessage = (ev: MessageEvent<PlayRequest>) => {
  const m = ev.data;
  guard(() => {
    switch (m.type) {
      case 'configure': {
        clearTimeout(timer);
        s = new Session(m.config);
        for (const f of m.frozen ?? []) if (s.trainer.model.info.nodes[f]) s.setFrozen(f, true);
        for (const [k, u] of Object.entries(m.ablated ?? {})) s.setAblated(k, u);
        if (m.state) s.trainer.setState(m.state);
        running = !!m.play;
        post({ type: 'info', info: s.info, engine: 'JavaScript reference engine, 64-bit floats, in a Web Worker' });
        send(true);
        if (running) loop();
        break;
      }
      case 'train': s?.setTrain(m.train); break;
      case 'play':
        if (!s || running) break;
        if (s.done) {
          // Continuing past the planned length is allowed: extend it by the same amount.
          s.done = false;
          s.message = null;
          if (s.trainer.epoch >= s.cfg.train.epochs) {
            const train = { ...s.cfg.train, epochs: s.trainer.epoch + s.cfg.train.epochs };
            s.setTrain(train);
            post({ type: 'extended', epochs: train.epochs });
          }
        }
        running = true;
        loop();
        break;
      case 'pause':
        running = false;
        clearTimeout(timer);
        send(false);
        break;
      case 'ack': acked = true; break;
      case 'stepBatch': running = false; s?.stepBatch(); send(false); break;
      case 'stepEpoch': running = false; s?.stepEpoch(); send(false); break;
      case 'reset': running = false; clearTimeout(timer); s?.reset(); send(true); break;
      case 'speed': speed = m.speed; break;
      case 'param': s?.setParam(m.key, m.index, m.value); if (!running) send(false); break;
      case 'ablate': s?.setAblated(m.id, m.units); if (!running) send(false); break;
      case 'freeze': s?.setFrozen(m.id, m.on); if (!running) send(false); break;
      case 'test': if (s) s.testOpen = m.open; if (!running) send(false); break;
      case 'restore':
        if (!s) break;
        s.trainer.setState(m.state);
        s.done = false;
        s.message = null;
        send(false);
        break;
      case 'state': post({ type: 'rpc', rpc: m.rpc, value: s?.trainer.getState() }); break;
      case 'report': post({ type: 'rpc', rpc: m.rpc, value: s?.report(m.split) as SplitReport }); break;
    }
  });
};
