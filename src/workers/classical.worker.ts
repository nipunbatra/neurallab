/// <reference lib="webworker" />
import { complexityCurve, evaluateMethod, makeBench, type Bench, type MethodId, type Params } from '../classical/catalog';
import type { DataConfig } from '../data/tabular';

export type ClassicalRequest =
  | { type: 'fit'; id: number; data: DataConfig; items: { method: MethodId; params: Params }[]; detail?: boolean; G?: number; test?: boolean }
  | { type: 'curve'; id: number; data: DataConfig; method: MethodId; params: Params; key: string; repeats: number };

let key = '';
let bench: Bench | null = null;
let latest = 0;

self.onmessage = async (e: MessageEvent<ClassicalRequest>) => {
  const m = e.data;
  latest = m.id;
  const post = (v: unknown) => (self as unknown as Worker).postMessage(v);
  // Let any newer request overtake this one before the expensive part starts.
  const superseded = () => new Promise<boolean>((r) => setTimeout(() => r(latest !== m.id), 0));
  try {
    if (await superseded()) return;
    if (m.type === 'curve') {
      post({ id: m.id, curve: complexityCurve(m.data, m.method, m.params, m.key, m.repeats) });
      return;
    }
    const k = JSON.stringify(m.data);
    if (k !== key || !bench) { bench = makeBench(m.data); key = k; }
    post({ id: m.id, bench: { dataset: bench.prep.ds, domain: bench.domain } });
    for (const it of m.items) {
      if (await superseded()) return;
      try {
        post({ id: m.id, fitted: evaluateMethod(bench, it.method, it.params, { detail: m.detail, G: m.G, test: m.test }) });
      } catch (err) {
        post({ id: m.id, failed: it.method, error: (err as Error).message });
      }
    }
    post({ id: m.id, done: true });
  } catch (err) {
    post({ id: m.id, error: (err as Error).message, done: true });
  }
};
