/** Page-side entry point for the backend checks. Loads no TensorFlow.js code itself. */
import type { BackendReport } from './types';

export { BACKENDS, TOLERANCE, describeBackend, type BackendName, type BackendReport } from './types';

/** Checks every backend in a worker of its own. `onReport` fires as each one finishes. */
export function runBackendChecks(onReport?: (r: BackendReport) => void, signal?: AbortSignal): Promise<BackendReport[]> {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL('../../workers/backends.worker.ts', import.meta.url), { type: 'module' });
    const out: BackendReport[] = [];
    const end = (f: () => void) => { w.terminate(); f(); };
    signal?.addEventListener('abort', () => end(() => resolve(out)));
    w.onmessage = (e: MessageEvent<{ report?: BackendReport; done?: boolean; error?: string }>) => {
      if (e.data.report) { out.push(e.data.report); onReport?.(e.data.report); }
      if (e.data.done) end(() => resolve(out));
      if (e.data.error) end(() => reject(new Error(e.data.error)));
    };
    w.onerror = (e) => end(() => reject(new Error(e.message || 'The backend check could not start.')));
    w.postMessage(null);
  });
}
