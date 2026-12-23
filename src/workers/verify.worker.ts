/// <reference lib="webworker" />
import { CHECKS, runCheck } from '../verify/checks';

const post = (m: unknown) => (self as unknown as Worker).postMessage(m);
self.onmessage = async () => {
  post({ total: CHECKS.length });
  for (const c of CHECKS) {
    post({ outcome: runCheck(c) });
    await new Promise((r) => setTimeout(r));
  }
  post({ done: true });
};
