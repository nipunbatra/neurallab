/// <reference lib="webworker" />
import { verifyAllBackends } from '../nn/tf/backend';

const post = (m: unknown) => (self as unknown as Worker).postMessage(m);
self.onmessage = () => {
  verifyAllBackends((report) => post({ report })).then(() => post({ done: true }), (e: Error) => post({ error: e.message }));
};
