/// <reference lib="webworker" />
import { runJob, type Job } from '../nn/jobs';

self.onmessage = (e: MessageEvent<{ id: number; job: Job }>) => {
  const { id, job } = e.data;
  const post = (m: unknown) => (self as unknown as Worker).postMessage(m);
  try {
    post({ id, value: runJob(job, (progress) => post({ id, progress })) });
  } catch (err) {
    post({ id, error: (err as Error).message });
  }
};
