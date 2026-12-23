/** Job kinds beyond a plain training session, keyed by name. */
import { computeSlice, type Slice, type SliceConfig } from '../optim/landscape';

export interface JobMap {
  slice: { input: SliceConfig; output: Slice };
}

type Runner<K extends keyof JobMap> = (input: JobMap[K]['input'], tick?: (done: number) => void) => JobMap[K]['output'];

export const JOBS: { [K in keyof JobMap]: Runner<K> } = {
  slice: computeSlice,
};
