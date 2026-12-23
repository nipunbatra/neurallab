/** Job kinds beyond a plain training session, keyed by name. */
import { biasVariance, doubleDescent, shiftCurve, type BiasVarianceInput, type BiasVarianceOutput, type DescentInput, type DescentOutput, type ShiftInput, type ShiftOutput } from '../generalize/jobs';
import { computeSlice, type Slice, type SliceConfig } from '../optim/landscape';

export interface JobMap {
  slice: { input: SliceConfig; output: Slice };
  biasVariance: { input: BiasVarianceInput; output: BiasVarianceOutput };
  descent: { input: DescentInput; output: DescentOutput };
  shift: { input: ShiftInput; output: ShiftOutput };
}

type Runner<K extends keyof JobMap> = (input: JobMap[K]['input'], tick?: (done: number) => void) => JobMap[K]['output'];

export const JOBS: { [K in keyof JobMap]: Runner<K> } = {
  slice: computeSlice,
  biasVariance,
  descent: doubleDescent,
  shift: shiftCurve,
};
