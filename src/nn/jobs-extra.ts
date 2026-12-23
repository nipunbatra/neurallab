/** Job kinds beyond a plain training session, keyed by name. */
import { biasVariance, doubleDescent, shiftCurve, type BiasVarianceInput, type BiasVarianceOutput, type DescentInput, type DescentOutput, type ShiftInput, type ShiftOutput } from '../generalize/jobs';
import { gradientNoise, learnLetters, trainFlow, type FlowInput, type FlowOutput, type LettersInput, type LettersOutput, type NoiseInput, type NoiseOutput } from '../lessons/jobs';
import { computeSlice, type Slice, type SliceConfig } from '../optim/landscape';

export interface JobMap {
  slice: { input: SliceConfig; output: Slice };
  biasVariance: { input: BiasVarianceInput; output: BiasVarianceOutput };
  descent: { input: DescentInput; output: DescentOutput };
  shift: { input: ShiftInput; output: ShiftOutput };
  noise: { input: NoiseInput; output: NoiseOutput };
  letters: { input: LettersInput; output: LettersOutput };
  flow: { input: FlowInput; output: FlowOutput };
}

type Runner<K extends keyof JobMap> = (input: JobMap[K]['input'], tick?: (done: number) => void) => JobMap[K]['output'];

export const JOBS: { [K in keyof JobMap]: Runner<K> } = {
  slice: computeSlice,
  biasVariance,
  descent: doubleDescent,
  shift: shiftCurve,
  noise: gradientNoise,
  letters: learnLetters,
  flow: trainFlow,
};
