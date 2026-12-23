/// <reference lib="webworker" />
import { loadDigits } from '../data/digits';
import { makeReprTask, type ReprRun } from '../repr/task';
import { serve } from './loop';

serve<ReprRun>(async (run, busy) => {
  let digits;
  if (run.data.kind === 'digits') { busy('Loading digits'); digits = await loadDigits(run.base); }
  busy('Preparing');
  return makeReprTask(run, digits);
});
