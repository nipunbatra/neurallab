/// <reference lib="webworker" />
import { GAP_DOMAIN, UncertaintyTask, gapData, type EnsembleConfig, type GapConfig, type Prediction } from '../prob/uncertainty';
import { serve } from './loop';

export interface UncertaintyConfig { data: GapConfig; net: EnsembleConfig; passes: number; grid: number }
export type NetPrediction = Prediction & { members: Float64Array[] };
export interface UncertaintySnap { epoch: number; loss: { ensemble: number; dropout: number }; ensemble: NetPrediction; dropout: NetPrediction }

serve<UncertaintyConfig>((c) => {
  const task = new UncertaintyTask(gapData(c.data), c.net);
  const grid = Float64Array.from({ length: c.grid }, (_, i) => GAP_DOMAIN.x0 + (i / (c.grid - 1)) * (GAP_DOMAIN.x1 - GAP_DOMAIN.x0));
  return {
    step: () => task.step(),
    snapshot: (): UncertaintySnap => ({ epoch: task.epoch, loss: task.loss(), ensemble: task.ensemble(grid), dropout: task.mcDropout(grid, c.passes, 1) }),
  };
});
