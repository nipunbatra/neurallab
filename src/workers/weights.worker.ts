/// <reference lib="webworker" />
import { AdaptTask, type AdaptConfig, type AdaptSnap } from '../weights/adapt';
import { spectrum } from '../weights/ops';
import { PlanTask, type PlanConfig, type PlanModel } from '../weights/plans';
import { serve } from './loop';

export type WeightsConfig = ({ kind: 'train' } & PlanConfig) | ({ kind: 'adapt' } & AdaptConfig);
export interface TrainSnap { epoch: number; total: number; /** Filled once every network has finished. */ models: PlanModel[] }
export type { AdaptSnap };

serve<WeightsConfig>((c) => {
  if (c.kind === 'train') {
    const t = new PlanTask(c);
    return { step: () => t.step(), snapshot: (): TrainSnap => ({ epoch: t.epoch, total: t.total, models: t.epoch >= t.total ? t.models : [] }) };
  }
  const t = new AdaptTask(c);
  return {
    step: () => t.step(),
    call: (name, args) => { if (name === 'state') return t.runners.find((r) => r.method === args[0])!.state(); throw new Error(`Unknown request ${name}`); },
    snapshot: (): AdaptSnap => t.snapshot((key, delta, shape) => Array.from(spectrum(key, { shape, data: Array.from(delta) }).S)),
  };
});
