/** Turns a finished pool job into a stored run. */
import { analyzeGraph } from '../nn/layers';
import type { SessionResult } from '../nn/jobs';
import { graphFor, outputDim, prepare, type LabConfig } from '../nn/session';
import { newId, type Run } from '../store/experiments';
import { architecture, datasetLabel, describe } from '../store/playground';

export const REFERENCE_ENGINE = 'JavaScript reference engine, 64-bit floats, in a Web Worker';

export function toRun(config: LabConfig, r: SessionResult, o: { group?: string; name?: string; lab?: string; note?: string }): Run {
  const p = prepare({ ...config, data: { ...config.data, n: Math.min(config.data.n, 40) } });
  const g = graphFor(config, p.d, outputDim(p.ds.task, p.ds.classes, config.loss));
  return {
    id: newId(), name: o.name ?? describe(config), createdAt: new Date().toISOString(), lab: o.lab ?? 'sweep', group: o.group, note: o.note, config,
    architecture: architecture(g), dataset: datasetLabel(config), seed: config.seed, params: analyzeGraph(g).totalParams, epochs: r.epochs, steps: r.steps, durationMs: r.ms,
    engine: REFERENCE_ENGINE, task: p.ds.task, history: r.history, final: r.final, testOpenedAt: null, message: r.message,
    checkpoints: r.state ? [{ id: newId(), name: `Epoch ${r.state.epoch}`, epoch: r.state.epoch, val: r.final.val, state: r.state }] : [],
  };
}
