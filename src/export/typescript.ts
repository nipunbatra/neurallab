import rngSrc from '../engine/rng.ts?raw';
import tensorSrc from '../engine/tensor.ts?raw';
import layersSrc from '../nn/layers.ts?raw';
import modelSrc from '../nn/model.ts?raw';
import optimSrc from '../nn/optim.ts?raw';
import trainerSrc from '../nn/trainer.ts?raw';
import { lit, wrap, type ExportJob } from './common';
import { applyScaler, featurize, fitScaler, indicesOf, take, takeRows } from '../data/tabular';

export const ENGINE_SOURCES: [string, string][] = [
  ['rng', rngSrc], ['tensor', tensorSrc], ['layers', layersSrc], ['model', modelSrc], ['optim', optimSrc], ['trainer', trainerSrc],
];

/** Joins modules into one file by dropping their imports of each other. */
export function bundle(sources: [string, string][]): string {
  return sources
    .map(([name, src]) => `// ---- ${name} ${'-'.repeat(66 - name.length)}\n\n${src.replace(/^import[\s\S]*?from\s+'[^']+';\n/gm, '').trim()}\n`)
    .join('\n');
}

/**
 * A single dependency-free file holding NeuralLab's own engine and this
 * experiment. Because it is the same code and the same generators, it
 * reproduces the browser run exactly.
 */
export function toTypeScript(job: ExportJob, sources = ENGINE_SOURCES): string {
  const { cfg, dataset: ds, graph } = job;
  const f = featurize(ds.X, ds.d, cfg.features);
  const idx = [0, 1, 2].map((s) => indicesOf(ds, s as 0 | 1 | 2));
  const Z = applyScaler(fitScaler(cfg.scaler, takeRows(f.X, f.d, idx[0]), f.d), f.X);
  const cls = ds.task === 'classification';
  const part = (k: number, name: string) => `  ${name}: {
    X: Float64Array.of(
${wrap(Array.from(takeRows(Z, f.d, idx[k]), lit), '      ')}
    ),
    y: Float64Array.of(
${wrap(Array.from(take(ds.y, idx[k]), lit), '      ')}
    ),
  },`;
  return `/**
 * ${job.title}
 *
 * Exported from NeuralLab. One self-contained TypeScript file: the engine,
 * the data (features computed and scaled with training statistics) and the
 * experiment. Run it with Node 22.18 or newer, no packages needed:
 *
 *     node experiment.ts
 *
 * It uses the same generators and the same arithmetic as the browser, so the
 * losses it prints match the browser's.
 */

${bundle(sources)}
// ---- experiment --------------------------------------------------------

const data = {
${part(0, 'train')}
${part(1, 'validation')}
${part(2, 'test')}
};

const graph: GraphSpec = ${JSON.stringify(graph, null, 2)};

const config: TrainConfig = ${JSON.stringify(cfg.train, null, 2)};

const model = new Model(graph, ${cfg.seed});
const trainer = new Trainer(model, '${job.loss}', { ...data.train, n: data.train.y.length, shape: [${f.d}] }, config);

function evaluate(part: { X: Float64Array; y: Float64Array }): string {
  const n = part.y.length;
  if (n === 0) return 'no rows';
  const out = trainer.predict(part.X);
  const loss = trainer.evalLoss(part.X, part.y);
${cls ? `  const p = toProbabilities(out, n, ${ds.classes});
  let ok = 0;
  for (let i = 0; i < n; i++) {
    let b = 0;
    for (let k = 1; k < ${ds.classes}; k++) if (p[i * ${ds.classes} + k] > p[i * ${ds.classes} + b]) b = k;
    if (b === part.y[i]) ok++;
  }
  return \`loss \${loss.toFixed(6)}  accuracy \${(ok / n).toFixed(4)}\`;` : `  const w = out.length / n;
  let se = 0;
  for (let i = 0; i < n; i++) se += (out[i * w] - part.y[i]) ** 2 / n;
  return \`loss \${loss.toFixed(6)}  rmse \${Math.sqrt(se).toFixed(4)}\`;`}
}

let best = { val: Infinity, epoch: 0, state: trainer.getState() };
for (let epoch = 1; epoch <= config.epochs; epoch++) {
  trainer.stepEpoch();
  const val = data.validation.y.length ? trainer.evalLoss(data.validation.X, data.validation.y) : NaN;
  if (val < best.val - 1e-6) best = { val, epoch, state: config.earlyStopping ? trainer.getState() : best.state };
  if (epoch % Math.max(1, Math.floor(config.epochs / 10)) === 0) console.log(\`epoch \${epoch}  train \${evaluate(data.train)}\`);
  if (config.earlyStopping && epoch - best.epoch >= config.patience && Number.isFinite(best.val)) {
    trainer.setState(best.state);
    console.log(\`stopped early at epoch \${epoch}, restored epoch \${best.epoch}\`);
    break;
  }
}
for (const [name, part] of Object.entries(data)) console.log(name.padEnd(11), evaluate(part));
`;
}
