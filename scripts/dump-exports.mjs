// Writes exported code, starting weights and the app's own results for a range of experiments.
// reference/check_exports.py then runs the exports in PyTorch and Keras and compares.
//   node scripts/dump-exports.mjs <folder> && python reference/check_exports.py <folder>
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createServer } from 'vite';

const out = process.argv[2];
if (!out) throw new Error('Name a folder to write to.');
const vite = await createServer({ server: { middlewareMode: true, hmr: false, ws: false }, appType: 'custom', logLevel: 'error', optimizeDeps: { noDiscovery: true } });
try {
  const load = (p) => vite.ssrLoadModule(p);
  const { Session, defaultConfig: d } = await load('/src/nn/session.ts');
  const { toPyTorch } = await load('/src/export/pytorch.ts');
  const { toKeras, kerasNotes, kerasUnsupported } = await load('/src/export/keras.ts');
  const { toTypeScript } = await load('/src/export/typescript.ts');
  const { modelCode } = await load('/src/labs/architecture/Code.tsx');
  const { PRESETS } = await load('/src/architecture/tasks.ts');
  const { makeNode } = await load('/src/nn/layers.ts');
  const { Model } = await load('/src/nn/model.ts');
  const { Tensor, noGrad } = await load('/src/engine/tensor.ts');
  const { RNG } = await load('/src/engine/rng.ts');

  const cfg = (data, net, train = {}, rest = {}) => {
    const { optimizer, ...t } = train;
    return { ...d, ...rest, data: { ...d.data, n: 160, ...data }, net: { ...d.net, ...net }, train: { ...d.train, epochs: 30, ...t, optimizer: { ...d.train.optimizer, ...optimizer } } };
  };
  // Full batches, so the order of examples cannot matter and whole training runs can be compared.
  const full = { batchSize: 1e6 };
  const cases = {
    'adam-binary': cfg({ kind: 'moons' }, { hidden: [8, 8] }, full),
    'adamw-multiclass-layernorm-residual-cosine': cfg({ kind: 'clusters', classes: 4 }, { hidden: [10, 10, 10], activation: 'gelu', norm: 'layer', residual: true }, { ...full, schedule: 'cosine', optimizer: { kind: 'adamw', lr: 0.02, weightDecay: 0.1 } }),
    'momentum-huber-l1': cfg({ kind: 'sinusoid' }, { hidden: [12], activation: 'silu' }, { ...full, l1: 0.001, optimizer: { kind: 'momentum', lr: 0.05 } }, { loss: 'huber' }),
    'rmsprop-gaussian': cfg({ kind: 'heteroscedastic' }, { hidden: [12] }, { ...full, optimizer: { kind: 'rmsprop', lr: 0.003 } }, { loss: 'gaussianNLL' }),
    'nesterov-clipnorm': cfg({ kind: 'circles' }, { hidden: [8, 8], activation: 'leakyRelu' }, { ...full, clip: 'norm', clipLimit: 0.5, optimizer: { kind: 'nesterov', lr: 0.05 } }),
    'sgd-decay-warmup': cfg({ kind: 'xor' }, { hidden: [6], activation: 'softplus' }, { ...full, schedule: 'warmupCosine', optimizer: { kind: 'sgd', lr: 0.5, weightDecay: 0.01 } }),
    'sgd-clipvalue': cfg({ kind: 'xor' }, { hidden: [6], activation: 'softplus' }, { ...full, clip: 'value', clipLimit: 0.05, optimizer: { kind: 'sgd', lr: 0.5 } }),
    'nesterov-batchnorm-clipnorm': cfg({ kind: 'circles' }, { hidden: [8, 8], activation: 'leakyRelu', norm: 'batch' }, { ...full, clip: 'norm', clipLimit: 0.5, optimizer: { kind: 'nesterov', lr: 0.05 } }),
    'sgd-features-minmax-clipvalue-warmup-decay': cfg({ kind: 'xor' }, { hidden: [6], activation: 'softplus' }, { ...full, clip: 'value', clipLimit: 0.05, schedule: 'warmupCosine', optimizer: { kind: 'sgd', lr: 0.5, weightDecay: 0.01 } }, { scaler: 'minmax', features: ['x1', 'x2', 'x1sq', 'x1x2', 'sinx1', 'radius'] }),
    'inverse-elu-sin-frozen-graph': cfg({ kind: 'polynomial' }, {}, { ...full, schedule: 'inverse' }, { graph: { nodes: [makeNode('input', 'x', [], { shape: [1] }), makeNode('dense', 'a', ['x'], { units: 6, activation: 'sin', frozen: true }), makeNode('dense', 'b', ['x'], { units: 5, activation: 'elu' }), makeNode('concat', 'c', ['a', 'b']), makeNode('dense', 'out', ['c'], { units: 1, activation: 'linear' })], output: 'out' } }),
    // Random numbers enter these, so Python can only be compared before training. The TypeScript export must match throughout.
    'random-dropout-jitter-minibatch': cfg({ kind: 'spirals' }, { hidden: [12, 12], dropout: 0.2 }, { batchSize: 16, augment: 0.1, epochs: 8 }),
    'random-early-stopping': cfg({ kind: 'moons', noise: 0.5 }, { hidden: [16, 16], activation: 'relu' }, { batchSize: 32, earlyStopping: true, patience: 4, epochs: 200, optimizer: { lr: 0.03 } }),
  };
  mkdirSync(out, { recursive: true });
  const write = (dir, name, text) => writeFileSync(join(dir, name), text);
  for (const [name, c] of Object.entries(cases)) {
    const dir = join(out, name);
    mkdirSync(dir, { recursive: true });
    const s = new Session(c);
    const job = { title: name, cfg: s.cfg, graph: s.info.graph, loss: s.info.loss, dataset: s.info.dataset };
    write(dir, 'weights.json', JSON.stringify(s.trainer.getState().model));
    const start = [...s.trainer.predict(s.prep.X)];
    write(dir, 'experiment.py', toPyTorch(job));
    write(dir, 'experiment_keras.py', toKeras(job));
    write(dir, 'experiment.ts', toTypeScript(job));
    while (!s.done) s.stepEpoch();
    const report = [0, 1, 2].map((k) => s.evaluate(k).loss);
    write(dir, 'expected.json', JSON.stringify({ kind: 'training', random: name.startsWith('random'), start, end: [...s.trainer.predict(s.prep.X)], losses: report, kerasDrifts: kerasNotes(job).some((n) => /batch variance|clips the weight decay|momentum buffer/.test(n)), message: s.message }));
  }
  const L = 12;
  const extra = {
    lstm: { nodes: [makeNode('input', 'x', [], { shape: [L] }), makeNode('embedding', 'e', ['x'], { vocab: 8, dim: 6 }), makeNode('rnn', 'r', ['e'], { cell: 'lstm', units: 7, returnSequences: true }), makeNode('seqpool', 'p', ['r'], { pool: 'mean' }), makeNode('dense', 'out', ['p'], { units: 2, activation: 'linear' })], output: 'out' },
    'sinusoidal-postnorm': { nodes: [makeNode('input', 'x', [], { shape: [L] }), makeNode('embedding', 'e', ['x'], { vocab: 8, dim: 8 }), makeNode('posenc', 'pe', ['e'], { posKind: 'sinusoidal' }), makeNode('transformer', 't', ['pe'], { heads: 2, ff: 12, causal: true, normFirst: false, activation: 'relu' }), makeNode('seqpool', 'p', ['t'], { pool: 'last' }), makeNode('dense', 'out', ['p'], { units: 1, activation: 'linear' })], output: 'out' },
    'strided-conv': { nodes: [makeNode('input', 'x', [], { shape: [14, 14, 1] }), makeNode('conv2d', 'c1', ['x'], { filters: 5, kernel: 4, stride: 2, padding: 'same', activation: 'relu' }), makeNode('batchnorm', 'n', ['c1']), makeNode('avgpool', 'p', ['n'], { size: 2 }), makeNode('conv2d', 'c2', ['p'], { filters: 4, kernel: 2, stride: 1, padding: 'valid', activation: 'tanh' }), makeNode('globalavgpool', 'g', ['c2']), makeNode('dense', 'out', ['g'], { units: 10, activation: 'linear' })], output: 'out' },
  };
  const shapes = { table: { input: [2], outputs: 1 }, digits: { input: [14, 14, 1], outputs: 10 }, letters: { input: [L], outputs: 1 } };
  const graphs = { ...Object.fromEntries(PRESETS.map((p) => [`preset-${p.id}`, p.build(shapes[p.task])])), ...extra };
  for (const [name, g] of Object.entries(graphs)) {
    const dir = join(out, name);
    mkdirSync(dir, { recursive: true });
    const m = new Model(g, 11);
    const shape = g.nodes.find((n) => n.type === 'input').shape;
    const ids = g.nodes.some((n) => n.type === 'embedding');
    const r = new RNG(5);
    const size = 9 * shape.reduce((a, b) => a * b, 1);
    const X = Float64Array.from({ length: size }, () => (ids ? Math.floor(r.uniform() * 8) : r.normal()));
    // A pass in training mode moves the running statistics away from their defaults.
    noGrad(() => m.forward(new Tensor(X, [9, ...shape]), { training: true }));
    write(dir, 'weights.json', JSON.stringify(m.getState()));
    write(dir, 'model.py', modelCode('pytorch', g, 'x'));
    if (!kerasUnsupported(g).length) write(dir, 'model_keras.py', modelCode('keras', g, 'x'));
    write(dir, 'expected.json', JSON.stringify({ kind: 'model', shape: [9, ...shape], X: [...X], out: [...noGrad(() => m.forward(new Tensor(X, [9, ...shape]))).data] }));
  }
  console.log(`${Object.keys(cases).length} experiments and ${Object.keys(graphs).length} architectures written to ${out}`);
} finally {
  await vite.close();
}
