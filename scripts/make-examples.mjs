// Trains the example experiments with the app's own engine and writes public/examples/experiments.json.
// Run with: node scripts/make-examples.mjs
import { writeFileSync } from 'node:fs';
import { createServer } from 'vite';

const vite = await createServer({ server: { middlewareMode: true, hmr: false, ws: false }, appType: 'custom', logLevel: 'error', optimizeDeps: { noDiscovery: true } });
try {
  const { plan, paramOf, valueLabel } = await vite.ssrLoadModule('/src/experiments/sweep.ts');
  const { toRun } = await vite.ssrLoadModule('/src/experiments/record.ts');
  const { runSession } = await vite.ssrLoadModule('/src/nn/jobs.ts');
  const { defaultConfig: d } = await vite.ssrLoadModule('/src/nn/session.ts');
  const { exportJson } = await vite.ssrLoadModule('/src/store/experiments.ts');
  const base = (data, net, train) => ({ ...d, data: { ...d.data, ...data }, net: { ...d.net, ...net }, train: { ...d.train, ...train } });
  const sets = [
    { group: 'Example: XOR needs hidden units', note: 'Without a hidden layer the network stays near chance. Two units are sometimes enough, depending on the seed.', base: base({ kind: 'xor', n: 300, noise: 0.05 }, { hidden: [4] }, { epochs: 150, optimizer: { ...d.train.optimizer, lr: 0.03 } }), axes: [{ param: 'depth', values: [0, 1] }, { param: 'width', values: [2, 8] }], skip: (v) => v.depth === 0 && v.width === 8, seeds: 4 },
    { group: 'Example: learning rate on spirals', note: 'Too small crawls, too large bounces.', base: base({ kind: 'spirals', n: 400, noise: 0.05, classes: 2 }, { hidden: [16, 16] }, { epochs: 150 }), axes: [{ param: 'lr', values: [0.0003, 0.003, 0.03, 0.3] }], seeds: 3 },
    { group: 'Example: dropout on noisy moons', note: 'Small noisy training set, wide network.', base: base({ kind: 'moons', n: 150, noise: 0.35, labelNoise: 0.1 }, { hidden: [32, 32], activation: 'relu', init: 'heNormal' }, { epochs: 200 }), axes: [{ param: 'dropout', values: [0, 0.4] }], seeds: 4 },
  ];
  const runs = [];
  let i = 0;
  for (const s of sets)
    for (const t of plan(s.base, s.axes, s.seeds)) {
      if (s.skip?.(t.values)) continue;
      const r = runSession({ kind: 'session', config: t.config, state: t.seed === 0, points: 60 });
      const name = Object.entries(t.values).filter(([k]) => !(k === 'width' && t.values.depth === 0)).map(([k, v]) => `${paramOf(k).label.toLowerCase()} ${valueLabel(paramOf(k), v)}`).join(', ');
      const run = toRun(t.config, r, { group: s.group, name: `${name}, seed ${t.config.seed}`, note: s.note, lab: 'example' });
      runs.push({ ...run, id: `example-${String(++i).padStart(2, '0')}`, history: r.history.map((h) => Object.fromEntries(Object.entries(h).map(([k, v]) => [k, typeof v === 'number' && !Number.isInteger(v) ? +v.toPrecision(5) : v]))) });
    }
  writeFileSync('public/examples/experiments.json', exportJson(runs));
  console.log(`${runs.length} runs`);
} finally {
  await vite.close();
}
