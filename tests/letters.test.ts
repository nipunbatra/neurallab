import { describe, expect, it } from 'vitest';
import { PRESETS, taskShape } from '../src/architecture/tasks';
import { ArchTask } from '../src/architecture/train';
import { defaultConfig } from '../src/nn/session';
import { defaultTrain } from '../src/nn/trainer';

/** Validation accuracy after each epoch on “which vowel came last”. */
async function learn(id: string, epochs: number, examples = 1000): Promise<number[]> {
  const graph = PRESETS.find((p) => p.id === id)!.build(taskShape('letters', defaultConfig));
  const t = await new ArchTask({ graph, task: 'letters', lab: defaultConfig, seed: 1, examples, base: '', train: { ...defaultTrain, epochs, optimizer: { ...defaultTrain.optimizer, kind: 'adam', lr: 0.01 } } }, undefined, null).init();
  while (!(await t.step())) { /* train */ }
  return (await t.snapshot()).history.map((h) => h.valMetric);
}

describe('the letter task separates architectures by whether they use order', () => {
  it('averaging letter vectors stays at chance', async () => { for (const a of (await learn('bag', 6)).slice(1)) expect(Math.abs(a - 0.5)).toBeLessThan(0.1); });
  it('a recurrent network solves it', async () => { const h = await learn('gru', 4); expect(h.at(-1)).toBeGreaterThan(0.95); });
  it('a Transformer block solves it', async () => { const h = await learn('transformer', 5); expect(h.at(-1)).toBeGreaterThan(0.9); });
  it('hand-wired attention solves it', async () => { const h = await learn('attention', 5); expect(h.at(-1)).toBeGreaterThan(0.9); });
});
