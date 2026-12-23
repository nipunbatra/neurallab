import { HARBOUR } from './corpus';
import type { TransformerConfig } from './transformer-lab';

export const defaultTransformer: TransformerConfig = {
  task: 'text', text: HARBOUR, context: 48, length: 6, modulus: 17, tableShare: 0.7,
  layers: 2, dim: 48, heads: 4, ff: 128, positions: 'learned', normFirst: true, activation: 'gelu', dropout: 0.2, causal: true,
  lr: 0.003, weightDecay: 0.01, decay: 'constant', batch: 16, steps: 2000, seed: 1,
};
