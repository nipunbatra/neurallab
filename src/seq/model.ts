/** The Transformer lab's network, expressed as the same GraphSpec every other lab uses. */
import type { Activation, GraphSpec, NodeSpec } from '../nn/layers';

export interface ArchConfig {
  layers: number;
  dim: number;
  heads: number;
  ff: number;
  positions: 'none' | 'sinusoidal' | 'learned';
  normFirst: boolean;
  activation: Activation;
  dropout: number;
  causal: boolean;
}

export const blockId = (l: number): string => `block${l + 1}`;

/** Token ids → embedding → positions → blocks → (final norm) → one logit per token. */
export function transformerGraph(a: ArchConfig, vocab: number, context: number): GraphSpec {
  const nodes: NodeSpec[] = [
    { id: 'tokens', type: 'input', inputs: [], shape: [context] },
    { id: 'embed', type: 'embedding', inputs: ['tokens'], vocab, dim: a.dim },
  ];
  let last = 'embed';
  if (a.positions !== 'none') {
    nodes.push({ id: 'positions', type: 'posenc', inputs: [last], posKind: a.positions });
    last = 'positions';
  }
  for (let l = 0; l < a.layers; l++) {
    nodes.push({
      id: blockId(l), type: 'transformer', inputs: [last], heads: a.heads, ff: a.ff, activation: a.activation, causal: a.causal, normFirst: a.normFirst, rate: a.dropout,
    });
    last = blockId(l);
  }
  if (a.normFirst) {
    nodes.push({ id: 'norm', type: 'layernorm', inputs: [last] });
    last = 'norm';
  }
  nodes.push({ id: 'logits', type: 'dense', inputs: [last], units: vocab, activation: 'linear' });
  return { nodes, output: 'logits' };
}
