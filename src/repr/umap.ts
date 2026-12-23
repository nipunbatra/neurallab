/** UMAP through the umap-js package, driven by a seeded generator so that runs repeat. */
import { UMAP } from 'umap-js';
import { RNG } from '../engine/rng';
import type { UmapConfig } from './config';


export class Umap {
  readonly total: number;
  steps = 0;
  private model: UMAP;

  constructor(X: Float64Array, d: number, cfg: UmapConfig) {
    const n = X.length / d;
    const rng = new RNG(`umap${cfg.seed}`);
    this.model = new UMAP({ random: () => rng.next(), nNeighbors: Math.min(cfg.neighbours, n - 1), minDist: cfg.minDist, nEpochs: cfg.epochs });
    this.total = this.model.initializeFit(Array.from({ length: n }, (_, i) => Array.from(X.subarray(i * d, (i + 1) * d))));
  }
  step(): boolean {
    this.steps = this.model.step();
    return this.steps >= this.total;
  }
  get Y(): Float64Array {
    return Float64Array.from(this.model.getEmbedding().flat());
  }
}
