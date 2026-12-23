/** Settings and defaults, kept apart from the numerics so that the page does not have to load them. */
export type Method = 'pca' | 'tsne' | 'umap' | 'autoencoder' | 'contrastive';
/** Steps before a run stops by itself. */
export const BUDGET: Record<Method, number> = { pca: 0, tsne: 1000, umap: 400, autoencoder: 2000, contrastive: 1000 };

export interface TsneConfig {
  perplexity: number;
  seed: number;
  /** Starting positions: the first two principal components, scaled down, or random. */
  init: 'pca' | 'random';
  exaggeration: number;
  /** Steps during which attractions are multiplied by the exaggeration. */
  early: number;
}
/** t-SNE needs at least three times as many points as the perplexity. */
export const maxPerplexity = (n: number): number => Math.floor((n - 1) / 3);
export const defaultTsne: TsneConfig = { perplexity: 30, seed: 0, init: 'pca', exaggeration: 12, early: 250 };

export interface UmapConfig { neighbours: number; minDist: number; seed: number; epochs: number }
export const defaultUmap: UmapConfig = { neighbours: 15, minDist: 0.1, seed: 0, epochs: 400 };

export type EncoderKind = 'autoencoder' | 'contrastive' | 'classifier';
export interface AugmentConfig {
  /** 0 leaves points alone, 1 is a strong distortion. */
  strength: number;
  move: boolean;
  noise: boolean;
  erase: boolean;
}
export interface EncoderConfig {
  kind: EncoderKind;
  hidden: number;
  /** Size of the representation. */
  code: number;
  lr: number;
  batch: number;
  seed: number;
  temperature: number;
  augment: AugmentConfig;
}
export const defaultEncoder: EncoderConfig = {
  kind: 'contrastive', hidden: 96, code: 32, lr: 0.002, batch: 96, seed: 1, temperature: 0.2,
  augment: { strength: 0.6, move: true, noise: true, erase: true },
};
export const encoderFor = (kind: EncoderKind): EncoderConfig => ({ ...defaultEncoder, kind, code: kind === 'autoencoder' ? 2 : 32 });
