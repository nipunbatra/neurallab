import type { Method } from '../../repr/config';

export interface MethodInfo {
  label: string;
  idea: string;
  keeps: string;
  loses: string;
  verb: string;
  notes: string[];
}

export const METHODS: Record<Method, MethodInfo> = {
  pca: {
    label: 'PCA', verb: 'Fit',
    idea: 'Projects every point onto the two directions along which the data varies most.',
    keeps: 'Large distances and directions. It is a flat shadow of the data: nothing is stretched, and the axes mean the same everywhere.',
    loses: 'Everything outside the shown plane. Points that overlap here can be far apart in the hidden directions.',
    notes: ['Solved exactly from the covariance matrix, so there is nothing to train and no seed.', 'Coordinates are centred but not rescaled.'],
  },
  tsne: {
    label: 't-SNE', verb: 'Run',
    idea: 'Moves points around the plane until each one has the same near neighbours as in the data.',
    keeps: 'Who is close to whom, up to about the perplexity.',
    loses: 'Cluster sizes, gaps between clusters and overall layout. Dense groups are spread out and loose ones pulled together.',
    notes: ['Exact gradients over all pairs, no Barnes-Hut approximation.', 'Optimizer settings follow scikit-learn: 250 steps with attractions multiplied by 12, then plain descent with momentum and gains.', 'It places only these points. A new point needs a new run.'],
  },
  umap: {
    label: 'UMAP', verb: 'Run',
    idea: 'Builds a graph of nearest neighbours, then lays it out by pulling neighbours together and pushing random pairs apart.',
    keeps: 'Who is close to whom, for the chosen number of neighbours.',
    loses: 'Cluster sizes and most distances between clusters. The minimum distance setting, not the data, decides how tight groups look.',
    notes: ['Uses the umap-js package with a seeded generator.', 'umap-js starts from random positions; the Python version starts from a spectral layout, which makes the overall arrangement more stable.', 'Its loss is sampled and never reported, so the chart shows neighbourhood scores instead.'],
  },
  autoencoder: {
    label: 'Autoencoder', verb: 'Train',
    idea: 'Squeezes each point through a short code and rebuilds it. The code is the representation.',
    keeps: 'Whatever helps rebuild the input on average, such as slant and stroke width of digits.',
    loses: 'Details that cost little reconstruction error, even when they decide the class. Scale and direction of the axes are arbitrary.',
    notes: ['Trained on 3,000 other points without labels. The points shown were never trained on.', 'Fully connected layers, squared error, AdamW.'],
  },
  contrastive: {
    label: 'Contrastive learning', verb: 'Train',
    idea: 'Learns to recognise two distorted views of the same point among many others. No labels are used.',
    keeps: 'What survives the distortions. You choose what counts as the same thing by choosing them.',
    loses: 'Anything the distortions change. With strong rotation, slant disappears from the code.',
    notes: ['InfoNCE loss as in SimCLR, with a projection head that is dropped afterwards.', 'Trained on 3,000 other points. Batches are far smaller than in published work, so there are fewer negatives per step.', 'Fully connected layers instead of a convolutional network.'],
  },
};
export const METHOD_ORDER: Method[] = ['pca', 'tsne', 'umap', 'autoencoder', 'contrastive'];

export const SCORES: { key: 'trust' | 'continuity' | 'knn' | 'precision' | 'silhouette' | 'nmi' | 'ari'; label: string; about: string; labels: boolean }[] = [
  { key: 'trust', label: 'Trustworthiness', about: 'Near on the map means near in the input. Lost by false neighbours.', labels: false },
  { key: 'continuity', label: 'Continuity', about: 'Near in the input stays near on the map. Lost when groups are torn apart.', labels: false },
  { key: 'precision', label: 'Same class among 10 nearest', about: 'Average share of a point’s ten nearest that have its class.', labels: true },
  { key: 'knn', label: 'Nearest-neighbour accuracy', about: 'Classifying each point by a vote of its five nearest.', labels: true },
  { key: 'silhouette', label: 'Silhouette', about: 'From −1 to 1: how much closer points are to their own class than to the next one.', labels: true },
  { key: 'nmi', label: 'k-means NMI', about: 'Agreement between k-means clusters and classes. 1 is identical.', labels: true },
  { key: 'ari', label: 'k-means ARI', about: 'The same comparison over pairs, corrected so that chance gives 0.', labels: true },
];
