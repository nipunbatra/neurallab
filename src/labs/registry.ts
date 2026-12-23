import { lazy, type ComponentType, type LazyExoticComponent } from 'react';

export interface LabEntry {
  path: string;
  title: string;
  group: string;
  page: LazyExoticComponent<ComponentType>;
}

export const GROUPS = ['Learn', 'Foundations', 'Compare and generalize', 'Deep models', 'Probability and generation', 'Research tools'] as const;

export const LABS: LabEntry[] = [
  { path: 'playground', title: 'Playground', group: 'Learn', page: lazy(() => import('./playground')) },
  { path: 'lessons', title: 'Guided lessons', group: 'Learn', page: lazy(() => import('./lessons')) },
  { path: 'autodiff', title: 'Backpropagation', group: 'Foundations', page: lazy(() => import('./autodiff')) },
  { path: 'optimization', title: 'Optimization', group: 'Foundations', page: lazy(() => import('./optimization')) },
  { path: 'architecture', title: 'Architecture', group: 'Foundations', page: lazy(() => import('./architecture')) },
  { path: 'classical', title: 'Classical methods', group: 'Compare and generalize', page: lazy(() => import('./classical')) },
  { path: 'generalization', title: 'Generalization', group: 'Compare and generalize', page: lazy(() => import('./generalization')) },
  { path: 'evaluation', title: 'Evaluation', group: 'Compare and generalize', page: lazy(() => import('./evaluation')) },
  { path: 'cnn', title: 'Convolutional networks', group: 'Deep models', page: lazy(() => import('./cnn')) },
  { path: 'transformer', title: 'Transformers', group: 'Deep models', page: lazy(() => import('./transformer')) },
  { path: 'sequences', title: 'Sequences and graphs', group: 'Deep models', page: lazy(() => import('./sequences')) },
  { path: 'probability', title: 'Probabilistic modelling', group: 'Probability and generation', page: lazy(() => import('./probability')) },
  { path: 'generative', title: 'Generative models', group: 'Probability and generation', page: lazy(() => import('./generative')) },
  { path: 'representation', title: 'Representations', group: 'Probability and generation', page: lazy(() => import('./representation')) },
  { path: 'experiments', title: 'Experiments', group: 'Research tools', page: lazy(() => import('./experiments')) },
  { path: 'weights', title: 'Weight space', group: 'Research tools', page: lazy(() => import('./weights')) },
  { path: 'verification', title: 'Verification', group: 'Research tools', page: lazy(() => import('./verification')) },
];
