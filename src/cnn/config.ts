/** Settings and message shapes shared by the page and the worker. Loads no engine code. */
import type { GraphSpec } from '../nn/layers';
import type { OptimizerKind } from '../nn/optim';
import type { BackendName, BackendReport } from '../nn/tf/types';
import { defaultNet, type CnnNet, type Volume } from './net';

export interface CnnConfig {
  /** Where the page lives, so the worker can find the image file. */
  base: string;
  engine: BackendName | 'auto';
  size: 28 | 14;
  train: number;
  dataSeed: number;
  net: CnnNet;
  /** Hidden units of the dense network; 0 matches the parameter count of the convolutional one. */
  denseWidth: number;
  seed: number;
  optimizer: OptimizerKind;
  lr: number;
  batchSize: number;
  epochs: number;
}

export const defaultCnnConfig: Omit<CnnConfig, 'base'> = {
  engine: 'auto', size: 28, train: 3000, dataSeed: 1, net: defaultNet, denseWidth: 0, seed: 1, optimizer: 'adam', lr: 0.004, batchSize: 32, epochs: 12,
};

export const VALIDATION = 1000;
export type Which = 'cnn' | 'dense';

export interface Scores { loss: number; accuracy: number }
export interface EpochPoint { epoch: number; train: Record<Which, number>; val: Record<Which, Scores> }
export interface Judged { pred: Uint8Array; confidence: Float32Array }

export interface CnnStatic {
  specs: Record<Which, GraphSpec>;
  size: number;
  engine: BackendReport;
  tried: BackendReport[];
  valX: Uint8Array;
  valY: Uint8Array;
  trainCounts: number[];
}

export interface CnnSnap {
  static?: CnnStatic;
  epoch: number;
  step: number;
  /** Position inside the epoch, from 0 to 1. */
  progress: number;
  history: EpochPoint[];
  now: Record<Which, Scores>;
  judged: Record<Which, Judged>;
  /** The image fed to both networks for the values below. */
  image: Float32Array;
  label: number | null;
  probs: Record<Which, Float32Array>;
  /** Output of every CNN layer, plus `<id>:pre` before the activation of convolutions. */
  volumes: Record<string, Volume>;
  params: Record<string, Volume>;
  /** Running mean and variance of batch norm layers. */
  buffers: Record<string, Float32Array>;
  /** Scores from before the first hand edit of a kernel, until training moves on. */
  before: Scores | null;
  test: { epoch: number; n: number; edited: boolean; scores: Record<Which, Scores> } | null;
}
