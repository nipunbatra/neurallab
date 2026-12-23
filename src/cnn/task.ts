/**
 * Trains a convolutional network and a dense network side by side on the same images,
 * in the same order, on an accelerated backend. The reference engine then reruns the
 * chosen image with the downloaded weights, so every activation shown is recomputed
 * from the parameters being trained.
 */
import * as tf from '@tensorflow/tfjs-core';
import { RNG } from '../engine/rng';
import { Tensor, noGrad, softmaxRow } from '../engine/tensor';
import { poolImages, type Digits } from '../data/digits';
import type { GraphSpec } from '../nn/layers';
import type { Model, ModelState } from '../nn/model';
import { defaultOptimizer } from '../nn/optim';
import { TfTrainer } from '../nn/tf/trainer';
import type { BackendReport } from '../nn/tf/types';
import { defaultTrain, type TrainConfig } from '../nn/trainer';
import type { LoopTask } from '../workers/loop';
import { shiftImage } from './images';
import { VALIDATION, type CnnConfig, type CnnSnap, type EpochPoint, type Judged, type Scores, type Which } from './config';
import { CLASSES, plan, type Volume } from './net';

const NAMES: Which[] = ['cnn', 'dense'];

export class CnnTask implements LoopTask {
  readonly nets: Record<Which, TfTrainer>;
  private readonly specs: Record<Which, GraphSpec>;
  private readonly size: number;
  private readonly valX: Float32Array;
  private readonly valY: Uint8Array;
  private readonly testX: Float32Array;
  private readonly testY: Uint8Array;
  private readonly counts: number[];
  private readonly valT: tf.Tensor;
  private history: EpochPoint[] = [];
  private judged!: Record<Which, Judged>;
  private now!: Record<Which, Scores>;
  private image: Float32Array;
  private label: number | null;
  private target: number;
  private burst = 1;
  /** The training step at which each network was last scored. */
  private readonly scored: Record<Which, number> = { cnn: -1, dense: -1 };
  private clean: { state: ModelState; scores: Scores } | null = null;
  private test: CnnSnap['test'] = null;

  constructor(readonly cfg: Omit<CnnConfig, 'base'>, digits: Digits, private readonly engine: BackendReport, private readonly tried: BackendReport[]) {
    this.size = cfg.size;
    const P = cfg.size ** 2;
    const shrink = (X: Float32Array) => (cfg.size === 14 ? poolImages(X, 28, 2) : X);
    const order = new RNG(cfg.dataSeed).fork('digits').permutation(digits.trainY.length);
    const pick = (idx: Int32Array) => {
      const X = new Float32Array(idx.length * 784);
      idx.forEach((i, k) => X.set(digits.trainX.subarray(i * 784, (i + 1) * 784), k * 784));
      return { X: shrink(X), y: Uint8Array.from(idx, (i) => digits.trainY[i]) };
    };
    // Validation images are the same whatever the training size, so sizes can be compared fairly.
    const val = pick(order.slice(order.length - VALIDATION));
    const train = pick(order.slice(0, Math.min(cfg.train, order.length - VALIDATION)));
    this.valX = val.X;
    this.valY = val.y;
    this.testX = shrink(digits.testX);
    this.testY = digits.testY;
    this.counts = Array.from({ length: CLASSES }, (_, k) => train.y.reduce((n, v) => n + (v === k ? 1 : 0), 0));
    const p = plan(cfg.net, cfg.size, cfg.denseWidth);
    if (!p.info.ok) throw new Error(p.info.errors[0].message);
    this.specs = { cnn: p.cnn, dense: p.dense };
    const t: TrainConfig = { ...defaultTrain, batchSize: cfg.batchSize, epochs: cfg.epochs, seed: cfg.seed, optimizer: { ...defaultOptimizer, kind: cfg.optimizer, lr: cfg.lr } };
    const data = { X: train.X, y: train.y, n: train.y.length, shape: [cfg.size, cfg.size, 1] };
    this.nets = { cnn: new TfTrainer(p.cnn, cfg.seed, 'crossEntropy', data, t), dense: new TfTrainer(p.dense, cfg.seed, 'crossEntropy', data, t) };
    this.valT = tf.tensor(this.valX, [VALIDATION, cfg.size, cfg.size, 1]);
    this.target = cfg.epochs;
    this.image = this.valX.slice(0, P);
    this.label = this.valY[0];
  }

  async init(): Promise<this> {
    await this.evaluate();
    this.history.push({ epoch: 0, train: { cnn: NaN, dense: NaN }, val: this.now });
    return this;
  }

  private async judge(which: Which, X: tf.Tensor | Float32Array, y: ArrayLike<number>): Promise<Scores & Judged> {
    const out = await this.nets[which].predict(X);
    const n = y.length;
    const p = new Float64Array(CLASSES);
    const pred = new Uint8Array(n);
    const confidence = new Float32Array(n);
    let loss = 0;
    let ok = 0;
    for (let i = 0; i < n; i++) {
      softmaxRow(out.subarray(i * CLASSES, (i + 1) * CLASSES), 0, CLASSES, p);
      let b = 0;
      for (let k = 1; k < CLASSES; k++) if (p[k] > p[b]) b = k;
      pred[i] = b;
      confidence[i] = p[b];
      if (b === y[i]) ok++;
      loss -= Math.log(Math.max(p[y[i]], 1e-30)) / n;
    }
    return { loss, accuracy: ok / n, pred, confidence };
  }

  private async evaluate(only: Which[] = NAMES): Promise<void> {
    const now = { ...this.now };
    const judged = { ...this.judged };
    for (const w of only) {
      const { loss, accuracy, pred, confidence } = await this.judge(w, this.valT, this.valY);
      now[w] = { loss, accuracy };
      judged[w] = { pred, confidence };
    }
    for (const w of only) this.scored[w] = this.nets[w].step;
    this.now = now;
    this.judged = judged;
  }

  /** Scores whatever has been trained since the last measurement, so the numbers on the page belong to the current weights. */
  async rest(): Promise<void> {
    const old = NAMES.filter((w) => this.scored[w] !== this.nets[w].step);
    if (old.length) await this.evaluate(old);
  }

  private advance(): void {
    // Once training continues, hand edits are part of the run and can no longer be taken back.
    this.clean = null;
    for (const w of NAMES) this.nets[w].stepBatch();
  }

  /** Trains a burst of batches sized to take about 30 ms, then waits for the device to catch up. */
  async step(): Promise<boolean> {
    const { cnn } = this.nets;
    // Pressing train after the end asks for as many epochs again.
    if (cnn.epoch >= this.target) this.target += this.cfg.epochs;
    const e = cnn.epoch;
    const t0 = performance.now();
    let k = 0;
    do { this.advance(); k++; } while (k < this.burst && cnn.epoch === e);
    await cnn.settle();
    const ms = (performance.now() - t0) / k;
    this.burst = Math.max(1, Math.min(64, Math.round(30 / Math.max(ms, 0.1))));
    if (cnn.epoch !== e) await this.closeEpoch();
    return cnn.epoch >= this.target;
  }

  private async closeEpoch(): Promise<void> {
    const train = { cnn: await this.nets.cnn.takeLoss(), dense: await this.nets.dense.takeLoss() };
    await this.evaluate();
    this.history.push({ epoch: this.nets.cnn.epoch, train, val: this.now });
  }

  /** Reruns the current image through one network with the reference engine. */
  private look(m: Model, volumes?: Record<string, Volume>): Float32Array {
    const x = new Tensor(Float64Array.from(this.image), [1, this.size, this.size, 1]);
    const out = noGrad(() => m.forward(x, {
      hook: volumes && ((id, site, t) => {
        const type = m.info.nodes[id].type;
        if (site === 'out' || (site === 'pre' && type === 'conv2d')) volumes[site === 'pre' ? `${id}:pre` : id] = { shape: t.shape.slice(1), data: Float32Array.from(t.data) };
      }),
    }));
    const p = new Float64Array(CLASSES);
    softmaxRow(out.data, 0, CLASSES, p);
    return Float32Array.from(p);
  }

  async snapshot(full: boolean): Promise<CnnSnap> {
    const { cnn, dense } = this.nets;
    const volumes: Record<string, Volume> = {};
    const probs = { cnn: this.look(await cnn.sync(), volumes), dense: this.look(await dense.sync()) };
    return {
      ...(full ? { static: { specs: this.specs, size: this.size, engine: this.engine, tried: this.tried, valX: Uint8Array.from(this.valX, (v) => Math.round(v * 255)), valY: this.valY, trainCounts: this.counts } } : {}),
      epoch: cnn.epoch, step: cnn.step, progress: cnn.cursor / cnn.data.n, history: this.history.slice(), now: this.now, judged: this.judged, image: this.image, label: this.label, probs, volumes,
      params: Object.fromEntries([...cnn.host.params.values()].map((p) => [p.key, { shape: p.tensor.shape, data: Float32Array.from(p.tensor.data) }])),
      buffers: Object.fromEntries([...cnn.host.buffers].map(([k, v]) => [k, Float32Array.from(v)])), before: this.clean?.scores ?? null, test: this.test,
    };
  }

  async call(name: string, args: unknown[]): Promise<unknown> {
    const { cnn } = this.nets;
    switch (name) {
      case 'batch': {
        const e = cnn.epoch;
        this.advance();
        if (cnn.epoch !== e) await this.closeEpoch();
        await this.rest();
        return null;
      }
      case 'image': {
        const [px, label] = args as [Float32Array, number | null];
        if (px.length !== this.size ** 2) throw new Error('The image does not match the input size.');
        this.image = px;
        this.label = label;
        return null;
      }
      case 'weights': {
        const [key, changes] = args as [string, [number, number][]];
        await cnn.sync();
        if (!this.clean) await this.rest();
        this.clean ??= { state: cnn.host.getState(), scores: this.now.cnn };
        const p = cnn.host.params.get(key)!.tensor;
        for (const [i, v] of changes) p.data[i] = v;
        cnn.push();
        await this.evaluate(['cnn']);
        return null;
      }
      case 'undo':
        if (this.clean) {
          cnn.host.setState(this.clean.state);
          cnn.push();
          this.clean = null;
          await this.evaluate(['cnn']);
        }
        return null;
      case 'shift': {
        // Accuracy of both networks when every validation image moves by whole pixels.
        const [dx, dy] = args as [number, number];
        const n = this.engine.name === 'cpu' ? 200 : VALIDATION;
        const P = this.size ** 2;
        const X = new Float32Array(n * P);
        for (let i = 0; i < n; i++) shiftImage(this.valX, this.size, dx, dy, X, i * P, i * P);
        const y = this.valY.subarray(0, n);
        const x = tf.tensor(X, [n, this.size, this.size, 1]);
        try {
          return { n, step: cnn.step, cnn: (await this.judge('cnn', x, y)).accuracy, dense: (await this.judge('dense', x, y)).accuracy };
        } finally {
          x.dispose();
        }
      }
      case 'test': {
        const x = tf.tensor(this.testX, [this.testY.length, this.size, this.size, 1]);
        const score = async (w: Which): Promise<Scores> => { const { loss, accuracy } = await this.judge(w, x, this.testY); return { loss, accuracy }; };
        this.test = { epoch: cnn.epoch, n: this.testY.length, edited: !!this.clean, scores: { cnn: await score('cnn'), dense: await score('dense') } };
        x.dispose();
        return this.test;
      }
      default: throw new Error(`Unknown request ${name}`);
    }
  }

  dispose(): void {
    this.nets.cnn.dispose();
    this.nets.dense.dispose();
    this.valT.dispose();
  }
}
