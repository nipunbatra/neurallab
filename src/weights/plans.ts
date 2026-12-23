/** Ways to train a small family of related networks, one epoch at a time. */
import type { LabConfig } from '../nn/session';
import { Session } from '../nn/session';
import { Model, type ModelState } from '../nn/model';
import { Trainer } from '../nn/trainer';

export type PlanKind = 'seeds' | 'branch' | 'halves' | 'path';
export const PLANS: { value: PlanKind; label: string; about: string }[] = [
  { value: 'seeds', label: 'Different random starts', about: 'Same data and design, different initial weights and batch order.' },
  { value: 'branch', label: 'One start, then apart', about: 'Trained together at first, then continued separately with different batch orders.' },
  { value: 'halves', label: 'Two specialists', about: 'A shared base, then one copy continues on the left half of the data and one on the right.' },
  { value: 'path', label: 'Snapshots of one run', about: 'The same network at evenly spaced moments of the second half of training.' },
];
export interface PlanConfig {
  config: LabConfig;
  plan: PlanKind;
  /** Networks to end up with, for `seeds`, `branch` and `path`. */
  count: number;
  /** Share of training done together before the split, for `branch` and `halves`. */
  shared: number;
}
export interface PlanModel { name: string; config: LabConfig; state: ModelState; epoch: number; note: string }

export class PlanTask {
  readonly models: PlanModel[] = [];
  epoch = 0;
  readonly total: number;
  private active: { name: string; note: string; config: LabConfig; t: Trainer }[] = [];
  private readonly split: number;
  constructor(readonly cfg: PlanConfig) {
    const { config, plan, count } = cfg;
    this.total = config.train.epochs;
    this.split = Math.max(0, Math.min(this.total - 1, Math.round(cfg.shared * this.total)));
    if (plan === 'seeds')
      this.active = Array.from({ length: count }, (_, i) => {
        const c = { ...config, seed: config.seed + i, train: { ...config.train, seed: config.train.seed + i } };
        return { name: `Seed ${c.seed}`, note: `Random start ${c.seed}`, config: c, t: new Session(c).trainer };
      });
    else this.active = [{ name: plan === 'path' ? 'Run' : 'Base', note: '', config, t: new Session(config).trainer }];
  }
  private keep(a: { name: string; note: string; config: LabConfig; t: Trainer }): void {
    this.models.push({ name: a.name, note: a.note, config: a.config, state: a.t.model.getState(), epoch: this.epoch });
  }
  private branch(): void {
    const { config, plan, count } = this.cfg;
    const base = this.active[0];
    this.keep({ ...base, note: `The shared start, after ${this.epoch} epochs` });
    const start = base.t.getState();
    const { data, loss } = base.t;
    const w = data.shape[0];
    const xs = Array.from({ length: data.n }, (_, i) => data.X[i * w]).sort((a, b) => a - b);
    const mid = xs[data.n >> 1];
    const part = (left: boolean) => {
      const ix = Array.from({ length: data.n }, (_, i) => i).filter((i) => data.X[i * w] < mid === left);
      const X = new Float64Array(ix.length * w);
      ix.forEach((i, j) => X.set(data.X.subarray(i * w, (i + 1) * w), j * w));
      return { X, y: Float64Array.from(ix, (i) => data.y[i]), n: ix.length, shape: data.shape };
    };
    this.active = Array.from({ length: plan === 'halves' ? 2 : count }, (_, i) => {
      const train = { ...config.train, seed: config.train.seed + 101 + i };
      // A fresh trainer draws its own batch order. The optimizer starts clean, as in ordinary fine-tuning.
      const t = new Trainer(Model.fromState(base.t.model.spec, start.model), loss, plan === 'halves' ? part(i === 0) : data, train);
      return plan === 'halves'
        ? { name: i === 0 ? 'Left specialist' : 'Right specialist', note: `Continued on the ${i === 0 ? 'left' : 'right'} half of the training data`, config, t }
        : { name: `Branch ${i + 1}`, note: `Continued with batch order ${train.seed}`, config, t };
    });
  }
  /** One epoch for every network still training. */
  step(): boolean {
    const { plan, count } = this.cfg;
    if (this.epoch >= this.total) return true;
    if ((plan === 'branch' || plan === 'halves') && this.models.length === 0 && this.epoch >= this.split) this.branch();
    for (const a of this.active) a.t.stepEpoch();
    this.epoch++;
    if (plan === 'path') {
      const first = Math.ceil(this.total / 2);
      const marks = Array.from({ length: count }, (_, i) => Math.round(first + (i * (this.total - first)) / Math.max(1, count - 1)));
      if (marks.includes(this.epoch)) this.keep({ ...this.active[0], name: `Epoch ${this.epoch}`, note: `Snapshot at epoch ${this.epoch}` });
    } else if (this.epoch >= this.total) for (const a of this.active) this.keep(a);
    return this.epoch >= this.total;
  }
}
