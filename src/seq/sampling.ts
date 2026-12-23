/** Turning next-token logits into a choice: temperature, then top-k, then top-p, in that order. */
import type { RNG } from '../engine/rng';

export interface SampleOptions {
  /** 0 always takes the most likely token. */
  temperature: number;
  /** 0 keeps every token. */
  topK: number;
  /** 1 keeps every token. */
  topP: number;
}

export interface Filtered {
  /** Token ids, most likely first. */
  order: number[];
  /** Probability after temperature, before filtering, in the same order. */
  before: number[];
  /** Probability actually sampled from; zero for removed tokens. */
  after: number[];
  /** What removed each token, or null if it survived. */
  removedBy: ('temperature' | 'top-k' | 'top-p' | null)[];
}

export function filterLogits(logits: ArrayLike<number>, o: SampleOptions): Filtered {
  const V = logits.length;
  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => logits[b] - logits[a] || a - b);
  const removedBy = new Array<Filtered['removedBy'][number]>(V).fill(null);
  const before = new Array<number>(V);
  if (o.temperature <= 0) {
    before.fill(0);
    before[0] = 1;
    removedBy.fill('temperature', 1);
  } else {
    const mx = logits[order[0]];
    let z = 0;
    for (let r = 0; r < V; r++) z += before[r] = Math.exp((logits[order[r]] - mx) / o.temperature);
    for (let r = 0; r < V; r++) before[r] /= z;
  }
  if (o.topK > 0) for (let r = o.topK; r < V; r++) removedBy[r] ??= 'top-k';
  if (o.topP < 1) {
    // Keep the smallest leading set whose probability reaches topP, renormalized after top-k. The first token always stays.
    let mass = 0;
    for (let r = 0; r < V; r++) if (!removedBy[r]) mass += before[r];
    let cum = 0;
    for (let r = 0; r < V; r++) {
      if (removedBy[r]) continue;
      if (r > 0 && cum >= o.topP) removedBy[r] = 'top-p';
      cum += before[r] / mass;
    }
  }
  let kept = 0;
  for (let r = 0; r < V; r++) if (!removedBy[r]) kept += before[r];
  return { order, before, after: before.map((v, r) => (removedBy[r] ? 0 : v / kept)), removedBy };
}

export function sampleFrom(f: Filtered, rng: RNG): number {
  return f.order[rng.categorical(f.after)];
}

/** Kullback–Leibler divergence KL(p‖q) in nats. */
export function kl(p: ArrayLike<number>, q: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < p.length; i++) if (p[i] > 0) s += p[i] * (Math.log(p[i]) - Math.log(Math.max(q[i], 1e-300)));
  return Math.max(0, s);
}
