import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { pca } from '../src/classical';
import { parseDigits } from '../src/data/digits';
import { RNG } from '../src/engine/rng';
import { Tensor, numericalGradient } from '../src/engine/tensor';
import { defaultReprData, makeReprData, type ReprData } from '../src/repr/data';
import { defaultEncoder, defaultTsne, defaultUmap } from '../src/repr/config';
import { Encoder, augment, infoNCE, normalize } from '../src/repr/encoders';
import { Space, alignTo, ari, classGeometry, continuity, cosineMatrix, knnAccuracy, nmi, planar, precisionAtK, rankCorrelation, score, silhouette, trustworthiness } from '../src/repr/metrics';
import { Tsne, affinities, conditionals, klGradient } from '../src/repr/tsne';
import { Umap } from '../src/repr/umap';
import { gunzipSync } from 'node:zlib';
import { close, fixture } from './helpers';

const m = fixture('repr-metrics');
const X = Float64Array.from(m.X as number[]);
const Z = Float64Array.from(m.Z as number[]);
const SX = new Space(X, m.d);
const SZ = new Space(Z, 2);
const raw = readFileSync(new URL('../public/data/digits.bin', import.meta.url));
const digits = parseDigits(new Uint8Array(raw[0] === 0x1f ? gunzipSync(raw) : raw));
const clusters = (o = {}): ReprData => makeReprData({ ...defaultReprData, kind: 'clusters', n: 200, ...o });

describe('scores match scikit-learn', () => {
  it('silhouette', () => {
    expect(silhouette(SX, m.y)).toBeCloseTo(m.silhouetteX, 10);
    expect(silhouette(SZ, m.y)).toBeCloseTo(m.silhouetteZ, 10);
  });
  it('NMI and ARI', () => {
    expect(nmi(m.y, m.other)).toBeCloseTo(m.nmi, 10);
    expect(ari(m.y, m.other)).toBeCloseTo(m.ari, 10);
    expect(ari(m.y, m.y)).toBe(1);
    expect(nmi(m.y, (m.y as number[]).map((v) => (v + 1) % 3))).toBeCloseTo(1, 12);
  });
  it('trustworthiness and continuity', () => {
    expect(trustworthiness(SX, SZ, 5)).toBeCloseTo(m.trust5, 10);
    expect(trustworthiness(SX, SZ, 10)).toBeCloseTo(m.trust10, 10);
    expect(continuity(SX, SZ, 10)).toBeCloseTo(m.continuity10, 10);
    expect(trustworthiness(SX, SX, 10)).toBe(1);
  });
  it('precision among neighbours and leave-one-out kNN accuracy', () => {
    expect(precisionAtK(SZ, m.y, 10)).toBeCloseTo(m.precision10, 10);
    expect(knnAccuracy(SZ, m.y, 5)).toBeCloseTo(m.knn5, 10);
  });
  it('random labels score near zero after correction for chance', () => {
    const r = new RNG(3);
    const a = Array.from({ length: 2000 }, () => r.int(4));
    const b = Array.from({ length: 2000 }, () => r.int(4));
    expect(Math.abs(ari(a, b))).toBeLessThan(0.01);
  });
});

describe('exact t-SNE', () => {
  const f = fixture('repr-tsne');
  const n = m.n as number;
  it('finds bandwidths with the requested perplexity', () => {
    const { P } = conditionals(SX.D, n, 15);
    for (let i = 0; i < n; i++) {
      let H = 0;
      for (let j = 0; j < n; j++) if (P[i * n + j] > 0) H -= P[i * n + j] * Math.log(P[i * n + j]);
      expect(Math.exp(H)).toBeCloseTo(15, 6);
    }
  });
  it('matches the affinities, KL divergence and gradient of scikit-learn', () => {
    const P = affinities(SX.D, n, f.perplexity);
    expect(P.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    // scikit-learn stops its search at an entropy tolerance of 1e-5 in single precision.
    P.forEach((p, i) => expect(Math.abs(p - f.P[i])).toBeLessThan(2e-7));
    const { kl, grad } = klGradient(Float64Array.from(f.P as number[]), Float64Array.from(f.Y as number[]), n);
    expect(kl).toBeCloseTo(f.kl, 8);
    close(grad, f.grad, 1e-9);
  });
  it('has a gradient that agrees with finite differences', () => {
    const P = affinities(SX.D, n, 10);
    const Y = Float64Array.from(f.Y as number[]);
    const { grad } = klGradient(P, Y, n);
    for (const i of [0, 7, 58, 121]) {
      const h = 1e-5;
      const at = (e: number) => { const q = Y.slice(); q[i] += e; return klGradient(P, q, n).kl; };
      expect(grad[i]).toBeCloseTo((at(h) - at(-h)) / (2 * h), 7);
    }
  });
  it('follows the optimizer of scikit-learn step by step', () => {
    const t = new Tsne(SX.D, { ...defaultTsne, perplexity: 15, early: 0 }, null);
    t.P = Float64Array.from(f.P as number[]);
    t.Y.set(f.Y as number[]);
    t.lr = 50;
    for (let i = 0; i < 60; i++) t.step();
    close(t.Y, f.after60, 1e-6);
  });
  it('ends at KL divergences like those of scikit-learn', () => {
    // Full runs amplify rounding differences and land in different local optima, so compare the spread over seeds.
    const theirs = f.finals.filter((q: { init: string }) => q.init === 'random').map((q: { kl: number }) => q.kl) as number[];
    const ours = theirs.map((_, seed) => { const t = new Tsne(SX.D, { ...defaultTsne, perplexity: 15, init: 'random', seed }, null); for (let i = 0; i < 1000; i++) t.step(); return t.kl; });
    const avg = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
    expect(Math.abs(avg(ours) - avg(theirs))).toBeLessThan(0.03);
  });
  it('repeats exactly for one seed and changes with another', () => {
    const run = (seed: number) => { const t = new Tsne(SX.D, { ...defaultTsne, init: 'random', seed }, null); for (let i = 0; i < 60; i++) t.step(); return Array.from(t.Y); };
    expect(run(2)).toEqual(run(2));
    expect(run(2)).not.toEqual(run(3));
  });
});

describe('UMAP', () => {
  it('is reproducible from its seed and keeps neighbourhoods', () => {
    const data = clusters();
    const run = (seed: number) => { const u = new Umap(data.X, data.d, { ...defaultUmap, seed, epochs: 200 }); while (!u.step()); return u.Y; };
    const a = run(1);
    expect(Array.from(run(1))).toEqual(Array.from(a));
    expect(Array.from(run(2))).not.toEqual(Array.from(a));
    const S = new Space(data.X, data.d);
    expect(trustworthiness(S, new Space(a, 2), 10)).toBeGreaterThan(0.85);
  }, 30000);
});

describe('learned encoders', () => {
  const gradOf = (loss: () => Tensor, params: { key: string; tensor: Tensor }[]) => {
    params.forEach((p) => p.tensor.zeroGrad());
    loss().backward();
    for (const p of params) {
      const want = numericalGradient(() => loss().item(), p.tensor, 1e-5);
      close(p.tensor.grad as Float64Array, want, 1e-6);
    }
  };
  it('InfoNCE equals its definition', () => {
    const r = new RNG(5);
    const z = new Tensor(Float64Array.from({ length: 6 * 3 }, () => r.normal()), [6, 3]);
    const u = Array.from({ length: 6 }, (_, i) => { const v = Array.from(z.data.slice(3 * i, 3 * i + 3)); const s = Math.hypot(...v); return v.map((q) => q / s); });
    const sim = (i: number, j: number) => Math.exp(u[i].reduce((s, q, k) => s + q * u[j][k], 0) / 0.3);
    let want = 0;
    for (let i = 0; i < 6; i++) { let all = 0; for (let j = 0; j < 6; j++) if (j !== i) all += sim(i, j); want -= Math.log(sim(i, i ^ 1) / all) / 6; }
    expect(infoNCE(z, 0.3).item()).toBeCloseTo(want, 9);
    expect(Math.hypot(...normalize(z).data.slice(0, 3))).toBeCloseTo(1, 9);
  });
  it.each(['contrastive', 'autoencoder', 'classifier'] as const)('%s loss has the right gradient', (kind) => {
    const data = clusters({ dims: 4, clusters: 3 });
    const e = new Encoder({ ...defaultEncoder, kind, hidden: 5, code: 3 }, data.trainX, data.trainY, 4, 3, null);
    const B = data.trainX.slice(0, 8 * 4);
    gradOf(() => e.loss(B, data.trainY.subarray(0, 8)), e.params);
  });
  it('augmentation keeps images in range, changes them, and is off at zero strength', () => {
    const data = makeReprData({ ...defaultReprData, n: 20 }, digits);
    const x = data.X.slice(0, 196);
    const sd = new Float64Array(196).fill(0.3);
    const v = augment(x, 14, sd, defaultEncoder.augment, new RNG(1));
    expect(Math.min(...v)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...v)).toBeLessThanOrEqual(1);
    expect(Array.from(v)).not.toEqual(Array.from(x));
    close(augment(x, 14, sd, { strength: 0, move: true, noise: true, erase: false }, new RNG(1)), x, 1e-12);
  });
  it('contrastive training without labels improves neighbours over the untrained encoder', () => {
    const data = makeReprData({ ...defaultReprData, n: 300 }, digits);
    const e = new Encoder({ ...defaultEncoder, batch: 64 }, data.trainX, data.trainY, 196, 10, 14);
    const at = () => { const f = e.features(data.X); return precisionAtK(new Space(f.data, f.dim), data.y, 10); };
    const before = at();
    for (let i = 0; i < 250; i++) e.step();
    expect(at()).toBeGreaterThan(before + 0.03);
    expect(e.losses.loss.at(-1)!).toBeLessThan(e.losses.loss[0]);
  }, 60000);
  it('classifier layers separate the classes more and more', () => {
    const data = makeReprData({ ...defaultReprData, n: 300 }, digits);
    const e = new Encoder({ ...defaultEncoder, kind: 'classifier' }, data.trainX, data.trainY, 196, 10, 14);
    for (let i = 0; i < 300; i++) e.step();
    const L = e.layers(data.X);
    expect(L.map((l) => l.name)).toEqual(['Input', 'Layer 1', 'Layer 2', 'Layer 3', 'Class scores']);
    const s = L.map((l) => silhouette(new Space(l.data, l.dim), data.y));
    expect(s[4]).toBeGreaterThan(s[0] + 0.15);
    expect(e.accuracy(data.X, data.y)).toBeGreaterThan(0.85);
  }, 60000);
});

describe('data and geometry', () => {
  it('shows balanced, held-out digits', () => {
    const data = makeReprData({ ...defaultReprData, n: 200 }, digits);
    const counts = new Array(10).fill(0);
    data.y.forEach((k) => counts[k]++);
    expect(counts).toEqual(new Array(10).fill(20));
    expect(data.trainX.length).toBe(3000 * 196);
  });
  it('gives clusters the spreads they claim', () => {
    const data = clusters({ n: 1000 });
    const g = classGeometry(data.X, data.d, data.y, data.K);
    expect(g.spread[4] / g.spread[0]).toBeCloseTo(5, 0);
    expect(g.pairs.length).toBe(10);
    const near = g.pairs.find((p) => p.a === 0 && p.b === 1)!;
    expect(near.dist).toBe(Math.min(...g.pairs.map((p) => p.dist)));
  });
  it('noise has no structure, and a t-SNE map of it does not earn trust', () => {
    const data = makeReprData({ ...defaultReprData, kind: 'noise', n: 150 });
    const s = score(new Space(data.X, data.d), new Space(planar(data.X, data.d).xy, 2), data.y, data.K);
    expect(s.trust).toBeLessThan(0.8);
    expect(s.silhouette).toBeNaN();
  });
  it('aligns a rotated and mirrored map without changing distances', () => {
    const ref = planar(X, m.d).xy;
    const t = 1.1;
    const turned = Float64Array.from(ref, (_, i) => { const [x, y] = [ref[i - (i % 2)], -ref[i - (i % 2) + 1]]; return i % 2 ? Math.sin(t) * x + Math.cos(t) * y : Math.cos(t) * x - Math.sin(t) * y; });
    close(alignTo(turned, ref), ref, 1e-9);
  });
  it('computes cosine similarity and rank correlation', () => {
    const C = cosineMatrix(Float64Array.of(1, 0, -1, 0, 0, 1, 0, -1), 2, [0, 1, 2]);
    expect(Array.from(C)).toEqual([1, -1, 0, -1, 1, 0, 0, 0, 1]);
    expect(rankCorrelation([1, 2, 3, 4], [10, 20, 25, 90])).toBeCloseTo(1, 12);
    expect(rankCorrelation([1, 2, 3, 4], [4, 3, 2, 1])).toBeCloseTo(-1, 12);
  });
  it('planar coordinates are the first two principal components', () => {
    close(planar(X, m.d).xy, pca(X, m.d).transform(X, 2), 1e-12);
  });
});
