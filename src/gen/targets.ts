/**
 * Two-dimensional target distributions. Each one can be sampled without limit, so a
 * model can be judged on points it never saw and against a fresh real sample.
 */
import { RNG } from '../engine/rng';

export type TargetKind = 'moons' | 'ring' | 'spiral' | 'checkerboard' | 'pinwheel' | 'letters' | 'drawn';

export const TARGETS: { kind: TargetKind; label: string; about: string }[] = [
  { kind: 'moons', label: 'Two moons', about: 'Two separate curved bands. A good first test.' },
  { kind: 'ring', label: 'Ring of eight', about: 'Eight narrow Gaussians on a circle. Shows which models drop modes.' },
  { kind: 'spiral', label: 'Spiral', about: 'One long, thin band that winds around itself.' },
  { kind: 'checkerboard', label: 'Checkerboard', about: 'Eight uniform squares with hard edges and gaps between them.' },
  { kind: 'pinwheel', label: 'Pinwheel', about: 'Five bent arms with uneven density.' },
  { kind: 'letters', label: 'Letters', about: 'Points along the strokes of “NL”.' },
  { kind: 'drawn', label: 'Your points', about: 'A small Gaussian around every point you draw.' },
];

const STROKES: [number, number, number, number][] = [
  // N, then L, as line segments.
  [-2.2, -1.3, -2.2, 1.3], [-2.2, 1.3, -0.5, -1.3], [-0.5, -1.3, -0.5, 1.3],
  [0.6, 1.3, 0.6, -1.3], [0.6, -1.3, 2.1, -1.3],
];

export const DRAWN_SPREAD = 0.07;
/** Centres of the ring's Gaussians in the raw coordinates used below. */
const RING = Array.from({ length: 8 }, (_, k) => [2 * Math.cos((k * Math.PI) / 4), 2 * Math.sin((k * Math.PI) / 4)]);

function raw(kind: TargetKind, r: RNG, drawn: number[]): [number, number] {
  switch (kind) {
    case 'moons': {
      const a = Math.PI * r.next();
      return r.next() < 0.5
        ? [Math.cos(a) + r.normal(0, 0.07), Math.sin(a) + r.normal(0, 0.07)]
        : [1 - Math.cos(a) + r.normal(0, 0.07), 0.5 - Math.sin(a) + r.normal(0, 0.07)];
    }
    case 'ring': {
      const [x, y] = RING[r.int(8)];
      return [x + r.normal(0, 0.13), y + r.normal(0, 0.13)];
    }
    case 'spiral': {
      const u = Math.sqrt(r.next()) * 3.2 * Math.PI;
      const q = (0.35 + u) / 5;
      return [q * Math.cos(u) + r.normal(0, 0.05), q * Math.sin(u) + r.normal(0, 0.05)];
    }
    case 'checkerboard': {
      const c = r.int(4);
      const row = r.int(2) * 2 + (c % 2);
      return [c + r.next() - 2, row + r.next() - 2];
    }
    case 'pinwheel': {
      const k = r.int(5);
      const rad = 1 + r.normal(0, 0.32);
      const tan = r.normal(0, 0.08);
      const a = (k * 2 * Math.PI) / 5 + 0.6 * Math.exp(rad - 1);
      return [rad * Math.cos(a) - tan * Math.sin(a), rad * Math.sin(a) + tan * Math.cos(a)];
    }
    case 'letters': {
      const len = STROKES.map(([a, b, c, d]) => Math.hypot(c - a, d - b));
      const [a, b, c, d] = STROKES[r.categorical(len)];
      const u = r.next();
      return [a + u * (c - a) + r.normal(0, 0.05), b + u * (d - b) + r.normal(0, 0.05)];
    }
    case 'drawn': {
      const m = drawn.length / 2;
      if (m < 1) return [r.normal(), r.normal()];
      const i = r.int(m);
      return [drawn[2 * i] + r.normal(0, DRAWN_SPREAD), drawn[2 * i + 1] + r.normal(0, DRAWN_SPREAD)];
    }
  }
}

export interface Target {
  kind: TargetKind;
  /** n points as [x, y, x, y, …], centred and scaled to unit average variance. */
  sample(n: number, r: RNG): Float64Array;
  /** Centres of separate modes, when the target has them. */
  modes: number[][] | null;
  modeRadius: number;
}

/** Shapes are centred and scaled by fixed constants; drawn points are used where they were drawn. */
export function makeTarget(kind: TargetKind, drawn: number[] = []): Target {
  let cx = 0, cy = 0, s = 1;
  if (kind !== 'drawn') {
    const r = new RNG(12345);
    const m = 20000;
    let xx = 0, yy = 0;
    for (let i = 0; i < m; i++) {
      const [x, y] = raw(kind, r, drawn);
      cx += x / m; cy += y / m; xx += (x * x) / m; yy += (y * y) / m;
    }
    s = Math.sqrt((xx - cx * cx + yy - cy * cy) / 2);
  }
  return {
    kind,
    sample: (n, r) => {
      const out = new Float64Array(2 * n);
      for (let i = 0; i < n; i++) {
        const [x, y] = raw(kind, r, drawn);
        out[2 * i] = (x - cx) / s;
        out[2 * i + 1] = (y - cy) / s;
      }
      return out;
    },
    modes: kind === 'ring' ? RING.map(([x, y]) => [(x - cx) / s, (y - cy) / s]) : null,
    modeRadius: (3.5 * 0.13) / s,
  };
}

/** The plane drawn in every plot of the lab. */
export const PLANE = { x0: -2.6, x1: 2.6, y0: -2.6, y1: 2.6 };
