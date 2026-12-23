import type { ReactNode } from 'react';
import { FieldPlot, contour, type Domain, type FieldPlotProps } from '../../ui/plots';
import type { Colors } from '../../ui/theme';

export interface Layer {
  /** rows × cols values, top row first. */
  data: ArrayLike<number>;
  cols: number;
  rows?: number;
  domain: Domain;
  kind?: 'sequential' | 'diverging';
  lo?: number;
  hi?: number;
  /** Values at which to draw contour lines. */
  levels?: number[];
  image?: boolean;
  alpha?: number;
}

type Scale = (v: number) => number;
let scratch: HTMLCanvasElement | null = null;

/** Paints a scalar field, and its contours, inside a plot that already has scales. */
export function paintLayer(ctx: CanvasRenderingContext2D, sx: Scale, sy: Scale, c: Colors, L: Layer): void {
  const { data, cols, domain: D } = L;
  const rows = L.rows ?? data.length / cols;
  const x = sx(D.x0);
  const y = sy(D.y1);
  const w = sx(D.x1) - x;
  const h = sy(D.y0) - y;
  if (L.image !== false) {
    let lo = L.lo ?? Infinity;
    let hi = L.hi ?? -Infinity;
    if (L.lo === undefined || L.hi === undefined) for (let i = 0; i < data.length; i++) { if (L.lo === undefined && data[i] < lo) lo = data[i]; if (L.hi === undefined && data[i] > hi) hi = data[i]; }
    const R = L.kind === 'diverging' ? c.diverging : c.sequential;
    const last = R.length / 3 - 1;
    const img = new ImageData(cols, rows);
    for (let i = 0; i < data.length; i++) {
      const q = Math.round(Math.max(0, Math.min(1, (data[i] - lo) / (hi - lo || 1))) * last) * 3;
      img.data.set([R[q], R[q + 1], R[q + 2], 255], 4 * i);
    }
    scratch ??= document.createElement('canvas');
    scratch.width = cols;
    scratch.height = rows;
    scratch.getContext('2d')!.putImageData(img, 0, 0);
    ctx.save();
    ctx.globalAlpha = L.alpha ?? 1;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(scratch, x, y, w, h);
    ctx.restore();
  }
  for (const level of L.levels ?? []) {
    const s = contour((r, q) => data[r * cols + q], rows, cols, level);
    ctx.beginPath();
    for (let i = 0; i < s.length; i += 4) {
      ctx.moveTo(x + ((s[i] + 0.5) / cols) * w, y + ((s[i + 1] + 0.5) / rows) * h);
      ctx.lineTo(x + ((s[i + 2] + 0.5) / cols) * w, y + ((s[i + 3] + 0.5) / rows) * h);
    }
    ctx.strokeStyle = c.ink2;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
}

/** A scalar field with axes, optional points and pointer handling. */
export function ScalarMap({ layer, overlay, points = [], ...rest }: { layer?: Layer; points?: FieldPlotProps['points'] } & Omit<FieldPlotProps, 'K' | 'field' | 'G' | 'points'>): ReactNode {
  return <FieldPlot K={2} points={points} {...rest} overlay={(ctx, sx, sy, c) => { if (layer) paintLayer(ctx, sx, sy, c, layer); overlay?.(ctx, sx, sy, c); }} />;
}

/** The curve of points `k` standard deviations from the mean of a 2-D Gaussian. cov = [xx, xy, yy]. */
export function ellipse(ctx: CanvasRenderingContext2D, sx: Scale, sy: Scale, m: ArrayLike<number>, cov: ArrayLike<number>, k: number, o: { stroke: string; width?: number; dash?: number[]; fill?: string; halo?: string }): void {
  const l11 = Math.sqrt(Math.max(cov[0], 0));
  const l21 = l11 > 0 ? cov[1] / l11 : 0;
  const l22 = Math.sqrt(Math.max(cov[2] - l21 * l21, 0));
  ctx.beginPath();
  for (let i = 0; i <= 72; i++) {
    const a = (i / 72) * 2 * Math.PI;
    const u = k * Math.cos(a);
    const v = k * Math.sin(a);
    ctx.lineTo(sx(m[0] + l11 * u), sy(m[1] + l21 * u + l22 * v));
  }
  if (o.fill) { ctx.save(); ctx.globalAlpha = 0.14; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
  if (o.halo) { ctx.strokeStyle = o.halo; ctx.lineWidth = (o.width ?? 2) + 2.5; ctx.stroke(); }
  ctx.setLineDash(o.dash ?? []);
  ctx.strokeStyle = o.stroke;
  ctx.lineWidth = o.width ?? 2;
  ctx.stroke();
  ctx.setLineDash([]);
}

export const linspace = (lo: number, hi: number, n: number): Float64Array => Float64Array.from({ length: n }, (_, i) => lo + (i / (n - 1)) * (hi - lo));
export const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

/** Click to add, drag to move, alt- or shift-click to remove. */
export interface XY { x: number; y: number }
export function editPoints<P extends XY>(pts: P[], set: (p: P[]) => void, drag: { current: number | null }, D: Domain, make: (x: number, y: number) => P, erase = false) {
  return (e: { type: 'down' | 'move' | 'up'; x: number; y: number; hit: number; alt: boolean }) => {
    const x = clamp(e.x, D.x0, D.x1);
    const y = clamp(e.y, D.y0, D.y1);
    if (e.type === 'down') {
      if (e.hit >= 0) { if (e.alt || erase) set(pts.filter((_, i) => i !== e.hit)); else drag.current = e.hit; } else if (!erase) set([...pts, make(x, y)]);
    } else if (e.type === 'move' && drag.current !== null) { const k = drag.current; set(pts.map((p, i) => (i === k ? { ...p, x, y } : p))); } else if (e.type === 'up') drag.current = null;
  };
}
