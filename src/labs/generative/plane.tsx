/** Drawing helpers for the two-dimensional plane shared by all generative views. */
import { useMemo } from 'react';
import { PLANE, TARGETS, makeTarget, type TargetKind } from '../../gen/targets';
import { RNG } from '../../engine/rng';
import { FieldPlot, MarkerKey, marker, useCanvas, type FieldPlotProps, type PlotPoint } from '../../ui/plots';
import { useColors, type Colors } from '../../ui/theme';

type Scale = (v: number) => number;
export type Overlay = (ctx: CanvasRenderingContext2D, sx: Scale, sy: Scale, c: Colors) => void;

/** Real points are class 0 (teal circles), generated ones class 1 (amber diamonds), in every plot. */
export function cloud(xy: ArrayLike<number> | undefined | null, k: number, max = Infinity, extra: Partial<PlotPoint> = {}): PlotPoint[] {
  if (!xy) return [];
  const out: PlotPoint[] = [];
  for (let i = 0; i < Math.min(xy.length / 2, max); i++) if (Number.isFinite(xy[2 * i])) out.push({ x: xy[2 * i], y: xy[2 * i + 1], k, ...extra });
  return out;
}

export function heat(ctx: CanvasRenderingContext2D, sx: Scale, sy: Scale, c: Colors, v: (i: number) => number, G: number): void {
  const img = new ImageData(G, G);
  for (let i = 0; i < G * G; i++) {
    const q = Math.round(Math.max(0, Math.min(1, v(i))) * 255) * 3;
    img.data[4 * i] = c.sequential[q];
    img.data[4 * i + 1] = c.sequential[q + 1];
    img.data[4 * i + 2] = c.sequential[q + 2];
    img.data[4 * i + 3] = 255;
  }
  const s = document.createElement('canvas');
  s.width = s.height = G;
  s.getContext('2d')!.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(s, sx(PLANE.x0), sy(PLANE.y1), sx(PLANE.x1) - sx(PLANE.x0), sy(PLANE.y0) - sy(PLANE.y1));
}

/** Arrow length grows with magnitude and saturates at the 90th percentile, so weak regions stay visible. */
export function drawArrows(ctx: CanvasRenderingContext2D, sx: Scale, sy: Scale, a: Float32Array, color: string): void {
  const n = a.length / 4;
  const len = Array.from({ length: n }, (_, i) => Math.hypot(a[4 * i + 2], a[4 * i + 3])).filter(Number.isFinite).sort((p, q) => p - q);
  const ref = len[Math.floor(0.9 * (len.length - 1))] || 1;
  const cell = Math.abs(sx(a[4]) - sx(a[0])) * 0.95;
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.lineWidth = 1.3;
  ctx.lineCap = 'round';
  for (let i = 0; i < n; i++) {
    const m = Math.hypot(a[4 * i + 2], a[4 * i + 3]);
    if (!Number.isFinite(m) || m === 0) continue;
    const L = cell * Math.min(1, m / ref);
    const ux = a[4 * i + 2] / m;
    const uy = -a[4 * i + 3] / m;
    const x = sx(a[4 * i]) - (ux * L) / 2;
    const y = sy(a[4 * i + 1]) - (uy * L) / 2;
    const [ex, ey] = [x + ux * L, y + uy * L];
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(ex, ey);
    const h = Math.min(4, L * 0.45);
    ctx.moveTo(ex - ux * h - uy * h * 0.7, ey - uy * h + ux * h * 0.7);
    ctx.lineTo(ex, ey);
    ctx.lineTo(ex - ux * h + uy * h * 0.7, ey - uy * h - ux * h * 0.7);
    ctx.stroke();
  }
}

export function drawLines(ctx: CanvasRenderingContext2D, sx: Scale, sy: Scale, lines: Float32Array[], color: string, width = 1.2): void {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineJoin = 'round';
  for (const l of lines) {
    ctx.beginPath();
    for (let i = 0; i < l.length / 2; i++) ctx.lineTo(sx(l[2 * i]), sy(l[2 * i + 1]));
    ctx.stroke();
  }
}

export function PlanePlot(p: Omit<FieldPlotProps, 'domain' | 'K' | 'xName' | 'yName'> & { domain?: FieldPlotProps['domain']; xName?: string; yName?: string }) {
  return <FieldPlot radius={2.1} xName="x₁" yName="x₂" {...p} domain={p.domain ?? PLANE} K={2} />;
}

export function CloudKey({ items }: { items: { k: number; name: string; hollow?: boolean }[] }) {
  const c = useColors();
  return <ul className="legend">{items.map((q) => <li key={q.name}><MarkerKey k={q.k} color={c.cat[q.k]} hollow={q.hollow} />{q.name}</li>)}</ul>;
}

export function TargetThumb({ kind, drawn, checked, onPick }: { kind: TargetKind; drawn: number[]; checked: boolean; onPick(): void }) {
  const c = useColors();
  const info = TARGETS.find((t) => t.kind === kind)!;
  const xy = useMemo(() => (kind === 'drawn' ? Float64Array.from(drawn) : makeTarget(kind).sample(260, new RNG(2))), [kind, drawn]);
  const ref = useCanvas(54, 54, (ctx) => {
    for (let i = 0; i < xy.length / 2; i++) {
      marker(ctx, 0, 27 + (xy[2 * i] / PLANE.x1) * 26, 27 - (xy[2 * i + 1] / PLANE.x1) * 26, kind === 'drawn' ? 1.8 : 1.1);
      ctx.fillStyle = c.cat[0];
      ctx.fill();
    }
    if (kind === 'drawn' && xy.length === 0) {
      ctx.strokeStyle = c.ink2;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(19, 27); ctx.lineTo(35, 27); ctx.moveTo(27, 19); ctx.lineTo(27, 35);
      ctx.stroke();
    }
  }, [xy, c]);
  return <button type="button" className="thumb" role="radio" aria-checked={checked} aria-label={info.label} title={`${info.label}. ${info.about}`} onClick={onPick}><canvas ref={ref} /></button>;
}
