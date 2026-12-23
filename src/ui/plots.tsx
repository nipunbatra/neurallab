/** Canvas plots: class-probability fields, regression curves, activation thumbnails, scatter plots and matrices. */
import { useEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent as RPE, type ReactNode } from 'react';
import { useWidth } from './controls';
import { fmt, tickLabel, ticks } from './format';
import { useColors, type Colors, textOn } from './theme';

export interface Domain { x0: number; x1: number; y0: number; y1: number }

export function useCanvas(w: number, h: number, draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void, deps: unknown[]) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv || w <= 0 || h <= 0) return;
    const r = Math.min(window.devicePixelRatio || 1, 2.5);
    if (cv.width !== Math.round(w * r) || cv.height !== Math.round(h * r)) {
      cv.width = Math.round(w * r);
      cv.height = Math.round(h * r);
    }
    const ctx = cv.getContext('2d')!;
    ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.clearRect(0, 0, w, h);
    draw(ctx, w, h);
  }, [w, h, ...deps]);
  return ref;
}

/** Marker shapes repeat what colour says, so classes survive colour blindness and greyscale printing. */
export function marker(ctx: CanvasRenderingContext2D, k: number, x: number, y: number, r: number): void {
  ctx.beginPath();
  switch (k % 6) {
    case 0: ctx.arc(x, y, r, 0, 2 * Math.PI); break;
    case 1: { const s = r * 1.25; ctx.moveTo(x, y - s); ctx.lineTo(x + s, y); ctx.lineTo(x, y + s); ctx.lineTo(x - s, y); break; }
    case 2: { const s = r * 1.3; ctx.moveTo(x, y - s); ctx.lineTo(x + s, y + s * 0.8); ctx.lineTo(x - s, y + s * 0.8); break; }
    case 3: ctx.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8); break;
    case 4: { const s = r * 1.3; ctx.moveTo(x, y + s); ctx.lineTo(x + s, y - s * 0.8); ctx.lineTo(x - s, y - s * 0.8); break; }
    default: { const a = r * 1.25, b = r * 0.45; ctx.moveTo(x - b, y - a); ctx.lineTo(x + b, y - a); ctx.lineTo(x + b, y - b); ctx.lineTo(x + a, y - b); ctx.lineTo(x + a, y + b); ctx.lineTo(x + b, y + b); ctx.lineTo(x + b, y + a); ctx.lineTo(x - b, y + a); ctx.lineTo(x - b, y + b); ctx.lineTo(x - a, y + b); ctx.lineTo(x - a, y - b); ctx.lineTo(x - b, y - b); }
  }
  ctx.closePath();
}

export function MarkerKey({ k, color, hollow }: { k: number; color: string; hollow?: boolean }) {
  const c = useColors();
  const ref = useCanvas(14, 14, (ctx) => {
    marker(ctx, k, 7, 7, 4.2);
    ctx.fillStyle = hollow ? c.panel : color;
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = hollow ? 1.8 : 0.5;
    ctx.stroke();
  }, [k, color, hollow, c]);
  return <canvas ref={ref} style={{ width: 14, height: 14, display: 'inline-block', verticalAlign: '-2px' }} aria-hidden="true" />;
}

const scratch = typeof document !== 'undefined' ? document.createElement('canvas') : (null as never);
function blit(ctx: CanvasRenderingContext2D, img: ImageData, x: number, y: number, w: number, h: number, smooth: boolean) {
  scratch.width = img.width;
  scratch.height = img.height;
  scratch.getContext('2d')!.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = smooth;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(scratch, x, y, w, h);
}

/** G×G×K probabilities as class colours, fading to neutral where the model is unsure. */
export function fieldImage(f: ArrayLike<number>, G: number, K: number, c: Colors, hard = false): ImageData {
  const img = new ImageData(G, G);
  const D = img.data;
  const cols = c.catRgb;
  const strength = 0.72;
  for (let i = 0; i < G * G; i++) {
    if (K === 2) {
      let v = f[2 * i + 1] * 2 - 1;
      if (hard) v = v >= 0 ? 0.75 : -0.75;
      const q = Math.round((Math.max(-1, Math.min(1, v * strength)) + 1) * 128) * 3;
      D[4 * i] = c.diverging[q];
      D[4 * i + 1] = c.diverging[q + 1];
      D[4 * i + 2] = c.diverging[q + 2];
    } else {
      let b = 0;
      for (let k = 1; k < K; k++) if (f[i * K + k] > f[i * K + b]) b = k;
      const conf = hard ? 0.75 : Math.max(0, (f[i * K + b] - 1 / K) / (1 - 1 / K));
      const a = 0.08 + 0.6 * conf;
      for (let j = 0; j < 3; j++) {
        let v = 0;
        if (hard) v = cols[b % 6][j];
        else for (let k = 0; k < K; k++) v += f[i * K + k] * cols[k % 6][j];
        D[4 * i + j] = c.midRgb[j] * (1 - a) + v * a;
      }
    }
    D[4 * i + 3] = 255;
  }
  return img;
}

/** Marching squares: line segments of the level set {f = level}, in grid units. */
export function contour(v: (r: number, c: number) => number, rows: number, cols: number, level: number): number[] {
  const seg: number[] = [];
  const at = (a: number, b: number) => (Math.abs(b - a) < 1e-12 ? 0.5 : (level - a) / (b - a));
  for (let r = 0; r < rows - 1; r++)
    for (let c = 0; c < cols - 1; c++) {
      const a = v(r, c), b = v(r, c + 1), d = v(r + 1, c + 1), e = v(r + 1, c);
      const m = (a > level ? 1 : 0) | (b > level ? 2 : 0) | (d > level ? 4 : 0) | (e > level ? 8 : 0);
      if (m === 0 || m === 15) continue;
      const T = [c + at(a, b), r], R = [c + 1, r + at(b, d)], B = [c + at(e, d), r + 1], L = [c, r + at(a, e)];
      const push = (p: number[], q: number[]) => seg.push(p[0], p[1], q[0], q[1]);
      switch (m) {
        case 1: case 14: push(L, T); break;
        case 2: case 13: push(T, R); break;
        case 3: case 12: push(L, R); break;
        case 4: case 11: push(R, B); break;
        case 6: case 9: push(T, B); break;
        case 7: case 8: push(L, B); break;
        case 5: push(L, T); push(R, B); break;
        case 10: push(T, R); push(L, B); break;
      }
    }
  return seg;
}

export interface PlotPoint {
  x: number;
  y: number;
  /** Class index, or -1 for an unlabelled mark. */
  k: number;
  hollow?: boolean;
  faded?: boolean;
  ring?: string;
}

export interface FieldPlotProps {
  domain: Domain;
  field?: ArrayLike<number> | null;
  G?: number;
  K: number;
  points: PlotPoint[];
  xName?: string;
  yName?: string;
  hard?: boolean;
  boundary?: boolean;
  /** Two classes only: the probability of class 1 at which the boundary is drawn. */
  threshold?: number;
  aspect?: number;
  radius?: number;
  label: string;
  /** Extra drawing in data coordinates, on top of the field and under the points. */
  overlay?(ctx: CanvasRenderingContext2D, sx: (v: number) => number, sy: (v: number) => number, c: Colors): void;
  overlayKey?: unknown;
  /** Index of the point under the pointer, or -1, with data coordinates. */
  onPointer?(e: { type: 'down' | 'move' | 'up'; x: number; y: number; hit: number; alt: boolean }): void;
  tooltip?(i: number): ReactNode;
  cursor?: CSSProperties['cursor'];
  axes?: boolean;
}

export function FieldPlot(p: FieldPlotProps) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const c = useColors();
  const ax = p.axes !== false;
  const L = ax ? 30 : 0;
  const B = ax ? 20 : 0;
  const w = W - L;
  const H = Math.round(w * (p.aspect ?? 1)) + B;
  const h = H - B;
  const { domain: D } = p;
  const sx = (v: number) => L + ((v - D.x0) / (D.x1 - D.x0)) * w;
  const sy = (v: number) => ((D.y1 - v) / (D.y1 - D.y0)) * h;
  const [hit, setHit] = useState(-1);
  const r = p.radius ?? Math.max(2.2, Math.min(4.2, W / 95));

  const canvas = useCanvas(W, H, (ctx) => {
    ctx.save();
    ctx.beginPath();
    ctx.rect(L, 0, w, h);
    ctx.clip();
    ctx.fillStyle = c.mid;
    ctx.fillRect(L, 0, w, h);
    const G = p.G ?? 0;
    if (p.field && G) {
      blit(ctx, fieldImage(p.field, G, p.K, c, p.hard), L, 0, w, h, !p.hard);
      if (p.boundary !== false) {
        const f = p.field;
        const K = p.K;
        ctx.beginPath();
        const trace = (g: (r: number, q: number) => number) => {
          const s = contour(g, G, G, 0);
          for (let i = 0; i < s.length; i += 4) {
            ctx.moveTo(L + ((s[i] + 0.5) / G) * w, ((s[i + 1] + 0.5) / G) * h);
            ctx.lineTo(L + ((s[i + 2] + 0.5) / G) * w, ((s[i + 3] + 0.5) / G) * h);
          }
        };
        if (K === 2) trace((a, b) => f[(a * G + b) * 2 + 1] - (p.threshold ?? 0.5));
        else for (let k = 0; k < K; k++) trace((a, b) => {
          const o = (a * G + b) * K;
          let m = -Infinity;
          for (let j = 0; j < K; j++) if (j !== k) m = Math.max(m, f[o + j]);
          return f[o + k] - m;
        });
        ctx.strokeStyle = c.ink;
        ctx.lineWidth = 1.6;
        ctx.lineCap = 'round';
        ctx.stroke();
      }
    }
    p.overlay?.(ctx, sx, sy, c);
    p.points.forEach((q, i) => {
      const col = q.k < 0 ? c.ink3 : c.cat[q.k % 6];
      const x = sx(q.x);
      const y = sy(q.y);
      ctx.globalAlpha = q.faded ? 0.3 : 1;
      marker(ctx, Math.max(0, q.k), x, y, i === hit ? r * 1.5 : r);
      ctx.fillStyle = q.hollow ? c.panel : col;
      ctx.fill();
      ctx.strokeStyle = q.hollow ? col : c.panel;
      ctx.lineWidth = q.hollow ? 1.7 : 1.1;
      ctx.stroke();
      if (q.ring) {
        ctx.beginPath();
        ctx.arc(x, y, r * 1.9, 0, 2 * Math.PI);
        ctx.strokeStyle = q.ring;
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    });
    ctx.restore();
    if (ax) {
      ctx.fillStyle = c.ink2;
      ctx.font = `11px ${getComputedStyle(document.body).fontFamily}`;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'right';
      for (const v of ticks(D.y0, D.y1, 5)) if (sy(v) > 6 && sy(v) < h - 4) ctx.fillText(tickLabel(v), L - 5, sy(v));
      ctx.textAlign = 'center';
      for (const v of ticks(D.x0, D.x1, 6)) if (sx(v) > L + 8 && sx(v) < W - 8) ctx.fillText(tickLabel(v), sx(v), h + 11);
    }
  }, [p.field, p.G, p.K, p.points, p.hard, p.boundary, p.threshold, D.x0, D.x1, D.y0, D.y1, c, hit, p.overlayKey, ax, r]);

  const locate = (e: RPE) => {
    const b = ref.current!.getBoundingClientRect();
    const px = e.clientX - b.left;
    const py = e.clientY - b.top;
    let best = -1;
    let bd = (e.pointerType === 'touch' ? 20 : 11) ** 2;
    p.points.forEach((q, i) => {
      const d = (sx(q.x) - px) ** 2 + (sy(q.y) - py) ** 2;
      if (d < bd) { bd = d; best = i; }
    });
    return { x: D.x0 + ((px - L) / w) * (D.x1 - D.x0), y: D.y1 - (py / h) * (D.y1 - D.y0), hit: best, inside: px >= L && py <= h && px <= W && py >= 0 };
  };
  const send = (type: 'down' | 'move' | 'up') => (e: RPE<HTMLDivElement>) => {
    const q = locate(e);
    if (type === 'move' && (p.tooltip || p.onPointer)) setHit(q.hit);
    if (!p.onPointer) return;
    if (type === 'down') {
      if (!q.inside || e.button === 2) return;
      e.currentTarget.setPointerCapture(e.pointerId);
    }
    p.onPointer({ type, ...q, alt: e.altKey || e.shiftKey });
  };
  const tip = hit >= 0 && p.tooltip && p.points[hit] ? p.tooltip(hit) : null;
  return (
    <div
      ref={ref} className="plot" style={{ height: H, cursor: p.cursor ?? (p.onPointer ? 'crosshair' : 'default'), touchAction: p.onPointer ? 'none' : 'auto' }}
      role="img" aria-label={p.label} onPointerDown={send('down')} onPointerMove={send('move')} onPointerUp={send('up')} onPointerLeave={() => setHit(-1)}
    >
      <canvas ref={canvas} />
      {ax && p.xName && <span className="axis-label" style={{ right: 4, bottom: B + 2 }}>{p.xName}</span>}
      {ax && p.yName && <span className="axis-label" style={{ left: L + 5, top: 2 }}>{p.yName}</span>}
      {tip && <Tip x={sx(p.points[hit].x)} y={sy(p.points[hit].y)} W={W}>{tip}</Tip>}
    </div>
  );
}

export function Tip({ x, y, W, children }: { x: number; y: number; W: number; children: ReactNode }) {
  return <div className="tip" style={{ top: Math.max(0, y - 14), ...(x > W / 2 ? { right: W - x + 14 } : { left: x + 14 }) }}>{children}</div>;
}

export interface Curve {
  x: ArrayLike<number>;
  y: ArrayLike<number>;
  color: string;
  name: string;
  width?: number;
  dash?: boolean;
  /** Bands are drawn from widest to narrowest; each is a half-width around y. */
  bands?: { half: ArrayLike<number>; opacity: number; color?: string }[];
  alpha?: number;
  /** Break the line where consecutive values jump by more than this. */
  gap?: number;
}

/** One input, one output: scatter plus curves with uncertainty bands. */
export function CurvePlot(p: {
  domain: Domain; curves: Curve[]; points: { x: number; y: number; hollow?: boolean; faded?: boolean; ring?: string; color?: string }[];
  label: string; xName?: string; yName?: string; height?: number; legend?: boolean;
  onPointer?(e: { type: 'down' | 'move' | 'up'; x: number; y: number; hit: number; alt: boolean }): void; tooltip?(i: number): ReactNode;
  overlay?(ctx: CanvasRenderingContext2D, sx: (v: number) => number, sy: (v: number) => number, c: Colors): void; overlayKey?: unknown;
}) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const c = useColors();
  const L = 34;
  const B = 20;
  const H = p.height ?? Math.min(360, Math.round(W * 0.72));
  const w = W - L;
  const h = H - B;
  const D = p.domain;
  const sx = (v: number) => L + ((v - D.x0) / (D.x1 - D.x0)) * w;
  const sy = (v: number) => ((D.y1 - v) / (D.y1 - D.y0)) * h;
  const [hit, setHit] = useState(-1);
  const canvas = useCanvas(W, H, (ctx) => {
    ctx.fillStyle = c.sunk;
    ctx.fillRect(L, 0, w, h);
    ctx.strokeStyle = c.line;
    ctx.lineWidth = 1;
    ctx.font = `11px ${getComputedStyle(document.body).fontFamily}`;
    ctx.fillStyle = c.ink2;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    for (const v of ticks(D.y0, D.y1, 5)) {
      ctx.beginPath();
      ctx.moveTo(L, sy(v));
      ctx.lineTo(W, sy(v));
      ctx.stroke();
      if (sy(v) > 6 && sy(v) < h - 4) ctx.fillText(tickLabel(v), L - 5, sy(v));
    }
    ctx.textAlign = 'center';
    for (const v of ticks(D.x0, D.x1, 6)) if (sx(v) > L + 8 && sx(v) < W - 8) ctx.fillText(tickLabel(v), sx(v), h + 11);
    ctx.save();
    ctx.beginPath();
    ctx.rect(L, 0, w, h);
    ctx.clip();
    p.overlay?.(ctx, sx, sy, c);
    for (const q of p.curves) {
      for (const b of q.bands ?? []) {
        ctx.beginPath();
        for (let i = 0; i < q.x.length; i++) ctx.lineTo(sx(q.x[i]), sy(q.y[i] + b.half[i]));
        for (let i = q.x.length - 1; i >= 0; i--) ctx.lineTo(sx(q.x[i]), sy(q.y[i] - b.half[i]));
        ctx.closePath();
        ctx.globalAlpha = b.opacity;
        ctx.fillStyle = b.color ?? q.color;
        ctx.fill();
        ctx.globalAlpha = 1;
      }
    }
    for (const q of p.points) {
      ctx.globalAlpha = q.faded ? 0.3 : 1;
      ctx.beginPath();
      ctx.arc(sx(q.x), sy(q.y), 3.6, 0, 2 * Math.PI);
      ctx.fillStyle = q.hollow ? c.panel : q.color ?? c.ink3;
      ctx.fill();
      ctx.strokeStyle = q.hollow ? q.color ?? c.ink3 : c.panel;
      ctx.lineWidth = q.hollow ? 1.6 : 1;
      ctx.stroke();
      if (q.ring) {
        ctx.beginPath();
        ctx.arc(sx(q.x), sy(q.y), 7, 0, 2 * Math.PI);
        ctx.strokeStyle = q.ring;
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }
    for (const q of p.curves) {
      ctx.beginPath();
      let last = NaN;
      for (let i = 0; i < q.x.length; i++) {
        const y = q.y[i];
        if (!Number.isFinite(y) || (q.gap && Math.abs(y - last) > q.gap)) ctx.moveTo(sx(q.x[i]), sy(Number.isFinite(y) ? y : 0));
        else ctx.lineTo(sx(q.x[i]), sy(y));
        last = y;
      }
      ctx.strokeStyle = q.color;
      ctx.globalAlpha = q.alpha ?? 1;
      ctx.lineWidth = q.width ?? 2.2;
      ctx.lineJoin = 'round';
      ctx.setLineDash(q.dash ? [2, 5] : []);
      ctx.lineCap = 'round';
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }
    ctx.restore();
  }, [p.curves, p.points, D.x0, D.x1, D.y0, D.y1, c, p.overlayKey]);
  const at = (e: RPE) => {
    const b = ref.current!.getBoundingClientRect();
    const px = e.clientX - b.left;
    const py = e.clientY - b.top;
    let best = -1;
    let bd = (e.pointerType === 'touch' ? 20 : 11) ** 2;
    p.points.forEach((q, i) => {
      const d = (sx(q.x) - px) ** 2 + (sy(q.y) - py) ** 2;
      if (d < bd) { bd = d; best = i; }
    });
    return { x: D.x0 + ((px - L) / w) * (D.x1 - D.x0), y: D.y1 - (py / h) * (D.y1 - D.y0), hit: best, alt: e.altKey || e.shiftKey };
  };
  return (
    <figure>
      <div
        ref={ref} className="plot" role="img" aria-label={p.label} style={{ height: H, cursor: p.onPointer ? 'crosshair' : 'default', touchAction: p.onPointer ? 'none' : 'auto' }}
        onPointerDown={(e) => { if (p.onPointer) { e.currentTarget.setPointerCapture(e.pointerId); p.onPointer({ type: 'down', ...at(e) }); } }}
        onPointerMove={(e) => { const q = at(e); setHit(q.hit); p.onPointer?.({ type: 'move', ...q }); }}
        onPointerUp={(e) => p.onPointer?.({ type: 'up', ...at(e) })} onPointerLeave={() => setHit(-1)}
      >
        <canvas ref={canvas} />
        {p.xName && <span className="axis-label" style={{ right: 4, bottom: B + 2 }}>{p.xName}</span>}
        {p.yName && <span className="axis-label" style={{ left: L + 5, top: 2 }}>{p.yName}</span>}
        {hit >= 0 && p.points[hit] && (
          <Tip x={sx(p.points[hit].x)} y={sy(p.points[hit].y)} W={W}>{p.tooltip?.(hit) ?? <>{p.xName ?? 'x'} {fmt(p.points[hit].x)}, {p.yName ?? 'y'} {fmt(p.points[hit].y)}</>}</Tip>
        )}
      </div>
      {p.legend !== false && p.curves.length > 1 && (
        <ul className="legend" style={{ marginTop: 6 }}>
          {[...new Map(p.curves.filter((q) => q.name).map((q) => [q.name, q])).values()].map((q) => (
            <li key={q.name}><svg width={16} height={10}><line x1={1} x2={15} y1={5} y2={5} stroke={q.color} strokeWidth={2.5} strokeLinecap="round" strokeDasharray={q.dash ? '1 4' : undefined} /></svg>{q.name}</li>
          ))}
        </ul>
      )}
    </figure>
  );
}

/** A small activation map: teal is negative, amber is positive, scaled by `max`. */
export function UnitMap({ data, G, size, max, offset = 0, smooth = true }: { data: ArrayLike<number>; G: number; size: number; max: number; offset?: number; smooth?: boolean }) {
  const c = useColors();
  const ref = useCanvas(size, size, (ctx) => {
    const img = new ImageData(G, G);
    const m = max || 1;
    for (let i = 0; i < G * G; i++) {
      const q = Math.round((Math.max(-1, Math.min(1, data[offset + i] / m)) + 1) * 128) * 3;
      img.data[4 * i] = c.diverging[q];
      img.data[4 * i + 1] = c.diverging[q + 1];
      img.data[4 * i + 2] = c.diverging[q + 2];
      img.data[4 * i + 3] = 255;
    }
    blit(ctx, img, 0, 0, size, size, smooth);
  }, [data, G, max, offset, c, smooth]);
  return <canvas ref={ref} style={{ width: size, height: size }} aria-hidden="true" />;
}

/** Points without axes, auto-scaled with equal units on both axes. */
export function MiniScatter({ xy, y, size, height, radius = 1.9, labels, highlight, onPick, ring, palette }: {
  xy: ArrayLike<number>; y: ArrayLike<number>; size: number; height?: number; radius?: number; labels?: boolean; highlight?: number; onPick?(i: number): void; ring?: number[];
  /** Colours for continuous targets: maps y to CSS. */
  palette?(v: number): string;
}) {
  const c = useColors();
  const H = height ?? size;
  const n = xy.length / 2;
  const { cx, cy, s } = useMemo(() => {
    let a = Infinity, b = -Infinity, d = Infinity, e = -Infinity;
    for (let i = 0; i < n; i++) {
      a = Math.min(a, xy[2 * i]); b = Math.max(b, xy[2 * i]); d = Math.min(d, xy[2 * i + 1]); e = Math.max(e, xy[2 * i + 1]);
    }
    const pad = radius * 2 + 4;
    return { cx: (a + b) / 2, cy: (d + e) / 2, s: Math.min((size - pad * 2) / Math.max(b - a, 1e-9), (H - pad * 2) / Math.max(e - d, 1e-9)) };
  }, [xy, size, H, n, radius]);
  const px = (i: number) => size / 2 + (xy[2 * i] - cx) * s;
  const py = (i: number) => H / 2 - (xy[2 * i + 1] - cy) * s;
  const ref = useCanvas(size, H, (ctx) => {
    for (let i = 0; i < n; i++) {
      marker(ctx, palette ? 0 : y[i], px(i), py(i), radius);
      ctx.fillStyle = palette ? palette(y[i]) : c.cat[y[i] % 6];
      ctx.globalAlpha = highlight !== undefined && highlight >= 0 && highlight !== i && !ring?.includes(i) ? 0.35 : 0.9;
      ctx.fill();
      ctx.globalAlpha = 1;
      if (radius > 2.5) { ctx.strokeStyle = c.panel; ctx.lineWidth = 0.8; ctx.stroke(); }
    }
    for (const i of [...(ring ?? []), ...(highlight !== undefined && highlight >= 0 ? [highlight] : [])]) {
      ctx.beginPath();
      ctx.arc(px(i), py(i), radius + (i === highlight ? 5 : 3.5), 0, 2 * Math.PI);
      ctx.strokeStyle = c.ink;
      ctx.lineWidth = i === highlight ? 2.4 : 1.3;
      ctx.stroke();
    }
    void labels;
  }, [xy, y, s, cx, cy, c, highlight, ring, radius]);
  return (
    <canvas
      ref={ref} style={{ width: size, height: H, cursor: onPick ? 'pointer' : undefined }}
      onClick={onPick && ((e) => {
        const b = e.currentTarget.getBoundingClientRect();
        const mx = e.clientX - b.left;
        const my = e.clientY - b.top;
        let best = 0;
        let bd = Infinity;
        for (let i = 0; i < n; i++) {
          const d = (px(i) - mx) ** 2 + (py(i) - my) ** 2;
          if (d < bd) { bd = d; best = i; }
        }
        onPick(best);
      })}
    />
  );
}

/** A matrix of values with a hover readout; cells are clickable when `onPick` is given. */
export function Heatmap(p: {
  data: ArrayLike<number>; rows: number; cols: number; max?: number; min?: number; kind?: 'diverging' | 'sequential'; label: string;
  rowName?(i: number): string; colName?(j: number): string; onPick?(r: number, c: number): void; selected?: [number, number] | null;
  maxCell?: number; minCell?: number; maxWidth?: number; showValues?: boolean; rowLabels?: boolean; colLabels?: boolean; format?(v: number): string; onHover?(r: number, c: number): void;
}) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const c = useColors();
  const [h, setH] = useState<[number, number] | null>(null);
  const gutter = p.rowLabels ? Math.min(84, 8 + 7 * Math.max(...Array.from({ length: p.rows }, (_, i) => (p.rowName?.(i) ?? String(i)).length))) : 0;
  const top = p.colLabels ? 18 : 0;
  const cell = Math.max(p.minCell ?? 3, Math.min(p.maxCell ?? 30, (Math.min(W, p.maxWidth ?? Infinity) - gutter) / p.cols));
  const w = gutter + cell * p.cols;
  const H = top + cell * p.rows;
  const kind = p.kind ?? 'diverging';
  const max = useMemo(() => {
    if (p.max !== undefined) return p.max;
    let m = 1e-12;
    for (let i = 0; i < p.data.length; i++) if (Number.isFinite(p.data[i])) m = Math.max(m, Math.abs(p.data[i]));
    return m;
  }, [p.data, p.max]);
  const lo = kind === 'sequential' ? p.min ?? 0 : 0;
  const f = p.format ?? ((v: number) => fmt(v));
  const color = (v: number): string => {
    const R = kind === 'diverging' ? c.diverging : c.sequential;
    const q = kind === 'diverging' ? Math.round((Math.max(-1, Math.min(1, v / max)) + 1) * 128) * 3 : Math.round(Math.max(0, Math.min(1, (v - lo) / (max - lo || 1))) * 255) * 3;
    return `rgb(${R[q]} ${R[q + 1]} ${R[q + 2]})`;
  };
  const canvas = useCanvas(w, H, (ctx) => {
    const g = cell > 9 ? 1 : 0;
    ctx.font = `11px ${getComputedStyle(document.body).fontFamily}`;
    ctx.textBaseline = 'middle';
    for (let r = 0; r < p.rows; r++)
      for (let q = 0; q < p.cols; q++) {
        const v = p.data[r * p.cols + q];
        // Missing values stay visibly empty instead of borrowing a colour.
        if (!Number.isFinite(v)) {
          ctx.fillStyle = c.lineStrong;
          ctx.fillRect(gutter + (q + 0.5) * cell - 1.5, top + (r + 0.5) * cell - 0.5, 3, 1);
          continue;
        }
        ctx.fillStyle = color(v);
        ctx.fillRect(gutter + q * cell, top + r * cell, cell - g + (g ? 0 : 0.4), cell - g + (g ? 0 : 0.4));
        if (p.showValues && cell >= 26) {
          const m = ctx.fillStyle as string;
          ctx.fillStyle = textOn([1, 3, 5].map((i) => parseInt(m.slice(i, i + 2), 16)).join(' '));
          ctx.textAlign = 'center';
          ctx.fillText(f(v), gutter + (q + 0.5) * cell, top + (r + 0.5) * cell);
        }
      }
    ctx.fillStyle = c.ink2;
    if (p.rowLabels) {
      ctx.textAlign = 'right';
      const e = Math.max(1, Math.ceil(12 / cell));
      for (let r = 0; r < p.rows; r += e) ctx.fillText(p.rowName?.(r) ?? String(r), gutter - 5, top + (r + 0.5) * cell);
    }
    if (p.colLabels) {
      ctx.textAlign = 'center';
      const e = Math.max(1, Math.ceil(16 / cell));
      for (let q = 0; q < p.cols; q += e) ctx.fillText(p.colName?.(q) ?? String(q), gutter + (q + 0.5) * cell, 8);
    }
    const box = (r: number, q: number, lw: number) => {
      ctx.strokeStyle = c.ink;
      ctx.lineWidth = lw;
      ctx.strokeRect(gutter + q * cell, top + r * cell, cell, cell);
    };
    if (p.selected) box(p.selected[0], p.selected[1], 2.4);
    if (h) box(h[0], h[1], 1.5);
  }, [p.data, p.rows, p.cols, max, lo, c, h, p.selected?.[0], p.selected?.[1], cell, gutter, kind, p.showValues]);
  const at = (e: RPE | React.MouseEvent): [number, number] | null => {
    const b = canvas.current!.getBoundingClientRect();
    const q = Math.floor((e.clientX - b.left - gutter) / cell);
    const r = Math.floor((e.clientY - b.top - top) / cell);
    return r >= 0 && r < p.rows && q >= 0 && q < p.cols ? [r, q] : null;
  };
  return (
    <div ref={ref} style={{ position: 'relative', minHeight: H }}>
      <div className="scroll-x">
        <canvas
          ref={canvas} style={{ width: w, height: H, cursor: p.onPick ? 'pointer' : 'default', borderRadius: 3 }} role="img" aria-label={p.label}
          onPointerMove={(e) => { const q = at(e); if (q?.[0] !== h?.[0] || q?.[1] !== h?.[1]) { setH(q); if (q) p.onHover?.(q[0], q[1]); } }}
          onPointerLeave={() => setH(null)} onClick={(e) => { const q = at(e); if (q) p.onPick?.(q[0], q[1]); }}
        />
      </div>
      {h && (
        <Tip x={gutter + (h[1] + 0.5) * cell} y={top + h[0] * cell} W={Math.max(W, w)}>
          <span className="k">{p.rowName?.(h[0]) ?? `row ${h[0] + 1}`}, {p.colName?.(h[1]) ?? `column ${h[1] + 1}`}</span> <b>{f(p.data[h[0] * p.cols + h[1]])}</b>
        </Tip>
      )}
    </div>
  );
}

/** Colour key for a diverging or sequential scale. */
export function ScaleKey({ kind = 'diverging', lo, hi, label }: { kind?: 'diverging' | 'sequential'; lo: string; hi: string; label?: string }) {
  const c = useColors();
  const R = kind === 'diverging' ? c.diverging : c.sequential;
  const n = R.length / 3;
  const stops = [0, 0.25, 0.5, 0.75, 1].map((u) => { const i = Math.round(u * (n - 1)) * 3; return `rgb(${R[i]} ${R[i + 1]} ${R[i + 2]})`; });
  return (
    <span className="small muted row tight" style={{ display: 'inline-flex' }}>
      {label && <span>{label}</span>}<span>{lo}</span>
      <span style={{ width: 72, height: 9, borderRadius: 2, background: `linear-gradient(to right, ${stops.join(',')})` }} aria-hidden="true" /><span>{hi}</span>
    </span>
  );
}
