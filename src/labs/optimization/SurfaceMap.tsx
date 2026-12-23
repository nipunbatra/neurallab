import { useMemo, useRef, useState } from 'react';
import { fmt, tickLabel, ticks } from '../../ui/format';
import { useWidth } from '../../ui/controls';
import { Tip, contour, marker, useCanvas, type Domain } from '../../ui/plots';
import { mixRgb, hexToRgb, useColors } from '../../ui/theme';

export interface MapPath {
  key: string;
  name: string;
  color: string;
  /** Marker shape, so paths stay distinct without colour. */
  k: number;
  x: ArrayLike<number>;
  y: ArrayLike<number>;
  /** Vectors drawn from the current position, in data units. */
  vectors?: { dx: number; dy: number; kind: 'gradient' | 'momentum' }[];
}

/** Contour heights at quantiles of the visible values, packed towards the bottom. */
export function levels(v: ArrayLike<number>, n = 16): number[] {
  const s = Float64Array.from(Array.from(v).filter(Number.isFinite)).sort();
  if (!s.length) return [];
  return Array.from({ length: n }, (_, i) => s[Math.min(s.length - 1, Math.floor(s.length * ((i + 0.6) / n) ** 1.7))]).filter((q, i, a) => i === 0 || q > a[i - 1]);
}

const L = 40;
const B = 34;

export function SurfaceMap(p: {
  values: ArrayLike<number>;
  rows: number;
  cols: number;
  domain: Domain;
  xLabel: string;
  yLabel: string;
  zLabel: string;
  paths: MapPath[];
  /** Fraction of each path to draw, 0 to 1. */
  upto?: number;
  minima?: [number, number][];
  start?: [number, number];
  onStart?(x: number, y: number): void;
  aspect?: number;
  label: string;
  endLabel?: string;
}) {
  const c = useColors();
  const [ref, W] = useWidth<HTMLDivElement>(760);
  const w = Math.max(200, W - L - 8);
  const d = p.domain;
  const h = Math.round(w * (p.aspect ?? (d.y1 - d.y0) / (d.x1 - d.x0)));
  const px = (x: number) => ((x - d.x0) / (d.x1 - d.x0)) * w;
  const py = (y: number) => (1 - (y - d.y0) / (d.y1 - d.y0)) * h;
  const [hover, setHover] = useState<{ x: number; y: number } | null>(null);
  const drag = useRef(false);
  const lv = useMemo(() => levels(p.values), [p.values]);

  const base = useMemo(() => {
    if (typeof document === 'undefined') return null;
    const cv = document.createElement('canvas');
    cv.width = p.cols;
    cv.height = p.rows;
    const ctx = cv.getContext('2d')!;
    const img = ctx.createImageData(p.cols, p.rows);
    const hi = c.panelRgb;
    const lo = mixRgb(c.panelRgb, hexToRgb(c.depth), 0.42);
    for (let i = 0; i < p.rows * p.cols; i++) {
      const v = p.values[i];
      let b = 0;
      while (b < lv.length && v > lv[b]) b++;
      const q = mixRgb(lo, hi, Number.isFinite(v) ? b / Math.max(1, lv.length) : 1);
      img.data[4 * i] = q[0];
      img.data[4 * i + 1] = q[1];
      img.data[4 * i + 2] = q[2];
      img.data[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return cv;
  }, [p.values, p.rows, p.cols, c, lv]);

  const back = useCanvas(w, h, (ctx) => {
    if (!base) return;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(base, 0, 0, w, h);
    ctx.strokeStyle = c.ink3;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 0.8;
    const sx = w / p.cols, sy = h / p.rows;
    for (const q of lv) {
      const s = contour((r, k) => (Number.isFinite(p.values[r * p.cols + k]) ? p.values[r * p.cols + k] : 1e30), p.rows, p.cols, q);
      ctx.beginPath();
      for (let i = 0; i < s.length; i += 4) { ctx.moveTo((s[i] + 0.5) * sx, (s[i + 1] + 0.5) * sy); ctx.lineTo((s[i + 2] + 0.5) * sx, (s[i + 3] + 0.5) * sy); }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }, [base, p.values, lv, c]);

  const front = useCanvas(w, h, (ctx) => {
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    for (const [x, y] of p.minima ?? []) {
      ctx.strokeStyle = c.ink;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px(x) - 5, py(y)); ctx.lineTo(px(x) + 5, py(y)); ctx.moveTo(px(x), py(y) - 5); ctx.lineTo(px(x), py(y) + 5);
      ctx.stroke();
    }
    const n = (q: MapPath) => { let k = Math.max(1, Math.round((q.x.length - 1) * (p.upto ?? 1)) + 1); while (k > 1 && !Number.isFinite(q.x[k - 1])) k--; return k; };
    for (const pass of [0, 1])
      for (const q of p.paths) {
        const m = n(q);
        ctx.beginPath();
        for (let i = 0; i < m; i++) { const x = px(q.x[i]), y = py(q.y[i]); if (Math.abs(x) > 1e5 || Math.abs(y) > 1e5) break; if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
        ctx.strokeStyle = pass ? q.color : c.panel;
        ctx.globalAlpha = pass ? 1 : 0.8;
        ctx.lineWidth = pass ? 2 : 4.5;
        ctx.stroke();
        ctx.globalAlpha = 1;
        if (pass && m <= 90) {
          ctx.fillStyle = q.color;
          for (let i = 0; i < m - 1; i++) { ctx.beginPath(); ctx.arc(px(q.x[i]), py(q.y[i]), 1.9, 0, 7); ctx.fill(); }
        }
      }
    for (const q of p.paths) {
      const m = n(q) - 1;
      const x = px(q.x[m]), y = py(q.y[m]);
      for (const v of q.vectors ?? []) {
        let ex = (v.dx / (d.x1 - d.x0)) * w, ey = (-v.dy / (d.y1 - d.y0)) * h;
        const len = Math.hypot(ex, ey);
        if (len < 2) continue;
        // Arrow length is compressed so that huge and tiny vectors both stay readable.
        const show = Math.min(90, 14 + 16 * Math.log1p(len / 12));
        ex *= show / len; ey *= show / len;
        ctx.strokeStyle = ctx.fillStyle = v.kind === 'gradient' ? c.ink : q.color;
        ctx.lineWidth = 2;
        ctx.setLineDash(v.kind === 'gradient' ? [] : [5, 4]);
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + ex, y + ey); ctx.stroke();
        ctx.setLineDash([]);
        const a = Math.atan2(ey, ex);
        ctx.beginPath(); ctx.moveTo(x + ex + 5 * Math.cos(a), y + ey + 5 * Math.sin(a));
        ctx.lineTo(x + ex + 5 * Math.cos(a + 2.4), y + ey + 5 * Math.sin(a + 2.4)); ctx.lineTo(x + ex + 5 * Math.cos(a - 2.4), y + ey + 5 * Math.sin(a - 2.4)); ctx.fill();
      }
      marker(ctx, q.k, x, y, 5.5);
      ctx.fillStyle = q.color; ctx.fill();
      ctx.strokeStyle = c.panel; ctx.lineWidth = 2; ctx.stroke();
    }
    if (p.start) {
      ctx.beginPath(); ctx.arc(px(p.start[0]), py(p.start[1]), 7, 0, 7);
      ctx.fillStyle = c.panel; ctx.fill(); ctx.strokeStyle = c.ink; ctx.lineWidth = 2.5; ctx.stroke();
    }
  }, [p.paths, p.upto, p.start, p.minima, p.domain, c]);

  const at = (e: React.PointerEvent) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(w, e.clientX - r.left)), y = Math.max(0, Math.min(h, e.clientY - r.top));
    return { x: d.x0 + (x / w) * (d.x1 - d.x0), y: d.y1 - (y / h) * (d.y1 - d.y0) };
  };
  const cell = hover && { r: Math.min(p.rows - 1, Math.floor(((d.y1 - hover.y) / (d.y1 - d.y0)) * p.rows)), c: Math.min(p.cols - 1, Math.floor(((hover.x - d.x0) / (d.x1 - d.x0)) * p.cols)) };
  const step = (dx: number, dy: number) => p.start && p.onStart?.(Math.max(d.x0, Math.min(d.x1, p.start[0] + dx)), Math.max(d.y0, Math.min(d.y1, p.start[1] + dy)));
  return (
    <div ref={ref} style={{ position: 'relative' }}>
      <svg width={w + L + 8} height={h + B} className="chart" style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }} aria-hidden>
        {ticks(d.x0, d.x1, 6).map((t) => <text key={t} x={L + px(t)} y={h + 15} textAnchor="middle">{tickLabel(t)}</text>)}
        {ticks(d.y0, d.y1, 5).map((t) => <text key={t} x={L - 6} y={py(t) + 4} textAnchor="end">{tickLabel(t)}</text>)}
        <text x={L + w / 2} y={h + 30} textAnchor="middle">{p.xLabel}</text>
        <text transform={`translate(11 ${h / 2}) rotate(-90)`} textAnchor="middle">{p.yLabel}</text>
      </svg>
      <div
        style={{ position: 'relative', marginLeft: L, width: w, height: h, marginBottom: B, borderRadius: 4, overflow: 'hidden', cursor: p.onStart ? 'crosshair' : 'default', touchAction: p.onStart ? 'none' : undefined }}
        role={p.onStart ? 'application' : 'img'} tabIndex={p.onStart ? 0 : undefined}
        aria-label={`${p.label}${p.onStart ? '. Click to move the starting point, or use the arrow keys.' : ''}`}
        onPointerDown={(e) => { if (!p.onStart) return; drag.current = true; e.currentTarget.setPointerCapture(e.pointerId); const q = at(e); p.onStart(q.x, q.y); }}
        onPointerMove={(e) => { const q = at(e); setHover(q); if (drag.current) p.onStart?.(q.x, q.y); }}
        onPointerUp={() => { drag.current = false; }}
        onPointerLeave={() => setHover(null)}
        onKeyDown={(e) => {
          const s = (d.x1 - d.x0) / 60;
          const m = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] }[e.key];
          if (m) { e.preventDefault(); step(m[0], m[1]); }
        }}
      >
        <canvas ref={back} style={{ width: w, height: h, position: 'absolute' }} />
        <canvas ref={front} style={{ width: w, height: h, position: 'absolute' }} />
      </div>
      {hover && cell && !drag.current && <Tip x={L + px(hover.x)} y={py(hover.y)} W={W}><b>{p.zLabel} {fmt(p.values[cell.r * p.cols + cell.c], 4)}</b><br />{p.xLabel} {fmt(hover.x)}, {p.yLabel} {fmt(hover.y)}</Tip>}
    </div>
  );
}
