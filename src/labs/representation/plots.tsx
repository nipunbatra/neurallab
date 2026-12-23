/** Drawing for the representation lab: maps with one glyph per point, thumbnails and similarity matrices. */
import { useMemo, useState, type ReactNode } from 'react';
import type { Fixed } from '../../repr/task';
import { Panel, Slider, useWidth } from '../../ui/controls';
import { fmt } from '../../ui/format';
import { Tip, marker, useCanvas } from '../../ui/plots';
import { divergingCss, sequentialCss, useColors, type Colors } from '../../ui/theme';

/** Classes that carry colour, in order. The others stay grey; the glyph says which class a point has. */
export type Tint = number[];
export const defaultTint = (f: Pick<Fixed, 'K'>): Tint => (f.K === 10 ? [4, 7, 9] : Array.from({ length: Math.min(f.K, 6) }, (_, k) => k));

export function colorOf(c: Colors, f: Fixed, tint: Tint, i: number): string {
  if (f.t) return sequentialCss(c, 0.18 + 0.82 * f.t[i]);
  const k = f.K === 1 ? -1 : tint.indexOf(f.y[i]);
  return k < 0 ? c.ink3 : c.cat[k % 6];
}

interface MapProps {
  fixed: Fixed;
  xy: Float32Array;
  tint: Tint;
  label: string;
  /** Height over width. */
  aspect?: number;
  /** Dots instead of glyphs, no tooltip. */
  small?: boolean;
  selected?: number | null;
  /** Lines are drawn from the selected point to these. */
  links?: ArrayLike<number>;
  onPick?(i: number): void;
}

/** A map without axes: equal units in both directions, scaled to fit. */
export function MapPlot({ fixed, xy, tint, label, aspect = 0.8, small, selected = null, links, onPick }: MapProps) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const c = useColors();
  const [hover, setHover] = useState<number | null>(null);
  const H = Math.round(W * aspect);
  const n = xy.length / 2;
  const place = useMemo(() => {
    let [a, b, d, e] = [Infinity, -Infinity, Infinity, -Infinity];
    for (let i = 0; i < n; i++) { a = Math.min(a, xy[2 * i]); b = Math.max(b, xy[2 * i]); d = Math.min(d, xy[2 * i + 1]); e = Math.max(e, xy[2 * i + 1]); }
    const pad = small ? 7 : 16;
    const s = Math.min((W - 2 * pad) / Math.max(b - a, 1e-12), (H - 2 * pad) / Math.max(e - d, 1e-12));
    return { x: (i: number) => W / 2 + (xy[2 * i] - (a + b) / 2) * s, y: (i: number) => H / 2 - (xy[2 * i + 1] - (d + e) / 2) * s };
  }, [xy, W, H, n, small]);
  const glyphs = !small && !fixed.t && fixed.K > 1;
  const canvas = useCanvas(W, H, (ctx) => {
    ctx.fillStyle = c.mid;
    ctx.fillRect(0, 0, W, H);
    // Coloured classes are drawn last, so grey points never cover them.
    const rows = Array.from({ length: n }, (_, i) => i);
    if (!fixed.t) rows.sort((a, b) => Number(tint.includes(fixed.y[a])) - Number(tint.includes(fixed.y[b])));
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = `600 ${W < 420 ? 10 : 12}px ${getComputedStyle(document.body).fontFamily}`;
    for (const i of rows) {
      ctx.fillStyle = colorOf(c, fixed, tint, i);
      if (glyphs) ctx.fillText(fixed.names[fixed.y[i]], place.x(i), place.y(i));
      else {
        const k = fixed.t || fixed.K === 1 ? 0 : Math.max(0, tint.indexOf(fixed.y[i]));
        marker(ctx, k, place.x(i), place.y(i), small ? 1.7 : 3);
        ctx.fill();
      }
    }
    if (selected !== null && selected < n) {
      ctx.strokeStyle = c.ink;
      ctx.lineWidth = small ? 1 : 1.2;
      if (links) for (let r = 0; r < links.length; r++) {
        ctx.beginPath();
        ctx.moveTo(place.x(selected), place.y(selected));
        ctx.lineTo(place.x(links[r]), place.y(links[r]));
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(place.x(selected), place.y(selected), small ? 4.5 : 10, 0, 2 * Math.PI);
      ctx.lineWidth = small ? 1.8 : 2.4;
      ctx.stroke();
    }
  }, [place, fixed, tint, c, selected, links, glyphs]);
  const nearest = (e: React.PointerEvent | React.MouseEvent): number | null => {
    const b = e.currentTarget.getBoundingClientRect();
    const [mx, my] = [e.clientX - b.left, e.clientY - b.top];
    let best = -1;
    let bd = small ? Infinity : 900;
    for (let i = 0; i < n; i++) { const q = (place.x(i) - mx) ** 2 + (place.y(i) - my) ** 2; if (q < bd) { bd = q; best = i; } }
    return best < 0 ? null : best;
  };
  return (
    <div ref={ref} style={{ position: 'relative' }}>
      <canvas
        ref={canvas} role="img" aria-label={label} style={{ width: '100%', height: H, display: 'block', borderRadius: 4, cursor: onPick ? 'pointer' : undefined }}
        onPointerMove={small ? undefined : (e) => setHover(e.pointerType === 'mouse' ? nearest(e) : null)} onPointerLeave={() => setHover(null)}
        onClick={onPick && ((e) => { const i = nearest(e); if (i !== null) onPick(i); })}
      />
      {hover !== null && hover < n && <Tip x={place.x(hover)} y={place.y(hover)} W={W}><Thumb fixed={fixed} i={hover} size={52} /><div>{nameOf(fixed, hover)}</div></Tip>}
    </div>
  );
}

export const nameOf = (f: Fixed, i: number): string => (f.side ? `Digit ${f.names[f.y[i]]}` : f.t ? `${Math.round(f.t[i] * 100)}% along the sheet` : f.K === 1 ? `Point ${i + 1}` : `Cluster ${f.names[f.y[i]]}`);

/** An image, or for other data one coloured cell per coordinate. */
export function Thumb({ fixed, i, size = 40, data }: { fixed: Fixed; i: number; size?: number; data?: Float32Array }) {
  const c = useColors();
  const { d, side } = fixed;
  const X = data ?? fixed.X;
  const cols = side ?? (d < 5 ? d : Math.ceil(Math.sqrt(d)));
  const rows = Math.ceil(d / cols);
  const scale = useMemo(() => { let m = 1e-9; for (let j = 0; j < Math.min(fixed.X.length, 200 * d); j++) m = Math.max(m, Math.abs(fixed.X[j])); return m; }, [fixed]);
  const ref = useCanvas(size, size, (ctx) => {
    const s = size / cols;
    for (let j = 0; j < d; j++) {
      const v = X[i * d + j];
      ctx.fillStyle = side ? sequentialCss(c, v) : divergingCss(c, v / scale);
      // Slight overlap hides seams between cells at fractional sizes.
      ctx.fillRect((j % cols) * s, Math.floor(j / cols) * (size / rows), s + 0.4, size / rows + 0.4);
    }
  }, [X, i, c, size, scale]);
  return <canvas ref={ref} style={{ width: size, height: size, borderRadius: 3, display: 'block' }} aria-hidden="true" />;
}

/** Rows used by the similarity matrices: classes in order, evenly thinned. */
export function orderedRows(f: Fixed, limit = 240): number[] {
  const all = Array.from({ length: f.n }, (_, i) => i).sort((a, b) => (f.t ? f.t[a] - f.t[b] : f.y[a] - f.y[b]) || a - b);
  const every = Math.max(1, f.n / limit);
  return Array.from({ length: Math.min(limit, f.n) }, (_, r) => all[Math.floor(r * every)]);
}

/** A square matrix of pairwise values in class order, with thin rules between the classes and a block readout. */
export function PairMatrix({ data, rows, fixed, kind, label }: { data: Float32Array; rows: number[]; fixed: Fixed; kind: 'diverging' | 'sequential'; label: string }) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const c = useColors();
  const m = rows.length;
  const gutter = fixed.K > 1 && !fixed.t ? 16 : 0;
  const S = Math.max(0, W - gutter);
  const [hover, setHover] = useState<{ a: number; b: number; x: number; y: number } | null>(null);
  const edges = useMemo(() => { const e = [0]; for (let r = 1; r < m; r++) if (fixed.y[rows[r]] !== fixed.y[rows[r - 1]]) e.push(r); return [...e, m]; }, [rows, fixed]);
  const image = useMemo(() => {
    const cv = document.createElement('canvas');
    cv.width = cv.height = m;
    const img = new ImageData(m, m);
    const ramp = kind === 'diverging' ? c.diverging : c.sequential;
    for (let i = 0; i < m * m; i++) {
      const v = data[i];
      // On the diverging ramp the first colour marks similar pairs.
      const q = 3 * (kind === 'diverging' ? Math.round((1 - Math.max(-1, Math.min(1, v))) * 128) : Math.round(Math.max(0, Math.min(1, v)) * 255));
      img.data.set([ramp[q], ramp[q + 1], ramp[q + 2], 255], 4 * i);
    }
    cv.getContext('2d')!.putImageData(img, 0, 0);
    return cv;
  }, [data, m, kind, c]);
  const canvas = useCanvas(W, W, (ctx) => {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(image, gutter, 0, S, S);
    if (!gutter) return;
    ctx.fillStyle = c.ink2;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = `11px ${getComputedStyle(document.body).fontFamily}`;
    for (let k = 0; k + 1 < edges.length; k++) {
      const mid = ((edges[k] + edges[k + 1]) / 2 / m) * S;
      const name = fixed.names[fixed.y[rows[edges[k]]]];
      ctx.fillText(name, 7, mid);
      ctx.fillText(name, gutter + mid, S + 9);
    }
    ctx.strokeStyle = c.panel;
    ctx.lineWidth = 1;
    for (const e of edges.slice(1, -1)) {
      const p = (e / m) * S;
      ctx.beginPath();
      ctx.moveTo(gutter + p, 0); ctx.lineTo(gutter + p, S); ctx.moveTo(gutter, p); ctx.lineTo(W, p);
      ctx.stroke();
    }
  }, [image, W, S, gutter, edges, c]);
  const block = (r: number) => { let k = 0; while (edges[k + 1] <= r) k++; return k; };
  const mean = hover && (() => {
    let [s, q] = [0, 0];
    for (let r = edges[hover.a]; r < edges[hover.a + 1]; r++) for (let k = edges[hover.b]; k < edges[hover.b + 1]; k++) if (r !== k) { s += data[r * m + k]; q++; }
    return s / Math.max(1, q);
  })();
  const name = (k: number) => fixed.names[fixed.y[rows[edges[k]]]];
  return (
    <div ref={ref} style={{ position: 'relative' }}>
      <canvas
        ref={canvas} role="img" aria-label={label} style={{ width: '100%', height: W, display: 'block' }} onPointerLeave={() => setHover(null)}
        onPointerMove={(e) => {
          const b = e.currentTarget.getBoundingClientRect();
          const [x, y] = [e.clientX - b.left, e.clientY - b.top];
          const [r, k] = [Math.floor((y / S) * m), Math.floor(((x - gutter) / S) * m)];
          setHover(r >= 0 && k >= 0 && r < m && k < m ? { a: block(r), b: block(k), x, y } : null);
        }}
      />
      {hover && <Tip x={hover.x} y={hover.y} W={W}>{name(hover.a)} and {name(hover.b)}<div>average {fmt(mean!, 2)}</div></Tip>}
    </div>
  );
}

/** The two sheets as they lie in three dimensions, seen from a direction you choose. */
export function Sheet({ fixed, selected, links }: { fixed: Fixed; selected: number; links?: ArrayLike<number> }) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const c = useColors();
  const [turn, setTurn] = useState(25);
  const H = Math.round(W * 0.62);
  const canvas = useCanvas(W, H, (ctx) => {
    ctx.fillStyle = c.mid;
    ctx.fillRect(0, 0, W, H);
    const { X, n, t } = fixed;
    const a = (turn * Math.PI) / 180;
    const tilt = 0.35;
    let r = 0;
    for (let i = 0; i < 3 * n; i += 3) r = Math.max(r, Math.hypot(X[i], X[i + 1], X[i + 2]));
    const s = (Math.min(W, H) / 2 - 6) / r;
    // Turn about the vertical axis, then tip the camera down a little.
    const P = Array.from({ length: n }, (_, i) => {
      const [x, y, z] = [X[3 * i], X[3 * i + 1], X[3 * i + 2]];
      const u = Math.cos(a) * x + Math.sin(a) * y;
      const v = -Math.sin(a) * x + Math.cos(a) * y;
      return { i, x: W / 2 + u * s, y: H / 2 - (Math.cos(tilt) * z + Math.sin(tilt) * v) * s, depth: Math.cos(tilt) * v - Math.sin(tilt) * z };
    });
    for (const q of [...P].sort((p, w) => w.depth - p.depth)) {
      marker(ctx, 0, q.x, q.y, 2.4);
      ctx.fillStyle = sequentialCss(c, 0.18 + 0.82 * t![q.i]);
      ctx.fill();
    }
    ctx.strokeStyle = c.ink;
    ctx.lineWidth = 1.2;
    if (links) for (let k = 0; k < links.length; k++) { ctx.beginPath(); ctx.moveTo(P[selected].x, P[selected].y); ctx.lineTo(P[links[k]].x, P[links[k]].y); ctx.stroke(); }
    ctx.beginPath();
    ctx.arc(P[selected].x, P[selected].y, 8, 0, 2 * Math.PI);
    ctx.lineWidth = 2.4;
    ctx.stroke();
  }, [fixed, turn, c, selected, links]);
  return (
    <Panel title="The input in three dimensions">
      <div ref={ref}><canvas ref={canvas} role="img" aria-label={`The sheet in three dimensions, turned by ${turn} degrees`} style={{ width: '100%', height: H, display: 'block', borderRadius: 4 }} /></div>
      <div style={{ marginTop: 8 }}><Slider label="Turn" value={turn} min={0} max={360} step={5} onChange={setTurn} format={(v) => `${v}°`} /></div>
      <p className="small muted" style={{ marginTop: 6 }}>All scores use straight-line distances in this space, not distances along the sheet.</p>
    </Panel>
  );
}

export function TintChips({ fixed, tint, onChange }: { fixed: Fixed; tint: Tint; onChange(t: Tint): void }) {
  const c = useColors();
  if (fixed.K < 2 || fixed.t) return null;
  return (
    <div className="chips" role="group" aria-label="Classes in colour">
      {fixed.names.map((name, k) => {
        const slot = tint.indexOf(k);
        // A class keeps its colour while others are switched on and off.
        const toggle = () => {
          if (slot >= 0) { onChange(tint.map((q) => (q === k ? -1 : q))); return; }
          const free = tint.indexOf(-1);
          if (free >= 0) onChange(tint.map((q, j) => (j === free ? k : q)));
          else if (tint.length < 6) onChange([...tint, k]);
        };
        return <button key={name} type="button" className="chip" aria-pressed={slot >= 0} style={slot >= 0 ? { background: 'none', color: 'var(--ink)', borderColor: c.cat[slot], boxShadow: `inset 0 -3px 0 ${c.cat[slot]}` } : { color: 'var(--ink-2)' }} onClick={toggle}>{name}</button>;
      })}
    </div>
  );
}

export const Column = ({ children, w }: { children: ReactNode; w: 'w5' | 'w6' | 'w7' }) => <div className={`${w} rep-col`}>{children}</div>;
/** On a phone the columns merge, and `n` decides the order. */
export const At = ({ n, children }: { n: number; children: ReactNode }) => (children ? <div style={{ order: n }}>{children}</div> : null);
