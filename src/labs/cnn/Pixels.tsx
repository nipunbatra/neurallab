/** Small images drawn pixel for pixel, with outlines in pixel coordinates and pointer or arrow-key selection. */
import type { CSSProperties, KeyboardEvent, PointerEvent } from 'react';
import type { Region } from '../../cnn/net';
import { useCanvas } from '../../ui/plots';
import { useColors, type Colors } from '../../ui/theme';

const scratch = typeof document !== 'undefined' ? document.createElement('canvas') : (null as never);

export type Shade = 'ink' | 'signed';
export function paint(ctx: CanvasRenderingContext2D, c: Colors, data: ArrayLike<number>, h: number, w: number, max: number, shade: Shade, x: number, y: number, W: number, H: number): void {
  const img = new ImageData(w, h);
  const ramp = shade === 'ink' ? c.sequential : c.diverging;
  for (let i = 0; i < h * w; i++) {
    const v = data[i] / (max || 1);
    const q = (shade === 'ink' ? Math.round(Math.max(0, Math.min(1, v)) * 255) : Math.round((Math.max(-1, Math.min(1, v)) + 1) * 128)) * 3;
    img.data.set([ramp[q], ramp[q + 1], ramp[q + 2], 255], 4 * i);
  }
  scratch.width = w;
  scratch.height = h;
  scratch.getContext('2d')!.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(scratch, x, y, W, H);
}

export interface Box { region: Region; dash?: boolean }

export function Pixels(p: {
  data: ArrayLike<number>; h: number; w: number; width: number; max?: number; shade?: Shade; label: string;
  boxes?: Box[];
  /** Cells of empty margin, so regions that reach into the padding stay visible. */
  margin?: number;
  /** Current position; arrow keys move it. */
  at?: [number, number] | null;
  onPoint?(r: number, c: number): void;
  style?: CSSProperties;
}) {
  const c = useColors();
  const m = p.margin ?? 0;
  const cell = p.width / (p.w + 2 * m);
  const height = Math.round(cell * (p.h + 2 * m));
  const key = p.boxes?.map((b) => Object.values(b.region).join() + b.dash).join(';');
  const ref = useCanvas(p.width, height, (ctx) => {
    if (m) {
      ctx.fillStyle = c.sunk;
      ctx.fillRect(0, 0, p.width, height);
    }
    paint(ctx, c, p.data, p.h, p.w, p.max ?? 1, p.shade ?? 'ink', m * cell, m * cell, p.w * cell, p.h * cell);
    if (m) {
      ctx.strokeStyle = c.lineStrong;
      ctx.lineWidth = 1;
      ctx.strokeRect(m * cell + 0.5, m * cell + 0.5, p.w * cell - 1, p.h * cell - 1);
    }
    for (const b of p.boxes ?? []) {
      const clip = (v: number, hi: number) => Math.max(1, Math.min(hi - 1, (v + m) * cell));
      const x0 = clip(b.region.c0, p.width), x1 = clip(b.region.c1 + 1, p.width), y0 = clip(b.region.r0, height), y1 = clip(b.region.r1 + 1, height);
      // A light line inside a dark one stays visible on any pixel colour.
      for (const [col, lw] of [[c.panel, 4], [c.ink, 2]] as const) {
        ctx.strokeStyle = col;
        ctx.lineWidth = lw;
        ctx.setLineDash(b.dash && lw === 2 ? [4, 3] : []);
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      }
      ctx.setLineDash([]);
    }
  }, [p.data, p.h, p.w, p.max, p.shade, key, m, c]);
  const point = (e: PointerEvent) => {
    const r = e.currentTarget.getBoundingClientRect();
    const y = Math.floor(((e.clientY - r.top) / r.height) * (p.h + 2 * m)) - m;
    const x = Math.floor(((e.clientX - r.left) / r.width) * (p.w + 2 * m)) - m;
    if (y >= 0 && x >= 0 && y < p.h && x < p.w) p.onPoint!(y, x);
  };
  const move = (e: KeyboardEvent) => {
    const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
    if (!d) return;
    e.preventDefault();
    const [r, q] = p.at ?? [p.h >> 1, p.w >> 1];
    p.onPoint!(Math.max(0, Math.min(p.h - 1, r + d[0])), Math.max(0, Math.min(p.w - 1, q + d[1])));
  };
  const canvas = <canvas ref={ref} style={{ width: p.width, height, borderRadius: 3, ...p.style }} aria-hidden={p.onPoint || !p.label ? true : undefined} role={p.onPoint || !p.label ? undefined : 'img'} aria-label={p.onPoint ? undefined : p.label} />;
  if (!p.onPoint) return canvas;
  return (
    <button type="button" className="cnn-pixels" aria-label={p.label} onPointerMove={(e) => { if (e.pointerType === 'mouse' || e.buttons) point(e); }} onPointerDown={point} onKeyDown={move}>{canvas}</button>
  );
}
