import { useMemo, useRef, useState } from 'react';
import { centreDigit, dab } from '../../cnn/images';
import type { CnnSnap, CnnStatic, Which } from '../../cnn/config';
import { poolImages } from '../../data/digits';
import { RNG } from '../../engine/rng';
import { Key } from '../../ui/charts';
import { Button, Check, Panel, Segmented } from '../../ui/controls';
import { pct } from '../../ui/format';
import { useCanvas } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { Pixels, paint } from './Pixels';

/** The image both networks look at: one of the validation digits, or a drawing. */
export type Source = { kind: 'val'; i: number } | { kind: 'drawn'; px: Float32Array; centre: boolean };

export const valImage = (s: CnnStatic, i: number): Float32Array => Float32Array.from(s.valX.subarray(i * s.size ** 2, (i + 1) * s.size ** 2), (v) => v / 255);

export function toInput(s: Source, info: CnnStatic): { px: Float32Array; label: number | null } {
  if (s.kind === 'val') return { px: valImage(info, s.i), label: info.valY[s.i] };
  const px = (s.centre && centreDigit(s.px)) || s.px;
  return { px: info.size === 14 ? poolImages(px, 28, 2) : px, label: null };
}

export const NAME: Record<Which, string> = { cnn: 'Convolutional', dense: 'Dense' };
const best = (p: ArrayLike<number>) => { let b = 0; for (let k = 1; k < p.length; k++) if (p[k] > p[b]) b = k; return b; };

export function DigitPanel({ info, snap, source, setSource }: { info: CnnStatic; snap: CnnSnap; source: Source; setSource(s: Source): void }) {
  const [pen, setPen] = useState<'draw' | 'erase'>('draw');
  const [page, setPage] = useState(0);
  const drawing = useRef<{ px: Float32Array; last: [number, number] } | null>(null);
  const c = useColors();
  const S = 196;
  const shown = useMemo(() => (source.kind === 'drawn' ? { px: source.px, size: 28 } : { px: valImage(info, source.i), size: info.size }), [source, info]);
  const ref = useCanvas(S, S, (ctx) => paint(ctx, c, shown.px, shown.size, shown.size, 1, 'ink', 0, 0, S, S), [shown, c]);
  const centre = source.kind === 'drawn' ? source.centre : true;
  const empty = source.kind === 'drawn' && !source.px.some((v) => v > 0.1);

  const stroke = (e: React.PointerEvent, first: boolean) => {
    const r = e.currentTarget.getBoundingClientRect();
    const y = ((e.clientY - r.top) / r.height) * 28;
    const x = ((e.clientX - r.left) / r.width) * 28;
    if (first) drawing.current = { px: source.kind === 'drawn' ? source.px : new Float32Array(784), last: [y, x] };
    const d = drawing.current;
    if (!d) return;
    const n = Math.max(1, Math.ceil(Math.hypot(y - d.last[0], x - d.last[1]) / 0.6));
    for (let k = 1; k <= n; k++) d.px = dab(d.px, 28, d.last[0] + ((y - d.last[0]) * k) / n, d.last[1] + ((x - d.last[1]) * k) / n, pen === 'erase' ? 1.8 : 0.9, pen === 'erase');
    d.last = [y, x];
    setSource({ kind: 'drawn', px: d.px, centre });
  };

  // One validation image of each digit; the button beside them moves on to the next ten.
  const picks = useMemo(() => {
    const order = new RNG(page + 1).permutation(info.valY.length);
    return Array.from({ length: 10 }, (_, k) => order.find((i) => info.valY[i] === k)!);
  }, [info, page]);

  return (
    <Panel w={6} title="Give both networks a digit" note="Draw in the square, or pick an image neither network trained on.">
      <div className="cnn-digit">
        <div className="stack tight">
          <canvas
            ref={ref} className="cnn-draw" style={{ width: S, height: S }} role="img" aria-label="Drawing area. Pick one of the images below to use the keyboard."
            onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); stroke(e, true); }} onPointerMove={(e) => { if (drawing.current) stroke(e, false); }}
            onPointerUp={() => { drawing.current = null; }} onPointerCancel={() => { drawing.current = null; }}
          />
          <div className="row tight">
            <Segmented label="Pen" value={pen} onChange={setPen} options={[{ value: 'draw', label: 'Pen' }, { value: 'erase', label: 'Eraser' }]} />
            <Button size="sm" onClick={() => setSource({ kind: 'drawn', px: new Float32Array(784), centre })}>Clear</Button>
          </div>
          {snap.label !== null && <p>The correct answer is <b>{snap.label}</b>.</p>}
          {source.kind === 'drawn' && (
            <div className="row tight" style={{ flexWrap: 'nowrap', alignItems: 'flex-start' }}>
              <Pixels data={snap.image} h={info.size} w={info.size} width={42} label="The image as the networks receive it" />
              <Check label="Scale and centre it like the training images" checked={centre} onChange={(v) => setSource({ ...source, centre: v })} />
            </div>
          )}
        </div>
        <div className="grow">
          <div className="cnn-verdict">
            {(['cnn', 'dense'] as const).map((w, k) => {
              const b = best(snap.probs[w]);
              return <div key={w}><span className="small muted"><Key color={c.cat[k]} shape="box" /> {NAME[w]}</span><strong>{empty ? '–' : b}</strong>{!empty && <span className="small muted">{pct(snap.probs[w][b])}</span>}</div>;
            })}
          </div>
          <table className="cnn-probs" aria-label="Probability of each digit">
            <thead className="sr"><tr><th>Digit</th><th>Bars</th><th>Convolutional</th><th>Dense</th></tr></thead>
            <tbody>{Array.from({ length: 10 }, (_, k) => (
              <tr key={k}>
                <th scope="row">{k}</th>
                <td className="bars" aria-hidden="true">{(['cnn', 'dense'] as const).map((w, j) => <i key={w} style={{ width: `${snap.probs[w][k] * 100}%`, background: c.cat[j] }} />)}</td>
                <td className="n">{pct(snap.probs.cnn[k], 0)}</td><td className="n">{pct(snap.probs.dense[k], 0)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </div>
      <div className="cnn-picks">
        {picks.map((i) => (
          <button key={i} type="button" aria-pressed={source.kind === 'val' && source.i === i} aria-label={`Use this ${info.valY[i]}`} onClick={() => setSource({ kind: 'val', i })}>
            <Pixels data={valImage(info, i)} h={info.size} w={info.size} width={32} label="" />
          </button>
        ))}
        <Button size="sm" variant="quiet" icon="reset" aria-label="Show ten other digits" onClick={() => setPage((p) => p + 1)} />
      </div>
    </Panel>
  );
}
