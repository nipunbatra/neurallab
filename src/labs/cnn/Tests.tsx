import { useEffect, useMemo, useRef, useState } from 'react';
import { shiftImage } from '../../cnn/images';
import type { CnnSnap, CnnStatic, Which } from '../../cnn/config';
import { Bars } from '../../ui/charts';
import { Button, Modal, Note, Panel, Progress, Segmented, Slider, toast } from '../../ui/controls';
import { int, pct, plural } from '../../ui/format';
import { Heatmap, ScaleKey } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { NAME, valImage, type Source } from './Digit';
import { Pixels } from './Pixels';

type Call = <T>(name: string, args?: unknown[], refresh?: boolean) => Promise<T>;
interface Shifted { cnn: number; dense: number; n: number; step: number }
const R = 4;
const D = 2 * R + 1;
const moved = (dx: number, dy: number) => {
  const part = (v: number, a: string, b: string) => (v === 0 ? '' : `${plural(Math.abs(v), 'pixel')} ${v > 0 ? a : b}`);
  return [part(dx, 'right', 'left'), part(dy, 'down', 'up')].filter(Boolean).join(' and ') || 'not moved';
};

export function ShiftTest({ info, snap, call, averaged }: { info: CnnStatic; snap: CnnSnap; call: Call; averaged: boolean }) {
  const c = useColors();
  const [d, setD] = useState<[number, number]>([2, 0]);
  const [now, setNow] = useState<Shifted | null>(null);
  const [map, setMap] = useState<{ cnn: number[]; dense: number[]; from: number; step: number; done: number } | null>(null);
  const run = useRef(0);
  const latest = useRef('');
  useEffect(() => { run.current++; setMap(null); setNow(null); }, [info]);
  useEffect(() => () => { run.current++; }, []);
  // The accuracy follows the sliders, and is measured again whenever training pauses or a kernel is edited.
  const measure = () => {
    const key = `${d}`;
    latest.current = key;
    call<Shifted>('shift', d).then((v) => { if (latest.current === key) setNow(v); }).catch((e: Error) => toast(e.message));
  };
  const settled = useRef(0);
  useEffect(() => {
    clearTimeout(settled.current);
    settled.current = window.setTimeout(measure, 250);
    return () => clearTimeout(settled.current);
  }, [d, snap.now.cnn, info]);

  const sweep = async () => {
    const id = ++run.current;
    const out = { cnn: Array<number>(D * D).fill(NaN), dense: Array<number>(D * D).fill(NaN) };
    // From the middle outwards, so the most telling cells fill first.
    const cells = Array.from({ length: D * D }, (_, i) => i).sort((a, b) => Math.hypot((a % D) - R, Math.floor(a / D) - R) - Math.hypot((b % D) - R, Math.floor(b / D) - R));
    let from = 0;
    for (let q = 0; q < cells.length; q++) {
      const i = cells[q];
      const v = await call<Shifted>('shift', [(i % D) - R, Math.floor(i / D) - R]).catch(() => null);
      if (!v || run.current !== id) return;
      if (!q) from = v.step;
      out.cnn[i] = v.cnn;
      out.dense[i] = v.dense;
      setMap({ cnn: out.cnn.slice(), dense: out.dense.slice(), from, step: v.step, done: (q + 1) / cells.length });
    }
  };
  const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
  return (
    <Panel title="Move every digit" note="Neither network was trained on shifted images. Move all validation digits by the same amount and see how many each network still reads.">
      <div className="cnn-shift">
        <Pixels data={shiftImage(snap.image, info.size, d[0], d[1])} h={info.size} w={info.size} width={112} label={`The digit, ${moved(...d)}`} />
        <div className="grow stack tight">
          <Slider label="Pixels to the right" value={d[0]} min={-8} max={8} step={1} int onChange={(v) => setD([v, d[1]])} />
          <Slider label="Pixels down" value={d[1]} min={-8} max={8} step={1} int onChange={(v) => setD([d[0], v])} />
        </div>
      </div>
      {now && (
        <div style={{ marginTop: '0.8rem' }}>
          <Bars max={1} format={(v) => pct(v)} items={[{ key: 'cnn', label: NAME.cnn, value: now.cnn, color: c.cat[0] }, { key: 'dense', label: NAME.dense, value: now.dense, color: c.cat[1] }]} />
          <p className="small muted" style={{ marginTop: 6 }}>Accuracy on {int(now.n)} validation digits, {moved(...d)}. Guessing scores 10%.</p>
        </div>
      )}
      <div className="cnn-pair" style={{ marginTop: '0.8rem' }}>
        {map && (['cnn', 'dense'] as const).map((w) => (
          <figure key={w}>
            <figcaption className="small">{NAME[w]}{map.done === 1 && <span className="muted">, {pct(mean(map[w]))} on average</span>}</figcaption>
            <Heatmap
              data={map[w]} rows={D} cols={D} min={0} max={1} kind="sequential" label={`${NAME[w]} network: accuracy for each shift`} showValues={false} maxCell={24} format={(v) => pct(v)}
              rowName={(i) => (i === R ? 'not moved vertically' : moved(0, i - R))} colName={(j) => (j === R ? 'not moved sideways' : moved(j - R, 0))} onPick={(r, q) => setD([q - R, r - R])} selected={Math.abs(d[0]) <= R && Math.abs(d[1]) <= R ? [d[1] + R, d[0] + R] : null}
            />
          </figure>
        ))}
      </div>
      {map && <div style={{ margin: '0.4rem 0' }}><ScaleKey kind="sequential" label="Accuracy" lo="0%" hi="100%" /></div>}
      {map && map.done < 1 ? <Progress value={map.done} label={`${Math.round(map.done * D * D)} of ${D * D} shifts`} onStop={() => { run.current++; setMap(null); }} />
        : <Button size="sm" onClick={() => void sweep()}>{map ? 'Measure all shifts again' : `Measure all ${D * D} shifts up to ${R} pixels`}</Button>}
      {map && map.from !== map.step && map.done === 1 && <p className="small muted" style={{ marginTop: 6 }}>Training was running, so the cells come from different weights, between steps {int(map.from)} and {int(map.step)}. Pause and measure again for one consistent map.</p>}
      {map && map.from === map.step && map.step !== snap.step && map.done === 1 && <p className="small muted" style={{ marginTop: 6 }}>The maps were measured at step {int(map.step)}. Training has moved on since.</p>}
      <p className="small muted" style={{ marginTop: '0.7rem' }}>
        A convolution finds the same shape wherever it is, so its feature maps move along with the digit. {averaged
          ? 'This network averages each map before its output layer, so the position itself carries no weight. Strides, pooling and the image border still make a shifted digit look slightly different.'
          : 'The output layer after it still has separate weights for each position, so accuracy falls with larger shifts. Under “From maps to digits”, averaging each map takes most of that dependence away.'}
      </p>
    </Panel>
  );
}

export function Mistakes({ info, snap, setSource }: { info: CnnStatic; snap: CnnSnap; setSource(s: Source): void }) {
  const [which, setWhich] = useState<Which>('cnn');
  const [cell, setCell] = useState<[number, number] | null>(null);
  const { pred, confidence } = snap.judged[which];
  const { counts, wrong } = useMemo(() => {
    const m = new Float64Array(100);
    const w: number[] = [];
    pred.forEach((q, i) => { m[info.valY[i] * 10 + q]++; if (q !== info.valY[i]) w.push(i); });
    return { counts: m, wrong: w.sort((a, b) => confidence[b] - confidence[a]) };
  }, [pred, confidence, info]);
  const list = cell ? Array.from(pred, (_, i) => i).filter((i) => info.valY[i] === cell[0] && pred[i] === cell[1]) : wrong;
  // Colour by error count: the diagonal would otherwise hide every mistake.
  const shade = counts.map((v, i) => (i % 11 === 0 ? 0 : v));
  return (
    <Panel title="Which digits get confused" actions={<Segmented label="Network" value={which} onChange={(w) => { setWhich(w); setCell(null); }} options={[{ value: 'cnn', label: NAME.cnn }, { value: 'dense', label: NAME.dense }]} />} note={`${plural(wrong.length, 'mistake')} in ${int(pred.length)} validation digits. Rows are the correct digit, columns the answer given. Shading counts mistakes only.`}>
      <table className="cnn-confusion" aria-label="Confusion matrix">
        <thead><tr><td /><th colSpan={10}>Answer</th></tr><tr><th scope="col">Correct</th>{Array.from({ length: 10 }, (_, k) => <th key={k} scope="col">{k}</th>)}</tr></thead>
        <tbody>{Array.from({ length: 10 }, (_, r) => (
          <tr key={r}><th scope="row">{r}</th>{Array.from({ length: 10 }, (_, q) => {
            const v = counts[r * 10 + q];
            const on = cell?.[0] === r && cell[1] === q;
            const a = shade[r * 10 + q] / Math.max(4, ...shade);
            return <td key={q}><button type="button" disabled={v === 0} aria-pressed={on} aria-label={`${r} read as ${q}: ${v}`} data-diag={r === q || undefined} style={a > 0 ? { background: `color-mix(in oklab, var(--c3) ${Math.round(14 + 46 * a)}%, var(--panel))` } : undefined} onClick={() => setCell(on ? null : [r, q])}>{v || ''}</button></td>;
          })}</tr>
        ))}</tbody>
      </table>
      <div className="row between" style={{ margin: '0.7rem 0 0.4rem' }}>
        <h3>{cell ? (cell[0] === cell[1] ? `${cell[0]} read correctly` : `${cell[0]} read as ${cell[1]}`) : 'Most confident mistakes'}</h3>
        {cell && <Button size="sm" variant="quiet" onClick={() => setCell(null)}>Show all mistakes</Button>}
      </div>
      {list.length === 0 ? <p className="small muted">None.</p> : (
        <div className="cnn-gallery">
          {list.slice(0, 12).map((i) => (
            <button key={i} type="button" onClick={() => setSource({ kind: 'val', i })} aria-label={`Inspect this ${info.valY[i]}, read as ${info.valY[i] === pred[i] ? `itself, ${pct(confidence[i], 0)}` : `${pred[i]}, ${pct(confidence[i], 0)}`}`}>
              <Pixels data={valImage(info, i)} h={info.size} w={info.size} width={48} label="" />
              <span className="small">{info.valY[i] === pred[i] ? pct(confidence[i], 0) : `${pred[i]}, ${pct(confidence[i], 0)}`}</span>
            </button>
          ))}
        </div>
      )}
      <p className="small muted" style={{ marginTop: 6 }}>{list.length > 12 ? `12 of ${int(list.length)} shown. ` : ''}Under each image: the answer given and the probability behind it. Choose one to look inside the network.</p>
    </Panel>
  );
}

/** Standard error of a share measured on n examples. */
export const se = (p: number, n: number) => Math.sqrt((p * (1 - p)) / n);

export function TestSet({ snap, call }: { snap: CnnSnap; call: Call }) {
  const c = useColors();
  const [ask, setAsk] = useState(false);
  const t = snap.test;
  return (
    <Panel w={12} title="Test set" note="1,000 further digits, written by people whose digits appear in neither the training nor the validation images. Nothing above has used them.">
      {!t ? <div><Button onClick={() => setAsk(true)} disabled={snap.epoch === 0}>Open the test set</Button>{snap.epoch === 0 && <span className="small muted"> Train first.</span>}</div> : (
        <div className="stack tight" style={{ maxWidth: '36rem' }}>
          <Bars max={1} format={(v) => pct(v)} items={(['cnn', 'dense'] as const).map((w, k) => ({ key: w, label: NAME[w], value: t.scores[w].accuracy, color: c.cat[k] }))} />
          <p className="small muted">
            Measured once, after epoch {t.epoch}{t.edited ? ', with your kernel edits in place' : ''}. With {int(t.n)} digits, chance alone moves these numbers by about ±{(196 * se(t.scores.cnn.accuracy, t.n)).toFixed(1)} and ±{(196 * se(t.scores.dense.accuracy, t.n)).toFixed(1)} percentage points.
          </p>
          {snap.epoch !== t.epoch && <Note kind="warn">Training has continued since. If you change the network because of these numbers, they stop being an honest test.</Note>}
        </div>
      )}
      <Modal open={ask} title="Open the test set?" onClose={() => setAsk(false)}>
        <div className="stack">
          <p>The test set gives an honest score only if it plays no part in your choices. Open it when you have finished choosing the network and its settings. It stays open for this run.</p>
          <div className="row"><Button variant="primary" onClick={() => { setAsk(false); void call('test', [], true).catch((e: Error) => toast(e.message)); }}>Open it</Button><Button onClick={() => setAsk(false)}>Not yet</Button></div>
        </div>
      </Modal>
    </Panel>
  );
}

