import { useMemo, type ReactNode } from 'react';
import { channelOf, convStep, fieldSize, kernelSlice, reads, receptiveField, type Region, type Volume } from '../../cnn/net';
import type { CnnSnap, CnnStatic } from '../../cnn/config';
import { ACTIVATIONS, analyzeGraph, type NodeSpec } from '../../nn/layers';
import { Panel, useWidth } from '../../ui/controls';
import { fmt, plural } from '../../ui/format';
import { ScaleKey } from '../../ui/plots';
import { divergingCss, textOn, useColors } from '../../ui/theme';
import { Pixels, type Box } from './Pixels';
import { layerName, shapeText } from './Setup';

/** One value inside the network: a layer, a channel, a position, and the input channel shown in the arithmetic. */
export interface Sel { layer: string; ch: number; input: number; r: number; c: number }

export const spatial = (n: NodeSpec): boolean => ['conv2d', 'maxpool', 'avgpool', 'batchnorm', 'activation'].includes(n.type);
/** Fixed decimals, so columns of numbers line up. */
const fix = (v: number, d: number): string => { const s = v.toFixed(d); return Number(s) === 0 ? (0).toFixed(d) : s.replace('-', '−'); };
const peak = (v: ArrayLike<number>) => { let m = 1e-9; for (let i = 0; i < v.length; i++) m = Math.max(m, Math.abs(v[i])); return m; };

/** Keeps a selection valid when the network changes shape. */
export function fit(sel: Sel, info: CnnStatic): Sel {
  const a = analyzeGraph(info.specs.cnn);
  const id = info.specs.cnn.nodes.some((n) => n.id === sel.layer && spatial(n)) ? sel.layer : 'conv1';
  const [h, w, d] = a.nodes[id].shape!;
  const from = a.nodes[id].inShapes[0][2];
  const lim = (v: number, n: number) => Math.max(0, Math.min(n - 1, v));
  return { layer: id, ch: lim(sel.ch, d), input: lim(sel.input, from), r: lim(sel.r, h), c: lim(sel.c, w) };
}

export function Inside({ info, snap, sel, setSel }: { info: CnnStatic; snap: CnnSnap; sel: Sel; setSel(s: Sel): void }) {
  const g = info.specs.cnn;
  const [ref, W] = useWidth<HTMLDivElement>(600);
  const node = g.nodes.find((n) => n.id === sel.layer)!;
  const prev = node.inputs[0];
  const field = useMemo(() => receptiveField(g, sel.layer, sel.r, sel.c), [g, sel]);
  const wide = fieldSize(g, sel.layer);
  const image: Volume = { shape: [info.size, info.size, 1], data: snap.image };
  const from = prev === 'x' ? image : snap.volumes[prev];
  const k = node.type === 'conv2d' ? node.kernel! : node.type === 'maxpool' || node.type === 'avgpool' ? node.size! : 1;
  const window: Region = useMemo(() => {
    if (k === 1 && node.type !== 'conv2d') return { r0: sel.r, r1: sel.r, c0: sel.c, c1: sel.c };
    const [r0, r1] = reads(sel.r, sel.r, from.shape[0], k, node.stride!, node.padding!);
    const [c0, c1] = reads(sel.c, sel.c, from.shape[1], k, node.stride!, node.padding!);
    return { r0, r1, c0, c1 };
  }, [sel, k, node, from.shape[0], from.shape[1]]);
  const readFrom = node.type === 'conv2d' ? sel.input : sel.ch;
  const outside = field.r0 < 0 || field.c0 < 0 || field.r1 >= info.size || field.c1 >= info.size;
  const layers = g.nodes.filter((n) => n.type !== 'input' && n.type !== 'flatten');
  const margin = info.size === 28 ? 3 : 2;

  return (
    <Panel w={12} title="Inside the convolutional network" note="Each picture is one channel of one layer for the digit above. Move over a picture to choose a value: the outline on the image shows every pixel that value can see, and the arithmetic below shows how it was computed.">
      <div className="cnn-inside">
        <div className="cnn-input">
          <Pixels data={snap.image} h={info.size} w={info.size} width={196} margin={margin} label="Input image with the receptive field outlined" boxes={[{ region: field }]} />
          <p className="small muted">
            The chosen value in {layerName(node.type, node.id).toLowerCase()} sees {wide === 1 ? 'one pixel' : `${wide} × ${wide} pixels`} of the image.
            {outside && ' Part of that area lies outside the image, where the padding is zero.'}
          </p>
          <ScaleKey lo="Negative" hi="Positive" />
          <p className="small muted">Colours are scaled to the largest value in each layer.</p>
        </div>
        <div ref={ref} className="cnn-strata" data-narrow={W <= 520 || undefined}>
          {layers.map((n) => {
            const v = snap.volumes[n.id];
            if (!v) return null;
            const head = <div className="cnn-name"><b>{layerName(n.type, n.id)}</b><span className="small muted">{n.id === 'out' ? '10 scores, before softmax' : shapeText(v.shape)}{n.activation && n.activation !== 'linear' ? `, ${ACTIVATIONS.find((a) => a.value === n.activation)!.label}` : ''}</span></div>;
            const max = peak(v.data);
            const room = W - (W > 520 ? 134 : 0);
            if (v.shape.length === 1) {
              const d = v.shape[0];
              const per = Math.min(d, Math.max(1, Math.floor(room / 26)));
              const rows = Math.ceil(d / per);
              const grid = new Float32Array(per * rows);
              grid.set(v.data as Float32Array);
              return (
                <div className="cnn-stratum" key={n.id}>{head}
                  <div>
                    <Pixels data={grid} h={rows} w={per} width={per * 26} max={max} shade="signed" label={`${layerName(n.type, n.id)}, ${d} values`} />
                    {n.id === 'out' && <div className="cnn-ticks small muted" style={{ width: per * 26 }}>{Array.from({ length: 10 }, (_, q) => <span key={q}>{q}</span>)}</div>}
                  </div>
                </div>
              );
            }
            const [h, w, d] = v.shape;
            // Whole device pixels per cell where they fit, in at most two rows.
            const per = Math.max(d <= 8 && room > 420 ? d : Math.ceil(d / 2), 4);
            const width = Math.max(26, Math.min(76, Math.floor(room / per) - 6));
            return (
              <div className="cnn-stratum" key={n.id}>{head}
                <div className="cnn-maps">
                  {Array.from({ length: d }, (_, ch) => {
                    const on = sel.layer === n.id && sel.ch === ch;
                    const read = prev === n.id && readFrom === ch;
                    const boxes: Box[] = on ? [{ region: { r0: sel.r, r1: sel.r, c0: sel.c, c1: sel.c } }] : read ? [{ region: window, dash: true }] : [];
                    return (
                      <span key={ch} className="cnn-map" data-on={on || undefined}>
                        <Pixels
                          data={channelOf(v, ch)} h={h} w={w} width={width} max={max} shade="signed" boxes={boxes} at={on ? [sel.r, sel.c] : null}
                          label={`${layerName(n.type, n.id)}, channel ${ch + 1} of ${d}. Arrow keys move the chosen position.`}
                          onPoint={(r, c) => { if (!on || r !== sel.r || c !== sel.c) setSel(fit({ layer: n.id, ch, input: sel.layer === n.id ? sel.input : 0, r, c }, info)); }}
                        />
                      </span>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      </div>
      <Worked snap={snap} sel={sel} setSel={setSel} node={node} from={from} region={window} />
    </Panel>
  );
}

function Grid({ v, k, max, title, padded, mark, shade = true }: { v: number[]; k: number; max: number; title: string; padded?: boolean[]; mark?: number; shade?: boolean }) {
  const c = useColors();
  return (
    <figure className="cnn-grid">
      <figcaption className="small muted">{title}</figcaption>
      <div style={{ gridTemplateColumns: `repeat(${k}, minmax(0, ${k > 5 ? 2.2 : 2.9}rem))` }} data-dense={k > 3 || undefined}>
        {v.map((x, i) => {
          const bg = shade ? divergingCss(c, x / max) : undefined;
          return <span key={i} data-pad={padded?.[i] || undefined} data-mark={mark === i || undefined} style={padded?.[i] || !bg ? undefined : { background: bg, color: textOn(bg) }}>{padded?.[i] ? '0' : fix(x, k > 3 ? 1 : 2)}</span>;
        })}
      </div>
    </figure>
  );
}

function Worked({ snap, sel, setSel, node, from, region }: { snap: CnnSnap; sel: Sel; setSel(s: Sel): void; node: NodeSpec; from: Volume; region: Region }) {
  const out = snap.volumes[node.id];
  const at = (v: Volume, ch = sel.ch) => v.data[(sel.r * v.shape[1] + sel.c) * v.shape[2] + ch];
  const own = at(out);
  const where = `row ${sel.r + 1}, column ${sel.c + 1}`;
  const title = `${layerName(node.type, node.id)}, channel ${sel.ch + 1}, ${where}`;
  const frame = (body: ReactNode) => <div className="cnn-worked"><h3>{title}</h3>{body}</div>;

  if (node.type === 'conv2d') {
    const W = snap.params[`${node.id}/W`];
    const b = snap.params[`${node.id}/b`];
    const s = convStep(from, W, b ? b.data : null, node, sel.r, sel.c, sel.ch);
    const ch = s.channels[sel.input];
    const C = s.channels.length;
    const k = node.kernel!;
    const rest = s.value - s.bias - ch.sum;
    const pads = s.padded.filter(Boolean).length;
    const act = node.activation && node.activation !== 'linear' ? ACTIVATIONS.find((a) => a.value === node.activation)!.label : null;
    return frame(
      <>
        <div className="cnn-sum">
          <Grid title={node.inputs[0] === 'x' ? 'Image patch' : `Patch of input channel ${sel.input + 1}`} v={ch.patch} k={k} max={peak(from.data)} padded={s.padded} />
          <span aria-label="times">×</span>
          <Grid title="Kernel" v={ch.kernel} k={k} max={peak(kernelSlice(W, sel.input, sel.ch))} />
          <span aria-label="equals">=</span>
          <Grid title="Products" v={ch.products} k={k} max={peak(ch.products)} />
          <div className="cnn-total">
            <dl>
              <div><dt>Sum of products</dt><dd>{fix(ch.sum, 3)}</dd></div>
              {C > 1 && <div><dt>The other {plural(C - 1, 'input channel')}</dt><dd>{fix(rest, 3)}</dd></div>}
              {b && <div><dt>Bias</dt><dd>{fix(s.bias, 3)}</dd></div>}
              <div className="line"><dt>Total</dt><dd>{fix(s.value, 3)}</dd></div>
              {act && <div><dt>After {act}</dt><dd>{fix(own, 3)}</dd></div>}
            </dl>
          </div>
        </div>
        {C > 1 && (
          <div className="row tight small" style={{ marginTop: '0.7rem' }}>
            <span className="muted">Sum for each input channel:</span>
            {s.channels.map((q, i) => <button key={i} type="button" className="chip" aria-pressed={i === sel.input} aria-label={`Input channel ${i + 1}, sum ${fix(q.sum, 2)}`} onClick={() => setSel({ ...sel, input: i })}>{fix(q.sum, 2)}</button>)}
          </div>
        )}
        <p className="small muted">
          {pads > 0 ? `${plural(pads, 'cell')} of the window ${pads === 1 ? 'hangs' : 'hang'} over the edge and ${pads === 1 ? 'reads' : 'read'} zero. ` : ''}
          {node.stride! > 1 ? `The window moves ${node.stride} pixels at a time, so neighbouring outputs are ${node.stride} pixels apart in the input. ` : ''}
          The network's own value here is {fix(at(snap.volumes[`${node.id}:pre`]), 3)}{act ? ' before the activation' : ''}.
        </p>
      </>,
    );
  }

  if (node.type === 'maxpool' || node.type === 'avgpool') {
    const [H, W, D] = from.shape;
    const v: number[] = [];
    const pad: boolean[] = [];
    for (let r = region.r0; r <= region.r1; r++) for (let c = region.c0; c <= region.c1; c++) {
      const inside = r >= 0 && r < H && c >= 0 && c < W;
      pad.push(!inside);
      v.push(inside ? from.data[(r * W + c) * D + sel.ch] : 0);
    }
    const max = node.type === 'maxpool';
    return frame(
      <>
        <div className="cnn-sum">
          <Grid title={`Window of channel ${sel.ch + 1}`} v={v} k={node.size!} max={peak(from.data)} padded={pad} mark={max ? v.indexOf(Math.max(...v)) : undefined} />
          <div className="cnn-total"><dl><div><dt>{max ? 'Largest value' : 'Average'}</dt><dd>{fmt(max ? Math.max(...v) : v.reduce((a, b) => a + b, 0) / v.length)}</dd></div><div className="line"><dt>The network's own value</dt><dd>{fmt(own)}</dd></div></dl></div>
        </div>
        <p className="small muted">{max ? 'Only the largest of the four values moves on. Where in the window it was is forgotten, so a shift of one pixel often changes nothing.' : 'The four values are blended into one, so fine detail is smoothed away.'} Each channel is pooled on its own, and there is nothing to learn.</p>
      </>,
    );
  }

  const x = at(from);
  if (node.type === 'batchnorm') {
    const mean = snap.buffers[`${node.id}/mean`][sel.ch];
    const sd = Math.sqrt(snap.buffers[`${node.id}/var`][sel.ch]);
    return frame(
      <div className="cnn-total"><dl>
        <div><dt>Value from the convolution</dt><dd>{fmt(x)}</dd></div>
        <div><dt>Running mean of this channel</dt><dd>{fmt(mean)}</dd></div>
        <div><dt>Running standard deviation</dt><dd>{fmt(sd)}</dd></div>
        <div><dt>Learned scale and offset</dt><dd>{fmt(snap.params[`${node.id}/gamma`].data[sel.ch])} and {fmt(snap.params[`${node.id}/beta`].data[sel.ch])}</dd></div>
        <div className="line"><dt>Normalized value</dt><dd>{fmt(own)}</dd></div>
      </dl></div>,
    );
  }
  return frame(<p>{ACTIVATIONS.find((a) => a.value === node.activation)?.label ?? 'The activation'} turns {fmt(x)} into {fmt(own)}. Every value is treated on its own, whatever its position or channel.</p>);
}
