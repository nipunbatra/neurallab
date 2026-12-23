import { useMemo, useState } from 'react';
import { FILTERS, filterImage, resizeFilter } from '../../cnn/images';
import { kernelIndex, kernelSlice } from '../../cnn/net';
import type { CnnSnap, CnnStatic } from '../../cnn/config';
import { Button, NumberInput, Panel, Segmented, Select, Stats, useWidth } from '../../ui/controls';
import { fmt, pct } from '../../ui/format';
import { ScaleKey, useCanvas } from '../../ui/plots';
import { divergingCss, textOn, useColors } from '../../ui/theme';
import { fit, type Sel } from './Inside';
import { Pixels, paint } from './Pixels';
import { layerName } from './Setup';

const peak = (v: ArrayLike<number>) => { let m = 1e-9; for (let i = 0; i < v.length; i++) m = Math.max(m, Math.abs(v[i])); return m; };

/** Editable k×k values, coloured by sign and size. */
function KernelGrid({ w, k, onChange, name }: { w: ArrayLike<number>; k: number; onChange(cell: number, v: number): void; name: string }) {
  const c = useColors();
  const m = peak(w);
  return (
    <div className="cnn-edit" data-small={k > 5 || undefined} style={{ gridTemplateColumns: `repeat(${k}, minmax(0, 3.4rem))` }}>
      {Array.from({ length: k * k }, (_, i) => {
        const bg = divergingCss(c, w[i] / m);
        return <span key={i} style={{ background: bg, color: textOn(bg) }}><NumberInput label={`${name}, row ${Math.floor(i / k) + 1}, column ${(i % k) + 1}`} value={+w[i].toPrecision(k > 3 ? 2 : 3)} digits={k > 3 ? 2 : 3} onChange={(v) => onChange(i, v)} /></span>;
      })}
    </div>
  );
}

export function TrainedKernels({ info, snap, sel, setSel, edit, undo }: {
  info: CnnStatic; snap: CnnSnap; sel: Sel; setSel(s: Sel): void; edit(key: string, changes: [number, number][]): void; undo(): void;
}) {
  const g = info.specs.cnn;
  const convs = g.nodes.filter((n) => n.type === 'conv2d');
  // A pooling or activation layer belongs to the convolution before it.
  const layer = useMemo(() => {
    let id = sel.layer;
    for (;;) {
      const n = g.nodes.find((m) => m.id === id)!;
      if (n.type === 'conv2d') return n;
      id = n.inputs[0];
    }
  }, [g, sel.layer]);
  const W = snap.params[`${layer.id}/W`];
  const [k, , ci, co] = W.shape;
  const input = Math.min(ci - 1, layer.id === sel.layer ? sel.input : 0);
  const ch = Math.min(co - 1, sel.ch);
  const slice = useMemo(() => kernelSlice(W, input, ch), [W, input, ch]);
  const max = useMemo(() => peak(W.data), [W]);
  const c = useColors();
  const [ref, width] = useWidth<HTMLDivElement>(500);
  const L = 18;
  const gap = 3;
  const cell = Math.max(1.5, Math.min(16, (width - L) / co / k - gap / k));
  const step = cell * k + gap;
  const H = Math.round(L + step * ci);
  const TW = Math.round(L + step * co);
  const canvas = useCanvas(TW, H, (ctx) => {
    ctx.font = `11px ${getComputedStyle(document.body).fontFamily}`;
    ctx.fillStyle = c.ink2;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const every = Math.ceil(16 / step);
    for (let o = 0; o < co; o++) if (o % every === 0) ctx.fillText(String(o + 1), L + o * step + (cell * k) / 2, L / 2 - 1);
    for (let i = 0; i < ci; i++) {
      if (i % every === 0) ctx.fillText(String(i + 1), L / 2 - 2, L + i * step + (cell * k) / 2);
      for (let o = 0; o < co; o++) paint(ctx, c, kernelSlice(W, i, o), k, k, max, 'signed', L + o * step, L + i * step, cell * k, cell * k);
    }
    ctx.strokeStyle = c.ink;
    ctx.lineWidth = 2;
    ctx.strokeRect(L + ch * step - 1.5, L + input * step - 1.5, cell * k + 3, cell * k + 3);
  }, [W, c, cell, input, ch, max]);
  const choose = (p: Partial<{ layer: string; ch: number; input: number }>) => {
    const id = p.layer ?? layer.id;
    setSel(fit({ ...sel, layer: id, ch: p.ch ?? ch, input: p.input ?? input }, info));
  };
  const all = (f: (v: number) => number, whole: boolean): [number, number][] => {
    const out: [number, number][] = [];
    for (let i = 0; i < ci; i++) if (whole || i === input) for (let q = 0; q < k * k; q++) { const at = kernelIndex(W.shape, q, i, ch); out.push([at, f(W.data[at])]); }
    return out;
  };
  const key = `${layer.id}/W`;
  return (
    <Panel title="Trained kernels" note={ci === 1 ? 'Each square is one filter. It slides over the image and produces one channel.' : `Each column is one filter. It holds one small kernel for every input channel, ${ci} in all, and adds up their results.`} actions={convs.length > 1 && <Segmented label="Layer" value={layer.id} onChange={(id) => choose({ layer: id, ch: 0, input: 0 })} options={convs.map((n) => ({ value: n.id, label: layerName(n.type, n.id) }))} />}>
      <div ref={ref}>
        <canvas
          ref={canvas} style={{ width: TW, height: H, cursor: 'pointer' }} role="img" aria-label={`Kernels of ${layerName('conv2d', layer.id).toLowerCase()}: ${co} filters by ${ci} input channels`}
          onClick={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const o = Math.floor((e.clientX - r.left - L) / step);
            const i = Math.floor((e.clientY - r.top - L) / step);
            if (o >= 0 && o < co && i >= 0 && i < ci) choose({ ch: o, input: i });
          }}
        />
      </div>
      <div className="row small muted" style={{ marginTop: 6 }}><span>{ci > 1 ? 'Columns are filters, rows are input channels.' : 'Columns are filters.'}</span><ScaleKey lo={fmt(-max, 2)} hi={fmt(max, 2)} /></div>
      <div className="cnn-choose">
        <Select label="Filter" value={ch} onChange={(v) => choose({ ch: v })} options={Array.from({ length: co }, (_, i) => ({ value: i, label: `Filter ${i + 1}` }))} hideLabel />
        {ci > 1 && <Select label="Input channel" value={input} onChange={(v) => choose({ input: v })} options={Array.from({ length: ci }, (_, i) => ({ value: i, label: `Input channel ${i + 1}` }))} hideLabel />}
      </div>
      <div className="cnn-editor" data-wide={k > 3 || undefined}>
        <div>
          <KernelGrid w={slice} k={k} name={`Weight of filter ${ch + 1}, input ${input + 1}`} onChange={(cell, v) => edit(key, [[kernelIndex(W.shape, cell, input, ch), v]])} />
        </div>
        <div className="stack tight">
          <p className="small muted">Type a new weight. Every feature map, probability and accuracy is recomputed from the edited network.</p>
          <div className="row tight">
            <Button size="sm" onClick={() => edit(key, all((v) => -v, false))}>Flip the signs</Button>
            <Button size="sm" onClick={() => edit(key, all(() => 0, false))}>Set to zero</Button>
            {ci > 1 && <Button size="sm" onClick={() => edit(key, all(() => 0, true))}>Zero the whole filter</Button>}
          </div>
          {snap.before && (
            <>
              <Stats items={[{ label: 'Accuracy before', value: pct(snap.before.accuracy) }, { label: 'With your edits', value: pct(snap.now.cnn.accuracy) }]} />
              <div><Button size="sm" icon="reset" onClick={undo}>Undo all edits</Button></div>
            </>
          )}
        </div>
      </div>
    </Panel>
  );
}

export function Workbench({ info, snap }: { info: CnnStatic; snap: CnnSnap }) {
  const [k, setK] = useState<3 | 5>(3);
  const [w, setW] = useState<number[]>(FILTERS.find((f) => f.id === 'sobelx')!.w);
  const [relu, setRelu] = useState(false);
  const preset = FILTERS.find((f) => resizeFilter(f.w, 3, k).every((v, i) => Math.abs(v - w[i]) < 1e-9));
  const out = useMemo(() => {
    const y = filterImage(snap.image, info.size, w, k);
    return relu ? y.map((v) => Math.max(0, v)) : y;
  }, [snap.image, info.size, w, k, relu]);
  const max = peak(out);
  const sum = w.reduce((a, b) => a + b, 0);
  const [ref, W] = useWidth<HTMLDivElement>(300);
  const size = Math.min(170, Math.floor((W - 14) / 2));
  return (
    <Panel title="A filter by hand" note="Slide your own kernel over the digit. A convolutional layer does exactly this, but learns the numbers.">
      <div className="row" style={{ alignItems: 'flex-end', marginBottom: '0.7rem' }}>
        <div className="grow">
          <Select
            label="Filter" value={preset?.id ?? 'own'} onChange={(id) => { const f = FILTERS.find((q) => q.id === id); if (f) setW(resizeFilter(f.w, 3, k)); }}
            options={[...FILTERS.map((f) => ({ value: f.id, label: f.label })), ...(preset ? [] : [{ value: 'own', label: 'Your own' }])]}
          />
        </div>
        <Segmented label="Kernel size" value={k} onChange={(n) => { if (n !== k) { setW(resizeFilter(w, k, n)); setK(n); } }} options={[{ value: 3, label: '3 by 3' }, { value: 5, label: '5 by 5' }]} />
      </div>
      <KernelGrid w={w} k={k} name="Filter value" onChange={(i, v) => setW(w.map((q, j) => (j === i ? v : q)))} />
      <p className="small muted" style={{ margin: '0.6rem 0' }}>{preset ? `${preset.about} ` : ''}The values add up to {fmt(sum, 2)}, so an evenly filled area {Math.abs(sum) < 1e-9 ? 'gives zero' : Math.abs(sum - 1) < 1e-9 ? 'keeps its brightness' : `is multiplied by ${fmt(sum, 2)}`}.</p>
      <div ref={ref} className="cnn-pair">
        <figure><Pixels data={snap.image} h={info.size} w={info.size} width={size} label="The digit" /><figcaption className="small muted">The digit</figcaption></figure>
        <figure><Pixels data={out} h={info.size} w={info.size} width={size} max={max} shade="signed" label="The digit after the filter" /><figcaption className="small muted">After the filter</figcaption></figure>
      </div>
      <div className="row between" style={{ marginTop: '0.5rem' }}>
        <Segmented label="Activation" value={relu ? 'relu' : 'none'} onChange={(v) => setRelu(v === 'relu')} options={[{ value: 'none', label: 'As computed' }, { value: 'relu', label: 'After ReLU' }]} />
        <ScaleKey lo={fmt(-max, 2)} hi={fmt(max, 2)} />
      </div>
    </Panel>
  );
}
