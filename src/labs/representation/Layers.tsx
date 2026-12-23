/** What each layer of a network does to the same points, at saved moments of training. */
import { useEffect, useMemo, useState } from 'react';
import type { Loop } from '../../lib/loop';
import type { LayerRun, LayerSnap } from '../../repr/task';
import { LineChart } from '../../ui/charts';
import { Button, Note, Panel, RunBar, Segmented } from '../../ui/controls';
import { duration, fmt, int, pct } from '../../ui/format';
import { sequentialCss, useColors } from '../../ui/theme';
import { NearRow, type WithFixed } from './MapView';
import { At, Column, MapPlot, TintChips, defaultTint, nameOf, Thumb, type Tint } from './plots';

const MEASURES = [
  { value: 'knn', label: 'Neighbour accuracy' }, { value: 'silhouette', label: 'Silhouette' }, { value: 'trust', label: 'Trustworthiness' },
] as const;

export function Layers({ loop, run }: { loop: Loop<LayerSnap>; run: LayerRun }) {
  const c = useColors();
  const snap = loop.snap?.mode === 'layers' && loop.snap.fixed ? (loop.snap as WithFixed<LayerSnap>) : null;
  const [tint, setTint] = useState<Tint | null>(null);
  const [pick, setPick] = useState(3);
  const [measure, setMeasure] = useState<'knn' | 'silhouette' | 'trust'>('knn');
  const f = snap?.fixed;
  const colors = useMemo(() => tint ?? (f ? defaultTint(f) : []), [tint, f?.K]);
  useEffect(() => { setTint(null); setPick(3); }, [run.data.kind, run.data.clusters]);
  const live = snap?.columns.at(-1);
  const stale = !!snap && !loop.running && !!live && live.step !== snap.step;
  useEffect(() => { if (stale) void loop.call('settle', [], true); }, [stale]);
  const bar = (
    <RunBar
      running={loop.running} onToggle={loop.toggle} onStep={() => loop.step(1)} onReset={loop.reset} busy={loop.busy} engine="JavaScript reference engine"
      stats={snap ? [
        { label: 'Step', value: `${int(snap.step)} of ${int(Math.max(1, Math.ceil(snap.step / snap.total)) * snap.total)}` },
        ...(snap.loss.value.length ? [{ label: snap.loss.name, value: fmt(snap.loss.value.at(-1), 3) }] : []),
        ...(snap.accuracy !== null ? [{ label: 'Accuracy on these points', value: pct(snap.accuracy) }] : []),
        { label: 'Compute time', value: duration(loop.ms) },
      ] : undefined}
    >
      <Button size="sm" disabled={!snap || !!loop.busy} onClick={() => void loop.call('save', [], true)}>Save a checkpoint</Button>
    </RunBar>
  );
  if (!snap || !f || !live) return <>{bar}{loop.error ? <Note kind="bad">{loop.error}</Note> : <Panel w={12}><p className="muted">{loop.busy ?? 'Preparing'}</p></Panel>}</>;
  const L = live.layers;
  const value = (v: number) => (measure === 'knn' ? pct(v, 0) : fmt(v, 2));
  const chosen = Math.min(pick, f.n - 1);
  const shown = f.K > 1 ? measure : 'trust';
  const nearOf = (l: LayerSnap['columns'][number]['layers'][number]) => Array.from(l.near.subarray(5 * chosen, 5 * chosen + 5));
  return (
    <>
      {bar}
      {loop.error && <Note kind="bad">{loop.error}</Note>}
      <Panel w={12} title="The same held-out points at every layer" actions={<TintChips fixed={f} tint={colors} onChange={setTint} />}>
        <div className="scroll-x">
          <div className="rep-grid" style={{ gridTemplateColumns: `4.6rem repeat(${L.length}, minmax(0, 1fr))` }}>
            <span />
            {L.map((l) => <span key={l.name} className="head">{l.name}<span className="muted small">, {l.dim} {l.dim === 1 ? 'number' : 'numbers'}</span></span>)}
            {snap.columns.map((col) => [
              <span key={`h${col.step}`} className="head">Step {int(col.step)}{col.live && <div className="small muted">now</div>}</span>,
              ...col.layers.map((l, i) => (
                <div key={`${col.step}-${i}`} className="cell">
                  <MapPlot small aspect={0.82} fixed={f} xy={l.xy} tint={colors} selected={chosen} links={nearOf(l)} onPick={setPick} label={`${l.name} at step ${col.step}`} />
                  <span>{value(l.scores[shown])}<span className="muted"> {MEASURES.find((m) => m.value === shown)!.label.toLowerCase()}</span></span>
                </div>
              )),
            ])}
          </div>
        </div>
        <p className="small muted" style={{ marginTop: 8 }}>Each picture shows the two main directions of that layer, so separation in the other directions is hidden. The number below uses the full layer. Lines join the chosen point to its five nearest in that layer.</p>
      </Panel>
      <Column w="w6">
        <At n={1}>
          <Panel title="Layer by layer">
            <Segmented label="Score" value={shown} onChange={setMeasure} options={MEASURES.filter((m) => f.K > 1 || m.value === 'trust').map((m) => ({ ...m }))} />
            <div style={{ marginTop: 8 }}>
              <LineChart
                series={snap.columns.map((col, i) => ({ name: `Step ${int(col.step)}`, x: col.layers.map((_, l) => l), y: col.layers.map((l) => l.scores[shown]), color: sequentialCss(c, 0.3 + (0.7 * (i + 1)) / snap.columns.length), points: true }))}
                xLabel="Layers above the input" yLabel={MEASURES.find((m) => m.value === shown)!.label} format={measure === 'knn' && shown === 'knn' ? (v) => pct(v, 0) : undefined} height={230}
              />
            </div>
            <p className="small muted" style={{ marginTop: 6 }}>{run.encoder.kind === 'classifier' ? 'Training with labels tends to gather each class, so silhouette rises with depth, and to drop differences that do not affect the class, so trustworthiness falls.' : 'No labels are used in training, so any class structure comes from the inputs themselves.'} At step 0 the weights are random and each layer only blurs the input a little more.</p>
          </Panel>
        </At>
      </Column>
      <Column w="w6">
        <At n={2}>
          <Panel title="Neighbours change with depth" actions={<Button size="sm" onClick={() => setPick((chosen + 37) % f.n)}>Another point</Button>}>
            <div className="stack tight">
              <div className="row" style={{ flexWrap: 'nowrap' }}><Thumb fixed={f} i={chosen} size={56} /><div className="grow"><b>{nameOf(f, chosen)}</b><p className="small muted">Five nearest points at step {int(live.step)}. A tick marks those that are also nearest in the input.</p></div></div>
              {L.map((l) => <NearRow key={l.name} title={l.name} fixed={f} ids={nearOf(l)} shared={l === L[0] ? [] : nearOf(L[0])} onPick={setPick} />)}
            </div>
          </Panel>
        </At>
        <At n={3}>
          <Panel title="Training loss"><LineChart series={[{ name: snap.loss.name, x: snap.loss.step, y: snap.loss.value, color: c.ink }]} xLabel="Step" yLabel={snap.loss.name} title={snap.loss.name} height={170} /></Panel>
        </At>
      </Column>
    </>
  );
}
