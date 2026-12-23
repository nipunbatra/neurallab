import { useMemo, useState } from 'react';
import './weights.css';
import { VAL } from '../../data/tabular';
import { useLoop } from '../../lib/loop';
import { LineChart } from '../../ui/charts';
import { Button, Group, Lab, Note, Panel, RunBar, Segmented, Select, Slider, toast } from '../../ui/controls';
import { fmt, int, pct } from '../../ui/format';
import { Tex } from '../../ui/math';
import { CurvePlot, FieldPlot } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import type { AdaptSnap, WeightsConfig } from '../../workers/weights.worker';
import { METHODS, type Method, type ShiftKind } from '../../weights/adapt';
import { Empty, Pick, metric, metricName, useEntry } from './shared';
import type { ModelState } from '../../nn/model';
import { bench, useWeights, type Entry } from './store';

const LEAD = 'The world shifted after training. Compare four ways to update the network: change every weight, change one layer and freeze the rest, or freeze everything and learn a small low-rank correction.';
const create = () => new Worker(new URL('../../workers/weights.worker.ts', import.meta.url), { type: 'module' });

export function Adapt() {
  const e = useEntry('a');
  return e ? <Fine key={e.id} e={e} /> : <Lab title="Freeze and adapt" lead={LEAD}><Empty need="Adapting starts from a trained network." /></Lab>;
}

function Fine({ e }: { e: Entry }) {
  const c = useColors();
  const s = bench(e.config);
  const { info, prep } = s;
  const reg = info.task === 'regression';
  const [shift, setShift] = useState<ShiftKind>(prep.ds.d > 1 ? 'rotate' : 'move');
  const [amount, setAmount] = useState({ rotate: 40, move: 1, relabel: 0 });
  const [rank, setRank] = useState(1);
  const [lr, setLr] = useState(0.01);
  const [epochs, setEpochs] = useState(60);
  const [layer, setLayer] = useState(1);
  const loop = useLoop<AdaptSnap, WeightsConfig>(create, { kind: 'adapt', config: e.config, state: e.state, shift, amount: amount[shift], rank, lr, epochs, methods: ['full', 'first', 'last', 'lora'], seed: 1 });
  const snap = loop.snap;
  const pts = useMemo(() => {
    if (!snap) return [];
    const d = prep.ds.d;
    return Array.from({ length: snap.points.y.length }, (_, i) => i).filter((i) => snap.points.split[i] <= VAL).map((i) => ({ x: snap.points.X[i * d], y: reg ? snap.points.y[i] : d > 1 ? snap.points.X[i * d + 1] : 0, k: reg ? 0 : snap.points.y[i], hollow: snap.points.split[i] === VAL }));
  }, [snap?.points.X.length, shift, amount, snap === null]);
  const D = info.domain;
  const plot = (field: Float32Array, label: string) => {
    if (!reg) return <FieldPlot domain={D} field={field} G={snap!.fieldSize} K={info.classes} points={pts} aspect={0.8} label={label} />;
    const n = snap!.fieldSize;
    return <CurvePlot domain={D} height={220} legend={false} label={label} points={pts.map((p) => ({ x: p.x, y: p.y, hollow: p.hollow, color: c.cat[0] }))} curves={[{ name: label, x: Float64Array.from({ length: n }, (_, i) => D.x0 + ((i + 0.5) / n) * (D.x1 - D.x0)), y: Float64Array.from(field.subarray(0, n)), color: c.ink, width: 2.4 }]} />;
  };
  const name = (m: string) => METHODS.find((q) => q.value === m)!.label;
  const keys = snap?.methods[0]?.updateRank.map((u) => u.key) ?? [];
  const lora = snap?.methods.find((m) => m.method === 'lora');
  const keep = async (m: Method) => {
    const state = await loop.call<ModelState>('state', [m]);
    const label = `${e.name}, ${name(m).toLowerCase()}`;
    useWeights.getState().add({ name: label, note: `Fine-tuned on shifted data for ${snap?.epoch} epochs`, origin: 'made', config: e.config, state });
    toast(`${label} added to the networks`);
  };
  const done = !!snap && snap.epoch >= epochs;
  const best = snap && done ? snap.methods.reduce((a, b) => (b.target.loss < a.target.loss ? b : a)) : null;
  return (
    <Lab
      title="Freeze and adapt" lead={<span className="weights-lead">{LEAD}</span>}
      toolbar={<RunBar running={loop.running} onToggle={loop.toggle} onStep={() => loop.step()} onReset={loop.reset} busy={loop.busy ?? undefined} verb="Fine-tune" stats={[{ label: 'Epoch', value: `${snap?.epoch ?? 0} of ${epochs}` }]} />}
      controls={<>
        <Group title="New task">
          <Pick which="a" label="Start from" />
          <Select<ShiftKind> label="What changed" value={shift} onChange={setShift} options={[...(prep.ds.d > 1 ? [{ value: 'rotate' as const, label: 'Inputs rotated' }] : []), { value: 'move', label: 'Inputs moved sideways' }, { value: 'relabel', label: reg ? 'Target sign flipped' : 'Class order reversed' }]} />
          {shift === 'rotate' && <Slider label="Rotation in degrees" value={amount.rotate} min={0} max={180} int onChange={(rotate) => setAmount({ ...amount, rotate })} />}
          {shift === 'move' && <Slider label="Distance moved" value={amount.move} min={-3} max={3} step={0.1} onChange={(move) => setAmount({ ...amount, move })} />}
        </Group>
        <Group title="Fine-tuning">
          <Slider label="Rank of the low-rank update" value={rank} min={0} max={8} int onChange={setRank} hint={rank === 0 ? 'Rank 0 has nothing to train, so the network cannot change.' : undefined} />
          <Slider label="Learning rate" value={lr} min={0.0005} max={0.1} log onChange={setLr} />
          <Slider label="Epochs" value={epochs} min={5} max={300} int onChange={setEpochs} />
        </Group>
        {loop.error && <Note kind="bad">{loop.error}</Note>}
      </>}
    >
      <Panel w={4} title="Before adapting" note="The original network on the new data.">{snap && plot(snap.before.field, 'Original network on the shifted data')}</Panel>
      <Panel w={8} title="Loss on the new task" note="Validation loss on the shifted data after each epoch.">
        {snap && <LineChart height={250} xLabel="Epoch" yLabel="Validation loss" series={snap.methods.map((m, i) => ({ name: name(m.method), x: m.curve.map((_, j) => j), y: m.curve, color: c.cat[i] }))} />}
      </Panel>
      {snap?.methods.map((m) => (
        <Panel key={m.method} w={6} title={name(m.method)} actions={<Button size="sm" disabled={snap.epoch === 0} onClick={() => void keep(m.method)}>Keep</Button>} note={`${int(m.trainable)} of ${int(snap.total)} numbers trained, ${pct(m.trainable / snap.total, m.trainable / snap.total < 0.1 ? 1 : 0)}.`}>{plot(m.field, `${name(m.method)} on the shifted data`)}</Panel>
      ))}
      {snap && (
        <Panel title="What each method costs and forgets">
          <div className="scroll-x"><table className="data">
            <thead><tr><th>Method</th><th className="n">Numbers trained</th><th className="n">New task loss</th><th className="n">New task {metricName(e.config)}</th><th className="n">Old task loss</th><th className="n">Old task {metricName(e.config)}</th></tr></thead>
            <tbody>
              <tr><td>Before adapting</td><td className="n">0</td><td className="n">{fmt(snap.before.target.loss)}</td><td className="n">{metric(e.config, snap.before.target.metric)}</td><td className="n">{fmt(snap.before.source.loss)}</td><td className="n">{metric(e.config, snap.before.source.metric)}</td></tr>
              {snap.methods.map((m) => <tr key={m.method}><td>{name(m.method)}</td><td className="n">{int(m.trainable)}</td><td className="n">{fmt(m.target.loss)}</td><td className="n">{metric(e.config, m.target.metric)}</td><td className="n">{fmt(m.source.loss)}</td><td className="n">{metric(e.config, m.source.metric)}</td></tr>)}
            </tbody>
          </table></div>
          <p className="small muted" style={{ marginTop: 8 }}>{best ? `${name(best.method)} has the lowest loss on the new task here. ` : ''}Every method is tuned only on the new task, so any rise in the old task's loss is forgetting.</p>
        </Panel>
      )}
      {snap && keys.length > 0 && (
        <Panel w={7} title="Shape of the update" note="Singular values of the change to one weight matrix. A low-rank update has at most as many as its rank." actions={<Segmented label="Matrix" value={Math.min(layer, keys.length - 1)} options={keys.map((k, i) => ({ value: i, label: k }))} onChange={setLayer} />}>
          <LineChart height={210} xLabel="Position" yLabel="Singular value" series={snap.methods.map((m, i) => { const S = m.updateRank[Math.min(layer, keys.length - 1)].S; return { name: name(m.method), x: S.map((_, j) => j + 1), y: S, color: c.cat[i], points: S.length < 24 }; })} />
        </Panel>
      )}
      {lora && (
        <Panel w={5} title="The low-rank update">
          <Tex block>{`W' = W + A\\,B, \\quad A \\in \\mathbb R^{n\\times r},\\; B \\in \\mathbb R^{r\\times m}`}</Tex>
          <p className="prose">W stays frozen. A starts random and B starts at zero, so the first prediction is exactly the original network's. The two thin matrices hold r(n + m) numbers where W holds nm.</p>
          {lora.trainable >= (snap?.total ?? 0) && <div style={{ marginTop: 8 }}><Note kind="warn">These matrices are so small that this rank trains more numbers than the whole network has. The saving appears when n and m are much larger than r.</Note></div>}
        </Panel>
      )}
    </Lab>
  );
}
