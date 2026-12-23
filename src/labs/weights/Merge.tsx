import { useMemo, useState } from 'react';
import type { ModelState } from '../../nn/model';
import { LineChart, type Series } from '../../ui/charts';
import { Check, Group, Lab, Note, Panel, Segmented, Select, Slider, Stats } from '../../ui/controls';
import { fmt } from '../../ui/format';
import { Tex } from '../../ui/math';
import { useColors } from '../../ui/theme';
import { align } from '../../weights/align';
import { average, barrier, compatibility, interpolate, taskArithmetic } from '../../weights/ops';
import { Empty, Keep, Pick, Prediction, metric, metricName, useEntry } from './shared';
import { bench, describeEntry, score, useWeights, type Entry, type Score } from './store';

const T = Array.from({ length: 41 }, (_, i) => i / 40);
const mergeable = (a: Entry, b: Entry) => !compatibility(describeEntry(a), describeEntry(b)).some((i) => i.level === 'block');
const odd = (e: Entry) => bench(e.config).info.graph.nodes.some((n) => n.activation === 'tanh');

export function Merge() {
  const A = useEntry('a');
  const B = useEntry('b');
  const models = useWeights((s) => s.models);
  if (!A || !B) return <Lab title="Paths and merging" lead={LEAD}><Empty need="Merging needs two networks." /></Lab>;
  return <Paths A={A} B={B} models={models} />;
}
const LEAD = 'Draw a straight line between two trained networks and measure the loss at every point on it. A hump in the middle means the average of two good networks is a bad one.';

function Paths({ A, B, models }: { A: Entry; B: Entry; models: Entry[] }) {
  const c = useColors();
  const [t, setT] = useState(0.5);
  const [what, setWhat] = useState<'loss' | 'metric'>('loss');
  const issues = useMemo(() => compatibility(describeEntry(A), describeEntry(B)), [A, B]);
  const blocked = issues.filter((i) => i.level === 'block');
  const graph = bench(A.config).info.graph;
  const al = useMemo(() => (blocked.length ? null : align(graph, A.state, B.state, odd(A))), [A, B, blocked.length]);
  const line = (b: ModelState) => T.map((q) => score(A.config, interpolate(A.state, b, q)));
  const raw = useMemo(() => (blocked.length ? [] : line(B.state)), [A, B, blocked.length]);
  const matched = useMemo(() => (al ? line(al.state) : []), [al, A]);
  const controls = (
    <>
      <Group title="Path"><Pick which="a" label="From A" /><Pick which="b" label="To B" /><Slider label="Position on the path" value={t} min={0} max={1} step={0.01} onChange={setT} hint="0 is A and 1 is B." /><Segmented label="Measure" fill value={what} onChange={setWhat} options={[{ value: 'loss', label: 'Loss' }, { value: 'metric', label: metricName(A.config) === 'accuracy' ? 'Accuracy' : 'RMSE' }]} /></Group>
    </>
  );
  if (blocked.length) return <Lab title="Paths and merging" lead={LEAD} controls={controls}><Panel title="These two cannot be merged"><div className="stack">{blocked.map((i) => <Note key={i.text} kind="bad">{i.text}</Note>)}</div></Panel></Lab>;
  const series = (r: Score[]): Series[] => [
    { name: 'Training', x: T, y: r.map((s) => (what === 'loss' ? s.train : s.trainMetric)), color: c.ink },
    { name: 'Validation', x: T, y: r.map((s) => (what === 'loss' ? s.val : s.valMetric)), color: c.cat[2] },
  ];
  const all = [...raw, ...matched].flatMap((s) => (what === 'loss' ? [s.train, s.val] : [s.trainMetric, s.valMetric]));
  const top = Math.max(...all);
  const yDomain: [number, number] = what === 'loss' ? [0, top * 1.06] : [Math.min(...all) * 0.95, top * 1.02];
  const h0 = barrier(T, raw.map((s) => s.val));
  const h1 = al ? barrier(T, matched.map((s) => s.val)) : null;
  const here = interpolate(A.state, B.state, t);
  const hereAligned = al ? interpolate(A.state, al.state, t) : null;
  const chart = (r: Score[], title: string) => <LineChart height={210} xLabel="Position between A and B" yLabel={what === 'loss' ? 'Loss' : metricName(A.config) === 'accuracy' ? 'Accuracy' : 'RMSE'} series={series(r)} yDomain={yDomain} refs={[{ axis: 'x', at: t, label: '' }]} onPick={(v) => setT(+v.toFixed(3))} title={title} />;
  return (
    <Lab title="Paths and merging" lead={LEAD} controls={controls}>
      <Panel w={6} title="Straight from A to B" note={`Validation barrier ${fmt(h0.height)}: the highest rise above the line joining the two ends.`}>{chart(raw, '')}</Panel>
      <Panel w={6} title="After matching hidden units" note={h1 ? `Validation barrier ${fmt(h1.height)}. B's units are reordered to line up with A's${odd(A) ? ', with signs flipped where that helps' : ''}. B still computes the same function.` : 'This network contains layers the matching code does not handle.'}>{al && chart(matched, '')}</Panel>
      <Panel w={6} title={`Straight path at ${t.toFixed(2)}`} actions={<Keep name={`${A.name} + ${B.name}`} note={`Straight path at ${t.toFixed(2)}`} config={A.config} state={here} />}><Prediction config={A.config} state={here} label="Prediction on the straight path" /><Line s={score(A.config, here)} e={A} /></Panel>
      {hereAligned && <Panel w={6} title={`Matched path at ${t.toFixed(2)}`} actions={<Keep name={`${A.name} + ${B.name}, matched`} note={`Matched path at ${t.toFixed(2)}`} config={A.config} state={hereAligned} />}><Prediction config={A.config} state={hereAligned} label="Prediction on the matched path" /><Line s={score(A.config, hereAligned)} e={A} /></Panel>}
      {al && h1 && (
        <Panel w={6} title="What the matching did">
          <Stats items={[{ label: 'Distance A to B', value: fmt(al.distBefore) }, { label: 'After matching', value: fmt(al.distAfter) }, { label: 'Units moved', value: `${al.perms.reduce((s, p) => s + p.perm.filter((j, i) => j !== i).length, 0)} of ${al.perms.reduce((s, p) => s + p.perm.length, 0)}` }]} />
          <div style={{ marginTop: 10 }}>{verdict(h0.height, h1.height)}</div>
          <Tex block>{`\\max_{P}\\; \\sum_{i} \\langle w^A_i,\\; w^B_{P(i)} \\rangle`}</Tex>
          <p className="small muted">For each hidden layer, the Hungarian algorithm finds the best one-to-one pairing of units by how alike their weights are. Layers are solved in turn until none changes. That finds a good matching, not always the best one.</p>
        </Panel>
      )}
      <Average models={models} A={A} />
      <Arithmetic models={models} />
    </Lab>
  );
}

function verdict(a: number, b: number) {
  if (a < 0.02) return <Note>The straight path has almost no hump. The two networks already sit in the same valley, as copies that share a start often do.</Note>;
  if (b < 0.25 * a) return <Note kind="good">Matching removes {fmt(100 * (1 - b / a), 2)}% of the barrier. Most of the hump came from the order of the units, not from different solutions.</Note>;
  if (b < a) return <Note>Matching lowers the barrier by {fmt(100 * (1 - b / a), 2)}% and does not remove it. Wider networks usually match better.</Note>;
  return <Note kind="warn">Matching brought the weights closer and did not lower the barrier here. Being near in weight space does not guarantee a low path, most often in narrow networks.</Note>;
}

const Line = ({ s, e }: { s: Score; e: Entry }) => <div style={{ marginTop: 8 }}><Stats items={[{ label: 'Training loss', value: fmt(s.train) }, { label: 'Validation loss', value: fmt(s.val) }, { label: `Validation ${metricName(e.config)}`, value: metric(e.config, s.valMetric) }]} /></div>;

function Average({ models, A }: { models: Entry[]; A: Entry }) {
  const ok = useMemo(() => models.filter((m) => m.id === A.id || mergeable(A, m)), [models, A]);
  const [picked, setOff] = useState<string[] | null>(null);
  // The shared start is barely trained, so it only joins an average when asked to.
  const off = useMemo(() => picked ?? models.filter((m) => m.name === 'Base').map((m) => m.id), [picked, models]);
  const used = ok.filter((m) => !off.includes(m.id));
  const r = useMemo(() => {
    if (used.length < 2) return null;
    const g = bench(A.config).info.graph;
    const base = used[0];
    const plain = average(used.map((m) => m.state));
    const fixed = used.map((m) => (m === base ? m.state : align(g, base.state, m.state, odd(A))?.state));
    const lined = fixed.every(Boolean) ? average(fixed as ModelState[]) : null;
    return { plain, lined, sPlain: score(A.config, plain), sLined: lined && score(A.config, lined) };
  }, [ok, off]);
  const row = (name: string, s: Score, bold = false) => <tr key={name}><td style={{ fontWeight: bold ? 600 : 400 }}>{name}</td><td className="n">{fmt(s.train)}</td><td className="n">{fmt(s.val)}</td><td className="n">{metric(A.config, s.valMetric)}</td></tr>;
  return (
    <Panel w={6} title="Average several" note="Averaging snapshots of one run is stochastic weight averaging. Averaging separate runs needs matching first." actions={r && <Keep name={`Average of ${used.length}`} note={r.sLined && r.sLined.val < r.sPlain.val ? 'Matched to the first, then averaged' : 'Plain average'} config={A.config} state={r.sLined && r.sLined.val < r.sPlain.val ? r.lined! : r.plain} />}>
      <div className="row" style={{ marginBottom: 8 }}>{ok.map((m) => <Check key={m.id} label={m.name} checked={!off.includes(m.id)} onChange={(v) => setOff(v ? off.filter((x) => x !== m.id) : [...off, m.id])} />)}</div>
      {!r ? <p className="muted">Choose at least two networks.</p> : <div className="scroll-x"><table className="data">
        <thead><tr><th>Network</th><th className="n">Training loss</th><th className="n">Validation loss</th><th className="n">Validation {metricName(A.config)}</th></tr></thead>
        <tbody>{used.map((m) => row(m.name, score(A.config, m.state)))}{row('Plain average', r.sPlain, true)}{r.sLined && row('Matched to the first, then averaged', r.sLined, true)}</tbody>
      </table></div>}
      <p className="small muted" style={{ marginTop: 8 }}>Scores use the data of {A.name}. Keeping saves whichever average has the lower validation loss.</p>
    </Panel>
  );
}

function Arithmetic({ models }: { models: Entry[] }) {
  const shared = models.find((m) => m.name === 'Base');
  const [baseId, setBase] = useState<string | null>(null);
  const base = models.find((m) => m.id === baseId) ?? shared ?? models[0];
  const others = useMemo(() => models.filter((m) => m.id !== base.id && mergeable(base, m)).slice(0, 4), [models, base]);
  const [w, setW] = useState<Record<string, number>>({});
  const scales = others.map((m) => w[m.id] ?? 0.5);
  const state = useMemo(() => taskArithmetic(base.state, others.map((m) => m.state), scales), [base, others, scales.join()]);
  const s = score(base.config, state);
  return (
    <Panel title="Task arithmetic" note="A task vector is what training changed: a network minus its starting point. Add task vectors to combine skills, or use a negative amount to remove one." actions={<Keep name="Task mix" note={others.map((m, i) => `${scales[i]} × ${m.name}`).join(', ')} config={base.config} state={state} />}>
      <div className="lab-split" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 20 }}>
        <div className="stack">
          <Select label="Starting point" value={base.id} options={models.map((m) => ({ value: m.id, label: m.name }))} onChange={setBase} />
          {others.map((m, i) => <Slider key={m.id} label={`Amount of ${m.name}`} value={scales[i]} min={-1} max={2} step={0.05} onChange={(v) => setW({ ...w, [m.id]: v })} />)}
          {others.length === 0 && <p className="muted">No other network can be combined with this one.</p>}
          {!shared && <Note>None of these networks is a shared start for separate tasks, so their differences are not task vectors. Train two specialists on the Networks tab to see this work as intended.</Note>}
          {shared && models.some((m) => m.name.endsWith('specialist')) && <p className="small muted">Each specialist forgets part of what it no longer sees. In networks this small, a mix recovers that when the shared start was already good and often fails otherwise, so check the scores.</p>}
          <Tex block>{`\\theta = \\theta_0 + \\sum_i \\lambda_i\\,(\\theta_i - \\theta_0)`}</Tex>
        </div>
        <div><Prediction config={base.config} state={state} label="Prediction of the task mix" /><Line s={s} e={base} /></div>
      </div>
    </Panel>
  );
}
