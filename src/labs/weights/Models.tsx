import { useEffect, useMemo, useState } from 'react';
import { DATASETS } from '../../data/tabular';
import { RNG } from '../../engine/rng';
import type { Loop } from '../../lib/loop';
import type { Activation } from '../../nn/layers';
import { useExperiments } from '../../store/experiments';
import { usePlayground } from '../../store/playground';
import { Button, Group, Lab, Note, Panel, Progress, Select, Slider, Stats, toast } from '../../ui/controls';
import { fmt } from '../../ui/format';
import { Tex } from '../../ui/math';
import { Heatmap, ScaleKey } from '../../ui/plots';
import { permute, unitGroups } from '../../weights/align';
import { compatibility } from '../../weights/ops';
import { PLANS, type PlanKind } from '../../weights/plans';
import type { TrainSnap } from '../../workers/weights.worker';
import { Prediction, metric, metricName, useEntry } from './shared';
import { addPlayground, bench, describeEntry, designOf, fieldOf, score, useWeights, type Entry } from './store';

const LEAD = 'A trained network is one point in a space with a dimension for every weight. Here you move around in that space: between networks, away from them, and along shortcuts.';

export function Models({ loop }: { loop: Loop<TrainSnap> }) {
  const { models, plan, setPlan, pick, remove, a, b } = useWeights();
  const { config } = plan;
  const net = (p: Partial<typeof config.net>) => setPlan({ config: { ...config, net: { ...config.net, ...p } } });
  const about = PLANS.find((p) => p.value === plan.plan)!.about;
  const scores = useMemo(() => new Map(models.map((m) => [m.id, score(m.config, m.state)])), [models]);
  const A = useEntry('a');
  const B = useEntry('b');
  const issues = useMemo(() => (A && B ? compatibility(describeEntry(A), describeEntry(B)) : []), [A, B]);
  const blocked = issues.some((i) => i.level === 'block');
  const train = () => { if (loop.done || (loop.snap?.epoch ?? 0) > 0) loop.reset(); loop.play(); };
  return (
    <Lab
      title="Weight space" lead={LEAD}
      controls={<>
        <Group title="Train a family here">
          <Select<PlanKind> label="How they are related" value={plan.plan} options={PLANS} onChange={(p) => setPlan({ plan: p, count: p === 'path' ? 5 : 3, ...(p === 'halves' ? { shared: 0.5, config: { ...config, data: { ...config.data, kind: 'gaussians' } } } : p === 'branch' ? { shared: 0.2 } : {}) })} hint={about} />
          {plan.plan !== 'halves' && <Slider label={plan.plan === 'path' ? 'Snapshots' : 'Networks'} value={plan.count} min={2} max={8} int onChange={(count) => setPlan({ count })} />}
          {(plan.plan === 'branch' || plan.plan === 'halves') && <Slider label="Share of training done together" value={plan.shared} min={0} max={0.95} step={0.05} onChange={(shared) => setPlan({ shared })} />}
          <Select label="Data" value={config.data.kind} options={DATASETS.map((d) => ({ value: d.kind, label: d.label }))} onChange={(kind) => setPlan({ config: { ...config, data: { ...config.data, kind } } })} />
          <Slider label="Units per hidden layer" value={config.net.hidden[0]} min={2} max={64} int onChange={(n) => net({ hidden: config.net.hidden.map(() => n) })} />
          <Slider label="Hidden layers" value={config.net.hidden.length} min={1} max={4} int onChange={(n) => net({ hidden: Array.from({ length: n }, () => config.net.hidden[0]) })} />
          <Select<Activation> label="Activation" value={config.net.activation} options={[{ value: 'tanh', label: 'tanh' }, { value: 'relu', label: 'ReLU' }, { value: 'gelu', label: 'GELU' }]} onChange={(activation) => net({ activation, init: activation === 'tanh' ? 'glorotUniform' : 'heNormal' })} />
          <Slider label="Epochs" value={config.train.epochs} min={10} max={600} int onChange={(epochs) => setPlan({ config: { ...config, train: { ...config.train, epochs } } })} />
          <Slider label="First seed" value={config.seed} min={1} max={99} int onChange={(seed) => setPlan({ config: { ...config, seed, train: { ...config.train, seed } } })} />
          {loop.running && loop.snap ? <Progress value={loop.snap.epoch / loop.snap.total} label={`Epoch ${loop.snap.epoch}`} onStop={loop.pause} /> : <Button variant="primary" disabled={!!loop.busy} onClick={train}>Train</Button>}
          <p className="small muted">Training again replaces the networks trained here.</p>
          {loop.error && <Note kind="bad">{loop.error}</Note>}
        </Group>
        <Bring />
      </>}
    >
      <Panel title="Networks" note="Pick two to compare. Losses are measured on each network's own data. The test set stays closed in this lab.">
        {models.length === 0 ? <p className="muted">{loop.running || loop.busy ? 'Training three networks from different random starts.' : 'Train a family, or bring one in from the playground.'}</p> : (
          <div className="scroll-x"><table className="data">
            <thead><tr><th>A</th><th>B</th><th>Name</th><th>Design</th><th className="n">Training loss</th><th className="n">Validation loss</th><th className="n">Validation {A ? metricName(A.config) : 'score'}</th><th><span className="sr">Actions</span></th></tr></thead>
            <tbody>{models.map((m) => { const s = scores.get(m.id)!; return (
              <tr key={m.id}>
                <td><input type="radio" name="pick-a" aria-label={`Use ${m.name} as A`} checked={m.id === a} onChange={() => pick('a', m.id)} /></td>
                <td><input type="radio" name="pick-b" aria-label={`Use ${m.name} as B`} checked={m.id === b} onChange={() => pick('b', m.id)} /></td>
                <td>{m.name}<br /><span className="small muted">{m.note}</span></td><td>{designOf(m)}</td>
                <td className="n">{fmt(s.train)}</td><td className="n">{fmt(s.val)}</td><td className="n">{metric(m.config, s.valMetric)}</td>
                <td><Button size="sm" variant="quiet" onClick={() => remove(m.id)} aria-label={`Remove ${m.name}`}>Remove</Button></td>
              </tr>); })}</tbody>
          </table></div>
        )}
      </Panel>
      {A && <Panel w={6} title={`A: ${A.name}`} note="Filled points are for training, hollow ones for validation."><Prediction config={A.config} state={A.state} label={`Prediction of ${A.name}`} height={280} /></Panel>}
      {B && <Panel w={6} title={`B: ${B.name}`} note="Filled points are for training, hollow ones for validation."><Prediction config={B.config} state={B.state} label={`Prediction of ${B.name}`} height={280} /></Panel>}
      {A && B && (
        <Panel w={5} title="Can A and B be merged?">
          {issues.length === 0 ? <Note kind="good">Yes. Inputs, input scaling, layers, shapes and activations all match.</Note> : (
            <div className="stack">
              {!blocked && <Note kind="good">Yes, with care.</Note>}
              {issues.map((i) => <Note key={i.text} kind={i.level === 'block' ? 'bad' : 'warn'}>{i.text}</Note>)}
            </div>
          )}
          <p className="small muted" style={{ marginTop: 10 }}>Matching shapes only make merging possible. Whether the result works is a separate question, answered under Paths and merging.</p>
        </Panel>
      )}
      {A && <Permutation e={A} />}
    </Lab>
  );
}

function Bring() {
  const add = useWeights((s) => s.add);
  const checkpoints = usePlayground((s) => s.checkpoints);
  const playConfig = usePlayground((s) => s.config);
  const { runs, load } = useExperiments();
  useEffect(() => { void load(); }, []);
  const saved = runs.flatMap((r) => r.checkpoints.map((c) => ({ value: `${r.id}/${c.id}`, label: `${r.name}, ${c.name.toLowerCase()}`, r, c })));
  const [pick, setPick] = useState('');
  const chosen = saved.find((s) => s.value === pick) ?? saved[0];
  return (
    <Group title="Bring one in">
      <Button size="sm" onClick={() => void addPlayground().then((e) => toast(`${e.name} added`))}>Current playground network</Button>
      {checkpoints.length > 0 && <div className="row tight">{checkpoints.map((c) => <Button key={c.id} size="sm" onClick={() => { add({ name: c.name, note: 'Playground checkpoint', origin: 'playground', config: structuredClone(playConfig), state: c.state.model }); toast(`${c.name} added`); }}>{c.name}</Button>)}</div>}
      {saved.length > 0 ? <>
        <Select label="Saved runs" value={chosen.value} options={saved} onChange={setPick} />
        <Button size="sm" onClick={() => { add({ name: chosen.label, note: `Saved run, epoch ${chosen.c.epoch}`, origin: 'saved', config: chosen.r.config, state: chosen.c.state.model }); toast('Saved network added'); }}>Add this one</Button>
      </> : <p className="small muted">Runs you save in the playground appear here too.</p>}
    </Group>
  );
}

function Permutation({ e }: { e: Entry }) {
  const [seed, setSeed] = useState(0);
  const s = bench(e.config);
  const graph = s.info.graph;
  const groups = useMemo(() => unitGroups(graph), [graph]);
  const r = useMemo(() => {
    if (!groups?.length) return null;
    const rng = new RNG(seed);
    const g = groups[0];
    const perm = seed === 0 ? Array.from({ length: g.size }, (_, i) => i) : rng.permutation(g.size);
    const sign = g.odd && seed > 0 ? Array.from({ length: g.size }, () => (rng.next() < 0.5 ? -1 : 1)) : undefined;
    const state = permute(e.state, g, perm, sign);
    const before = fieldOf(e.config, e.state);
    // Compare the raw double-precision outputs, not the rounded picture.
    s.trainer.model.setState(e.state);
    const x = s.split(1).X;
    const p = s.trainer.predict(x);
    s.trainer.model.setState(state);
    const q = s.trainer.predict(x);
    let worst = 0;
    for (let i = 0; i < p.length; i++) worst = Math.max(worst, Math.abs(p[i] - q[i]));
    let moved = 0;
    let count = 0;
    for (const k of Object.keys(e.state.params)) e.state.params[k].data.forEach((v, i) => { count++; if (v !== state.params[k].data[i]) moved++; });
    return { g, state, worst, moved, count, n: before.length };
  }, [e, seed, groups]);
  if (!r) return <Panel w={7} title="Shuffling hidden units"><p className="muted">{groups ? 'This network has no hidden layer, so it has no units to shuffle.' : 'This network contains layers the shuffling code does not handle.'}</p></Panel>;
  const key = r.g.axes.find((x) => x.axis === 1 && e.state.params[x.key].shape.length === 2)!.key;
  const next = r.g.axes.find((x) => x.axis === 0 && e.state.params[x.key].shape.length === 2 && x.key !== key)?.key;
  const show = (k: string, st: Entry['state']) => { const p = st.params[k]; return <Heatmap data={p.data} rows={p.shape[0]} cols={p.shape[1]} maxCell={k === key ? 22 : 9} label={`${k} weights`} rowName={(i) => `from ${i + 1}`} colName={(j) => `to ${j + 1}`} />; };
  return (
    <Panel w={7} title="Shuffling hidden units" actions={<><Button size="sm" variant="primary" onClick={() => setSeed(seed + 1)}>Shuffle</Button><Button size="sm" disabled={seed === 0} onClick={() => setSeed(0)}>Undo</Button></>} note={`Reorder the units of ${r.g.layers.join(' and ')}${r.g.odd ? ', and flip the sign of some,' : ''} then reorder the next layer's inputs to match. Every weight moves and nothing the network computes changes.`}>
      <p className="small muted">Weights into the layer</p>
      {show(key, r.state)}
      {next && <><p className="small muted" style={{ marginTop: 8 }}>Weights out of the layer</p>{show(next, r.state)}</>}
      <div style={{ margin: '6px 0 10px' }}><ScaleKey lo="negative" hi="positive" /></div>
      <Stats items={[{ label: 'Weights changed', value: `${r.moved} of ${r.count}` }, { label: 'Largest change in any validation output', value: r.worst === 0 ? '0' : r.worst.toExponential(1) }]} />
      <p className="small muted" style={{ marginTop: 8 }}>A layer of {r.g.size} units has <Tex>{`${r.g.size}!${r.g.odd ? `\\times 2^{${r.g.size}}` : ''}`}</Tex> such copies, all with the same loss. Two networks trained from different starts almost surely settle near different copies, which is why averaging them directly fails.{r.worst > 0 ? ' The tiny difference is rounding, because the same numbers are added in a different order.' : ''}</p>
    </Panel>
  );
}
