import { useMemo, useRef, useState } from 'react';
import { toStack } from '../../architecture/edit';
import { PRESETS, TASKS, check, fit, taskShape, text, type TaskId } from '../../architecture/tasks';
import type { ArchConfig, ArchSnap } from '../../architecture/train';
import { useLoop } from '../../lib/loop';
import { go } from '../../lib/router';
import type { GraphSpec } from '../../nn/layers';
import { OPTIMIZERS, type OptimizerKind } from '../../nn/optim';
import { useArchitecture } from '../../store/architecture';
import { datasetLabel, usePlayground } from '../../store/playground';
import { LineChart } from '../../ui/charts';
import { Button, Group, Lab, Level, Note, Panel, RunBar, Segmented, Select, Slider, Stats, toast } from '../../ui/controls';
import { compact, fmt, int, pct, sig } from '../../ui/format';
import { useColors } from '../../ui/theme';
import { CodeDialog, GRAPH_FORMAT } from './Code';
import { GraphEditor } from './GraphEditor';
import { Stack } from './Stack';
import { LayerForm, LayerTable, Palette, RemoveButton, title, useAdder } from './parts';
import './architecture.css';

const make = () => new Worker(new URL('../../workers/architecture.worker.ts', import.meta.url), { type: 'module' });

export default function Architecture() {
  const a = useArchitecture();
  const lab = usePlayground((s) => s.config);
  const c = useColors();
  const adder = useAdder();
  const [code, setCode] = useState(false);
  const [error, setError] = useState('');
  const file = useRef<HTMLInputElement>(null);

  const shape = useMemo(() => { try { return { s: taskShape(a.task, lab), error: '' }; } catch (e) { return { s: null, error: (e as Error).message }; } }, [a.task, lab]);
  const graph = useMemo(() => (shape.s ? fit(a.graph, shape.s) : a.graph), [a.graph, shape]);
  const { info, problems, notes } = useMemo(() => check(graph, shape.s ?? { input: [1], outputs: 1, loss: 'mse', classes: 0, outputMeaning: '' }), [graph, shape]);
  const items = useMemo(() => toStack(graph), [graph]);
  const view = items ? a.view : 'graph';
  const ready = !shape.error && problems.length === 0;
  // Only what changes the numbers restarts training. Positions, names of selections and the view do not.
  const lastGood = useRef<ArchConfig | null>(null);
  if (ready) lastGood.current = { graph, task: a.task, lab, train: a.train, seed: a.seed, examples: a.examples, base: document.baseURI };
  const loop = useLoop<ArchSnap, ArchConfig | null>(make, lastGood.current, { paused: !ready });
  const S = ready ? loop.snap : null;
  const last = S?.history[S.history.length - 1];
  const node = graph.nodes.find((n) => n.id === a.selected) ?? null;
  const commit = (g: GraphSpec, id?: string | null) => a.commit(g, id);
  const score = (v: number | undefined) => (v === undefined || Number.isNaN(v) ? '–' : S?.metric === 'accuracy' ? pct(v) : fmt(v));
  const examples = S?.counts.train ?? (a.task === 'table' ? 0 : a.examples);

  const open = async (f: File) => {
    setError('');
    try {
      const j = JSON.parse(await f.text()) as { format?: string; task?: TaskId; graph?: GraphSpec };
      if (j.format !== GRAPH_FORMAT || !Array.isArray(j.graph?.nodes) || !TASKS.some((t) => t.value === j.task)) throw new Error('This is not a NeuralLab network file.');
      a.load(j.task!, j.graph!);
    } catch (e) { setError(e instanceof SyntaxError ? 'This file is not valid JSON.' : (e as Error).message); }
  };
  const toPlayground = async () => {
    const state = S && S.step > 0 ? await loop.call('state') : null;
    usePlayground.getState().configure({ ...structuredClone(lab), graph: structuredClone(graph), seed: a.seed, train: structuredClone(a.train) });
    void state;
    go('playground');
  };
  const denseOut = graph.nodes.find((n) => n.id === graph.output)?.type === 'dense';

  return (
    <Lab title="Architecture" lead="Put a network together from its parts. Shapes, parameters and cost are checked while you build, and anything that fits can be trained here."
      controls={<>
        <Group title="Task">
          <Select<TaskId> label="What it should learn" value={a.task} options={TASKS} onChange={(t) => { const p = PRESETS.find((q) => q.task === t)!; a.load(t, p.build(taskShape(t, lab)), p.id); }}
            hint={a.task === 'digits' ? 'Name the digit in a 14 × 14 image.' : a.task === 'letters' ? 'Each sequence has two “a” and two “e”. Say which vowel comes last.' : `${datasetLabel(lab)}, ${shape.s ? `${shape.s.input[0]} inputs` : ''}.`} />
          {a.task === 'table' && <Button size="sm" onClick={() => go('playground')}>Change the data</Button>}
          <Select label="Start from" value={a.preset ?? ''} options={[...(a.preset ? [] : [{ value: '', label: 'Your own design' }]), ...PRESETS.filter((p) => p.task === a.task).map((p) => ({ value: p.id, label: p.label }))]} onChange={(id) => { const p = PRESETS.find((q) => q.id === id); if (p && shape.s) a.load(p.task, p.build(shape.s), p.id); }}
            hint={PRESETS.find((p) => p.id === a.preset)?.about} />
        </Group>
        <Group title="Training">
          <Select<OptimizerKind> label="Optimizer" value={a.train.optimizer.kind} options={OPTIMIZERS} onChange={(kind) => a.setTrain({ optimizer: { ...a.train.optimizer, kind } })} />
          <Slider label="Learning rate" value={a.train.optimizer.lr} min={0.0001} max={1} log onChange={(lr) => a.setTrain({ optimizer: { ...a.train.optimizer, lr } })} />
          <Slider label="Batch size" value={a.train.batchSize} min={1} max={256} int log onChange={(batchSize) => a.setTrain({ batchSize })} />
          <Slider label="Epochs" value={a.train.epochs} min={1} max={500} int log onChange={(epochs) => a.setTrain({ epochs })} />
          {a.task !== 'table' && <Slider label="Training examples" value={a.examples} min={100} max={a.task === 'digits' ? 5000 : 4000} int step={100} onChange={(examples) => a.set({ examples })} />}
          <Level from="advanced"><Slider label="Weight seed" value={a.seed} min={0} max={999} int onChange={(seed) => a.set({ seed })} /></Level>
        </Group>
        <Group title="Take it further">
          {a.task === 'table' && <Button disabled={!ready || !denseOut} onClick={toPlayground}>Open in the playground</Button>}
          <Button icon="code" disabled={!info.ok} onClick={() => setCode(true)}>Export the network</Button>
          <input ref={file} type="file" accept=".json,application/json" className="sr" aria-label="Open a network file" onChange={async (e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) await open(f); }} />
          <Button icon="up" onClick={() => file.current?.click()}>Open a file</Button>
          {error && <Note kind="bad">{error}</Note>}
        </Group>
      </>}>
      <RunBar running={loop.running} onToggle={loop.toggle} onStep={() => loop.step(1)} onReset={loop.reset} busy={ready ? loop.busy : null} disabled={!ready} stepLabel="Train on one batch" engine={S?.engine}
        stats={S && last ? [{ label: 'Epoch', value: S.epoch, sub: `of ${S.epochs}` }, { label: 'Training loss', value: fmt(last.train) }, { label: 'Validation loss', value: fmt(last.val) }, { label: S.metric === 'accuracy' ? 'Validation accuracy' : 'Validation RMSE', value: score(last.valMetric) }] : undefined} />
      {shape.error && <Note kind="bad">{shape.error}</Note>}
      {ready && loop.error && <Note kind="bad">{loop.error}</Note>}
      {problems.map((p, i) => <Note key={i} kind="bad">{p.id && p.id !== graph.output ? <b>{p.id}: </b> : null}{p.message}{p.fix && <> <Button size="sm" onClick={() => commit(p.fix!.graph)}>{p.fix.label}</Button></>}</Note>)}
      {notes.map((p, i) => <Note key={i} kind="warn">{p.message}{p.fix && <> <Button size="sm" onClick={() => commit(p.fix!.graph)}>{p.fix.label}</Button></>}</Note>)}

      <Panel w={7} title={view === 'stack' ? 'Layers, from input to output' : 'Computation graph'} note={view === 'graph' ? 'Drag from the dot under a layer to connect it to another. Choose a connection to remove it.' : 'Choose a layer to change it. Sketches show the shape of what comes out.'}
        actions={<div className="row tight">
          <Button size="sm" disabled={!a.past.length} onClick={a.undo}>Undo</Button><Button size="sm" disabled={!a.future.length} onClick={a.redo}>Redo</Button>
          <Segmented<'stack' | 'graph'> label="Editor" value={view} onChange={(v) => { if (v === 'stack' && !items) toast('This network branches, so it can only be shown as a graph.'); a.setView(v); }} options={[{ value: 'stack', label: 'Stack' }, { value: 'graph', label: 'Graph' }]} />
        </div>}>
        {view === 'stack' && items ? <Stack graph={graph} info={info} items={items} selected={a.selected} select={a.select} commit={commit} onAdd={(id) => adder.open(id)} />
          : <GraphEditor graph={graph} info={info} selected={a.selected} select={a.select} commit={commit} />}
        {!items && <p className="small muted">This network branches, so the simple stack view cannot show it.</p>}
      </Panel>
      <div className="arch-side">
        {view === 'graph' && (
          <Panel title={node ? <>{title(node)} <span className="muted">{node.id}</span></> : 'Nothing selected'} actions={node && <RemoveButton graph={graph} node={node} commit={commit} />}>
            {node ? <>
              <LayerForm graph={graph} info={info} node={node} commit={commit} wiring />
              <div className="row tight" style={{ marginTop: 12 }}>
                <Button size="sm" onClick={() => adder.open(node.id)}>Insert after</Button>
                <Button size="sm" onClick={() => adder.open(node.id, true)}>Start a branch</Button>
                {graph.output !== node.id && node.type !== 'input' && <Button size="sm" onClick={() => commit({ ...graph, output: node.id })}>Make it the output</Button>}
              </div>
            </> : <p className="small">Choose a layer in the graph to see its settings, its parameters and what it reads from.</p>}
          </Panel>
        )}
        <Panel title="Size and cost">
          <Stats items={[
            { label: 'Trainable parameters', value: int(info.trainableParams) }, { label: 'Frozen', value: int(info.frozenParams) },
            { label: 'Multiply-adds for one example', value: compact(info.totalMacs) },
            { label: 'For one training epoch', value: examples ? compact(info.totalMacs * examples * 3) : '–', sub: 'forward and backward, roughly' },
          ]} />
          {shape.s && <p className="small muted" style={{ marginTop: 10 }}>Data arrives as {shape.s.input.length > 1 ? text(shape.s.input) : a.task === 'letters' ? `${shape.s.input[0]} letters` : `${shape.s.input[0]} numbers`}. The network must end with {shape.s.outputs === 1 ? 'one number' : `${shape.s.outputs} numbers`}: {shape.s.outputMeaning}.</p>}
        </Panel>
        <Panel title="How much gradient reaches each layer" note="Typical size of the gradient, on a fixed batch, for one parameter of each layer.">
          {S ? <Gradients snap={S} order={info.order.map((n) => n.id)} frozen={graph.nodes.filter((n) => n.frozen).map((n) => n.id)} /> : <p className="small muted">Appears once the network fits together.</p>}
        </Panel>
      </div>
      {S && <Panel title="Loss" w={6}><LineChart height={240} logY xLabel="Epoch" yLabel="Loss" series={[{ name: 'Training', color: c.ink, x: S.history.map((h) => h.epoch), y: S.history.map((h) => h.train) }, { name: 'Validation', color: c.cat[2], x: S.history.map((h) => h.epoch), y: S.history.map((h) => h.val) }]} /></Panel>}
      {S && <Panel title={S.metric === 'accuracy' ? 'Accuracy' : 'Typical error (RMSE)'} w={6}><LineChart height={240} xLabel="Epoch" yLabel={S.metric === 'accuracy' ? 'Share correct' : 'RMSE'} yDomain={S.metric === 'accuracy' ? [0, 1] : undefined} refs={S.chance ? [{ axis: "y", at: S.chance, label: `guessing ${pct(S.chance)}` }] : undefined}
        series={[{ name: 'Training', color: c.ink, x: S.history.map((h) => h.epoch), y: S.history.map((h) => h.trainMetric) }, { name: 'Validation', color: c.cat[2], x: S.history.map((h) => h.epoch), y: S.history.map((h) => h.valMetric) }]} />
        <p className="small muted">Measured on {S.counts.train > 500 ? 'the first 500' : `all ${S.counts.train}`} training examples and {S.counts.val} validation examples.</p></Panel>}
      <Panel title="Every layer in numbers" note="Multiply-adds and values kept are for one example. Training keeps every output in memory until the backward pass has used it."><LayerTable graph={graph} info={info} grads={S?.layers ?? null} /></Panel>
      <Palette graph={graph} info={info} after={adder.at?.id ?? null} beside={adder.at?.beside} onClose={adder.close} commit={(g, id) => { commit(g, id); adder.close(); }} />
      <CodeDialog open={code} onClose={() => setCode(false)} graph={graph} task={a.task} weights={() => loop.call('state')} />
    </Lab>
  );
}

function Gradients({ snap, order, frozen }: { snap: ArchSnap; order: string[]; frozen: string[] }) {
  const rows = order.filter((id) => snap.layers[id]);
  const v = rows.map((id) => snap.layers[id].grad).filter((g) => g > 0);
  if (!v.length) return <p className="small muted">No layer has parameters.</p>;
  const lo = Math.floor(Math.log10(Math.min(...v)) - 0.1);
  const hi = Math.max(lo + 1, Math.ceil(Math.log10(Math.max(...v)) + 0.1));
  const x = (g: number) => `${(100 * (Math.log10(g) - lo)) / (hi - lo)}%`;
  const ticks = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).filter((_, i, all) => all.length < 7 || i % 2 === 0);
  return (
    <div className="arch-grads" role="table" aria-label="Gradient size for each layer">
      {rows.map((id) => { const g = snap.layers[id].grad; return (
        <div key={id} role="row"><span role="cell">{id}</span><span className="track" role="cell" aria-hidden>{ticks.map((t) => <i key={t} style={{ left: x(10 ** t) }} />)}{g > 0 && <b style={{ left: x(g) }} />}</span><span role="cell" className="val">{g > 0 ? sig(g) : frozen.includes(id) ? 'frozen' : '0'}</span></div>
      ); })}
      <div aria-hidden><span /><span className="track axis">{ticks.map((t) => <small key={t} style={{ left: x(10 ** t) }}>{t >= -2 && t <= 2 ? String(+(10 ** t).toPrecision(1)) : `1e${t}`.replace('-', '−')}</small>)}</span><span /></div>
    </div>
  );
}
