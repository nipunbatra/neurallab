import { useEffect, useMemo, useRef, useState } from 'react';
import { defaultForecast, maxHorizon, type ForecastConfig, type ForecastSnap } from '../../seq/forecast-lab';
import type { CellKind } from '../../seq/forecaster';
import { SERIES, type SeriesKind } from '../../seq/series';
import { useLoop } from '../../lib/loop';
import { LineChart } from '../../ui/charts';
import { Button, Check, Group, Lab, Level, Modal, Note, Panel, RunBar, Segmented, Select, Slider, Tabs, toast } from '../../ui/controls';
import { fmt, int } from '../../ui/format';
import { Heatmap, ScaleKey } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import type { Part } from './index';
import { PartSwitch } from './PartSwitch';

const CELLS: { value: CellKind; label: string; about: string }[] = [
  { value: 'rnn', label: 'Simple RNN', about: 'One state vector, rewritten at every step.' },
  { value: 'gru', label: 'GRU', about: 'Gates decide how much of the state to keep at every step.' },
  { value: 'lstm', label: 'LSTM', about: 'Three gates and a separate memory that is mostly added to, not rewritten.' },
  { value: 'conv', label: '1-D convolution', about: 'Two layers of short filters slide over the window. No memory: it sees the window all at once.' },
  { value: 'mlp', label: 'MLP on the window', about: 'Every input step has its own weights. No memory either.' },
];
const nameOf = (c: CellKind) => CELLS.find((q) => q.value === c)!.label;

/** Settings that suit each series, found by training on it. */
const PRESETS: Record<SeriesKind, Partial<ForecastConfig>> = {
  sines: { length: 1200, noise: 0.08, window: 32, steps: 600, delta: false }, trend: { length: 1200, noise: 0.08, window: 48, steps: 600, delta: true },
  ar2: { length: 1200, noise: 0.08, window: 32, steps: 600, delta: false }, chirp: { length: 1200, noise: 0.08, window: 32, steps: 600, delta: true },
  echo: { length: 4000, noise: 0, window: 24, steps: 1500, delta: false }, power: { window: 48, steps: 800, delta: false, lr: 0.005 },
};

type Snap = ForecastSnap & { fixed: NonNullable<ForecastSnap['fixed']> };
interface Run { id: string; name: string; params: number; steps: number; one: number; many: number }

/** At most `n` buckets, each keeping its lowest and highest value, so a long series keeps its peaks. */
function thin(v: ArrayLike<number>, a: number, b: number, n: number): { x: number[]; y: number[] } {
  const x: number[] = [];
  const y: number[] = [];
  const w = Math.max(1, Math.ceil((b - a) / n));
  for (let s = a; s < b; s += w) {
    let lo = s;
    let hi = s;
    for (let i = s; i < Math.min(b, s + w); i++) { if (v[i] < v[lo]) lo = i; if (v[i] > v[hi]) hi = i; }
    for (const i of lo === hi ? [lo] : lo < hi ? [lo, hi] : [hi, lo]) { x.push(i); y.push(v[i]); }
  }
  return { x, y };
}
const rms = (v: number[]) => Math.sqrt(v.reduce((s, q) => s + q * q, 0) / Math.max(1, v.length));
const base = () => new URL('./', document.baseURI.split('#')[0]).href;

export function Forecasting({ setPart }: { setPart(p: Part): void }) {
  const [cfg, setCfg] = useState<ForecastConfig>(defaultForecast);
  const config = useMemo(() => ({ ...cfg, base: base() }), [cfg]);
  const loop = useLoop<ForecastSnap, typeof config>(() => new Worker(new URL('../../workers/sequences.worker.ts', import.meta.url), { type: 'module' }), config, {
    merge: (prev, next) => (next.fixed ? next : { ...next, fixed: prev?.fixed }),
  });
  const c = useColors();
  const snap = loop.snap?.fixed ? (loop.snap as Snap) : null;
  const patch = (p: Partial<ForecastConfig>) => setCfg((q) => ({ ...q, ...p }));
  const [horizon, setHorizon] = useState(defaultForecast.horizon);
  const ahead = (h: number) => { setHorizon(h); void loop.call('horizon', [h], true).catch((e: Error) => toast(e.message)); };
  // A rebuilt task starts at its default distance, so hand it the chosen one again.
  const fixed = loop.snap?.fixed;
  useEffect(() => { if (fixed && loop.snap && loop.snap.horizon !== horizon && maxHorizon(fixed.split) >= horizon) ahead(horizon); }, [fixed]);
  const [runs, setRuns] = useState<Run[]>([]);
  // Runs are comparable only when they saw the same series, so the list starts again with a new one.
  const seriesKey = JSON.stringify([cfg.series, cfg.length, cfg.noise, horizon, cfg.seed]);
  useEffect(() => setRuns([]), [seriesKey]);
  const noted = useRef('');
  useEffect(() => {
    if (!snap || !loop.done || snap.diverged || snap.horizon !== horizon) return;
    const id = JSON.stringify([cfg.cell, cfg.units, cfg.window, cfg.delta, cfg.gain, cfg.lr, cfg.batch, cfg.steps, cfg.clip]);
    if (noted.current === `${seriesKey}${id}${snap.step}`) return;
    noted.current = `${seriesKey}${id}${snap.step}`;
    const run = { id, name: `${nameOf(cfg.cell)}, ${cfg.units} units, window ${cfg.window}${cfg.delta ? ', predicts change' : ''}`, params: snap.fixed.params, steps: snap.step, one: snap.one.model, many: rms(snap.errors.model) };
    setRuns((q) => [...q.filter((r) => r.id !== id), run]);
  }, [loop.done, snap, horizon]);
  const move = (origin: number) => void loop.call('origin', [origin], true).catch((e: Error) => toast(e.message));

  const f = snap?.fixed;
  const u = f?.unit ? ` ${f.unit}` : '';
  const whole = useMemo(() => f && [
    { name: 'Training', ...thin(f.values, 0, f.split.train, 420), color: c.ink }, { name: 'Validation', ...thin(f.values, f.split.train - 1, f.split.val, 90), color: c.cat[2] }, { name: snap?.test ? 'Test' : 'Test, sealed', ...thin(f.values, f.split.val - 1, f.split.n, 90), color: c.cat[4] },
  ], [f, c, !snap?.test]);
  const about = SERIES.find((s) => s.value === cfg.series)!.about;
  const recurrent = cfg.cell === 'rnn' || cfg.cell === 'gru' || cfg.cell === 'lstm';
  return (
    <Lab
      title="Sequences and graphs" lead="Predict what comes next in a series, see what a recurrent network remembers, and compare it with two baselines that need no training."
      controls={<>
        <Group title="Data">
          <PartSwitch part="forecast" setPart={setPart} />
          <Select<SeriesKind> label="Series" value={cfg.series} options={SERIES} hint={about} onChange={(series) => setCfg((q) => ({ ...q, lr: defaultForecast.lr, ...PRESETS[series], series }))} />
          {cfg.series !== 'power' && <Slider label="Length" value={cfg.length} min={400} max={6000} step={100} onChange={(length) => patch({ length })} />}
          {cfg.series !== 'power' && cfg.series !== 'echo' && <Slider label="Noise" value={cfg.noise} min={0} max={0.6} step={0.02} onChange={(noise) => patch({ noise })} />}
          {f && <p className="small muted">The first {int(f.split.train)} steps train the model, the next {int(f.split.val - f.split.train)} are for validation and the last {int(f.split.n - f.split.val)} for testing. Mean and spread for scaling come from the training part only.</p>}
        </Group>
        <Group title="Model">
          <Select<CellKind> label="Network" value={cfg.cell} options={CELLS} hint={CELLS.find((q) => q.value === cfg.cell)!.about} onChange={(cell) => patch({ cell })} />
          <Slider label="Units" value={cfg.units} min={2} max={48} int onChange={(units) => patch({ units })} />
          <Slider label="Window, in steps" value={cfg.window} min={14} max={96} step={2} onChange={(window) => patch({ window })} hint="How much of the past the model reads before each prediction." />
          <Check label="Predict the change from the last value" checked={cfg.delta} onChange={(delta) => patch({ delta })} />
          {recurrent && <Level from="advanced"><Slider label="Size of the recurrent weights at the start" value={cfg.gain} min={0.2} max={2} step={0.05} onChange={(gain) => patch({ gain })} hint="1 is an orthogonal matrix, which neither shrinks nor stretches the state. Smaller makes gradients vanish, larger lets them grow." /></Level>}
          {f && <p className="small muted">{int(f.params)} parameters.</p>}
        </Group>
        <Group title="Training">
          <Slider label="Learning rate" value={cfg.lr} min={0.0002} max={0.2} log onChange={(lr) => patch({ lr })} />
          <Slider label="Steps" value={cfg.steps} min={50} max={6000} log int onChange={(steps) => patch({ steps })} />
          <Level from="advanced">
            <Slider label="Batch size" value={cfg.batch} min={4} max={128} log int onChange={(batch) => patch({ batch })} />
            <Check label="Clip gradients at norm 1" checked={cfg.clip} onChange={(clip) => patch({ clip })} />
            <Slider label="Seed" value={cfg.seed} min={0} max={999} int onChange={(seed) => patch({ seed })} />
          </Level>
        </Group>
      </>}
    >
      <RunBar
        running={loop.running} onToggle={loop.toggle} onStep={() => loop.step(5)} onReset={loop.reset} busy={loop.busy} stepLabel="Take five training steps" engine="NeuralLab engine, 64-bit floats"
        stats={snap ? [
          { label: 'Step', value: int(snap.step), sub: `of ${int(snap.total)}` }, { label: 'Training error', value: fmt(snap.trainLoss) }, { label: 'Validation error', value: fmt(snap.valLoss) },
        ] : undefined}
      />
      {(loop.error || snap?.diverged) && <Note kind="bad">{loop.error ?? 'Training diverged: the error is no longer a finite number. Lower the learning rate or clip the gradients, then reset.'}</Note>}
      {snap && f && whole && <>
        <Panel title={cfg.series === 'power' ? 'One year of electricity use' : 'The whole series'} note="Choose any point to forecast from there.">
          <LineChart series={whole} xLabel={f.stepName === 'hour' ? 'Hour of the year' : 'Step'} yLabel={f.unit || 'Value'} height={170} onPick={move} table={false} refs={[{ axis: 'x', at: snap.view.origin, label: 'forecast starts' }]} />
        </Panel>
        <ForecastPanel snap={snap} cfg={cfg} move={move} horizon={ahead} unit={u} />
        <Panel w={5} title="Error by distance" note={`Averaged over ${snap.errors.origins} starting points in the validation part. Lower is better.`}>
          <LineChart
            series={[
              { name: nameOf(cfg.cell), x: steps(snap.errors.model.length), y: snap.errors.model, color: c.cat[0] }, { name: 'Repeat last value', x: steps(snap.errors.last.length), y: snap.errors.last, color: c.cat[1], dash: true },
              { name: 'Repeat last season', x: steps(snap.errors.season.length), y: snap.errors.season, color: c.cat[3], dash: true },
            ]}
            xLabel={`${f.stepName === 'hour' ? 'Hours' : 'Steps'} ahead`} yLabel={`Typical error (RMSE)${f.unit ? `, ${f.unit}` : ''}`} height={250} yDomain={[0, Math.max(...[...snap.errors.last, ...snap.errors.season, ...snap.errors.model].filter(Number.isFinite)) * 1.06]}
          />
          <p className="small muted" style={{ marginTop: 6 }}>{verdict(snap, nameOf(cfg.cell))}</p>
        </Panel>
        <Panel w={6} title="Learning" note="Mean squared error one step ahead, after scaling. The dashed lines are baselines that need no training.">
          <LineChart
            series={[{ name: 'Training', x: snap.history.step, y: snap.history.train, color: c.ink }, { name: 'Validation', x: snap.history.step, y: snap.history.val, color: c.cat[2] }]} xLabel="Step" yLabel="Mean squared error" logY height={230} yDomain={span([...snap.history.train, ...snap.history.val, f.lastMse, f.seasonMse])}
            refs={[{ axis: 'y', at: f.lastMse, label: `repeat last value ${fmt(f.lastMse, 2)}` }, { axis: 'y', at: f.seasonMse, label: `repeat last season ${fmt(f.seasonMse, 2)}` }]}
          />
        </Panel>
        <Panel w={6} title="Finished runs on this series" note="Ordered by error on the validation part, which is there for choosing. The test part stays sealed until you have chosen.">
          {runs.length ? (
            <div className="scroll-x"><table className="data">
              <thead><tr><th>Network</th><th className="n">Parameters</th><th className="n">1 step ahead</th><th className="n">Over {snap.horizon} steps</th></tr></thead>
              <tbody>{[...runs].sort((a, b) => a.many - b.many).map((r) => <tr key={r.id}><td>{r.name}<br /><span className="small muted">{int(r.steps)} steps</span></td><td className="n">{int(r.params)}</td><td className="n">{fmt(r.one)}</td><td className="n">{fmt(r.many)}</td></tr>)}</tbody>
            </table></div>
          ) : <p className="small muted">Train to the end, then change the network and train again. Every finished run is listed here with its validation error.</p>}
          <TestPart snap={snap} name={nameOf(cfg.cell)} unit={u} open={() => void loop.call('test', [], true).catch((e: Error) => toast(e.message))} />
        </Panel>
        <Memory snap={snap} cfg={cfg} />
        <Reach snap={snap} cfg={cfg} />
      </>}
    </Lab>
  );
}

/** Room above and below on a log axis, so reference labels fit. */
const span = (v: number[]): [number, number] => { const q = v.filter((x) => Number.isFinite(x) && x > 0); return [Math.min(...q) * 0.7, Math.max(...q) * 1.8]; };
const steps = (n: number) => Array.from({ length: n }, (_, i) => i + 1);

function verdict(s: Snap, name: string): string {
  const m = rms(s.errors.model);
  const l = rms(s.errors.last);
  const q = rms(s.errors.season);
  const best = Math.min(l, q);
  if (!Number.isFinite(m)) return '';
  const who = l < q ? 'repeating the last value' : 'repeating the last season';
  if (m < best * 0.98) return `Over the whole horizon the ${name} makes ${fmt((1 - m / best) * 100, 2)}% less error than ${who}, the better of the two baselines.`;
  if (m <= best * 1.02) return `Over the whole horizon the ${name} is about as good as ${who}.`;
  return `Over the whole horizon ${who} is still better, by ${fmt((m / best - 1) * 100, 2)}%. A trained model is only worth having if it beats this.`;
}

function TestPart({ snap, name, unit, open }: { snap: Snap; name: string; unit: string; open(): void }) {
  const [ask, setAsk] = useState(false);
  const t = snap.test;
  const value = (one: number, many: number[]) => <><td className="n">{fmt(one)}{unit}</td><td className="n">{fmt(rms(many))}{unit}</td></>;
  return (
    <>
      <h3 style={{ margin: '18px 0 6px' }}>Test part</h3>
      {!t ? <div className="row tight"><Button onClick={() => setAsk(true)} disabled={snap.step === 0}>Open the test part</Button>{snap.step === 0 && <span className="small muted">Train first.</span>}</div> : <>
        <div className="scroll-x"><table className="data">
          <thead><tr><th>At step {int(t.step)}</th><th className="n">1 step ahead</th><th className="n">Over {snap.horizon} steps</th></tr></thead>
          <tbody>
            <tr><td>{name}</td>{value(t.one.model, t.errors.model)}</tr>
            <tr><td>Repeat last value</td>{value(t.one.last, t.errors.last)}</tr>
            <tr><td>Repeat last season</td>{value(t.one.season, t.errors.season)}</tr>
          </tbody>
        </table></div>
        <p className="small muted" style={{ marginTop: 6 }}>If you change the network because of these numbers, they stop being an honest test. You can now also start forecasts in the test part.</p>
      </>}
      <Modal open={ask} title="Open the test part?" onClose={() => setAsk(false)}>
        <div className="stack">
          <p>The last steps of the series give an honest score only if they play no part in your choices. Open them when you have finished choosing the network and its settings. They stay open for this run.</p>
          <div className="row"><Button variant="primary" onClick={() => { setAsk(false); open(); }}>Open it</Button><Button onClick={() => setAsk(false)}>Not yet</Button></div>
        </div>
      </Modal>
    </>
  );
}

function ForecastPanel({ snap, cfg, move, horizon, unit }: { snap: Snap; cfg: ForecastConfig; move(o: number): void; horizon(h: number): void; unit: string }) {
  const c = useColors();
  const { view: v, fixed: f } = snap;
  const past = Math.max(cfg.window, f.season);
  const at = (n: number) => Array.from({ length: n + 1 }, (_, i) => v.origin - 1 + i);
  // Forecast lines start at the last known value, so they join the past.
  const from = (y: Float64Array) => [f.values[v.origin - 1], ...y];
  const a = Math.max(0, v.origin - past);
  const hist = f.values.slice(a, v.origin);
  const future = f.values.slice(v.origin - 1, v.origin + v.horizon);
  const inTest = v.origin >= f.split.val;
  const err = Math.sqrt(v.model.reduce((s, y, i) => s + (y - f.values[v.origin + i]) ** 2, 0) / v.model.length);
  return (
    <Panel w={7} title={`Forecast ${v.horizon} ${f.stepName}s ahead`} note="The network predicts one step, reads its own prediction as if it were real, and repeats. Its mistakes feed back too.">
      <LineChart
        series={[
          { name: 'Known past', x: Array.from({ length: hist.length }, (_, i) => a + i), y: hist, color: c.ink }, { name: 'What really followed', x: at(v.horizon), y: future, color: c.ink3 },
          { name: nameOf(cfg.cell), x: at(v.horizon), y: from(v.model), color: c.cat[0] }, { name: 'Repeat last value', x: at(v.horizon), y: from(v.last), color: c.cat[1], dash: true }, { name: 'Repeat last season', x: at(v.horizon), y: from(v.season), color: c.cat[3], dash: true },
        ]}
        xLabel={f.stepName === 'hour' ? 'Hour of the year' : 'Step'} yLabel={f.unit || 'Value'} height={250}
      />
      <div className="sq-grid" style={{ marginTop: 10 }}>
        <Slider label="Forecast starts at" value={v.origin} min={past} max={(snap.test ? f.split.n : f.split.val) - 2} int onChange={move} />
        <Slider label="Steps ahead" value={snap.horizon} min={4} max={Math.min(120, maxHorizon(f.split))} int onChange={horizon} />
      </div>
      <p className="small muted" style={{ marginTop: 6 }}>Error of this forecast: {fmt(err)}{unit}. {inTest ? 'It starts in the test part, which the model has never seen.' : v.origin >= f.split.train ? 'It starts in the validation part.' : 'It starts inside the training part, so the model may have seen this stretch.'}</p>
    </Panel>
  );
}

function Memory({ snap, cfg }: { snap: Snap; cfg: ForecastConfig }) {
  const c = useColors();
  const { view: v } = snap;
  const L = cfg.window;
  const maps = v.hidden ? [{ name: 'Hidden state', values: v.hidden, gate: false }, ...(v.cellState ? [{ name: 'Memory cell', values: v.cellState, gate: false }] : []), ...v.gates.map((g) => ({ ...g, gate: true }))] : [];
  const [pick, setPick] = useState('Hidden state');
  const m = maps.find((q) => q.name === pick) ?? maps[0];
  const about: Record<string, string> = {
    'Hidden state': 'The vector handed from step to step. The last column is all the output layer gets to see.', 'Memory cell': 'The LSTM’s long-term store. It changes only by what the gates let in and out.',
    'Keep gate': 'Near 1 the unit keeps its old value, near 0 it takes the new one. PyTorch calls this the update gate.', 'Reset gate': 'Near 0 the unit ignores the old state when it proposes a new value.',
    'Input gate': 'How much of the new value is written to memory.', 'Forget gate': 'How much of the old memory is kept: 1 keeps everything.', 'Output gate': 'How much of the memory is shown to the rest of the network.',
  };
  const mean = m ? Array.from({ length: L }, (_, t) => { let s = 0; for (let k = 0; k < cfg.units; k++) s += m.values[k * L + t] / cfg.units; return s; }) : [];
  return (
    <Panel w={6} title="What the network remembers" note={m ? `Reading the ${L} steps before the forecast, from left to right.` : undefined}>
      {!m ? <p>A {cfg.cell === 'conv' ? 'convolution' : 'plain MLP'} has no memory. It reads the whole window at once, so there is no state to follow. Choose a recurrent network to see one.</p> : <>
        {maps.length > 1 && <Tabs label="State or gate" value={m.name} onChange={setPick} options={maps.map((q) => ({ value: q.name, label: q.name }))} />}
        <LineChart series={[{ name: 'Input', x: Array.from({ length: L }, (_, i) => i - L), y: v.window, color: c.ink }]} xLabel="Steps before the forecast" yLabel="Input" height={110} table={false} />
        <div style={{ margin: '8px 14px 0 52px' }}>
          <Heatmap data={m.values} rows={cfg.units} cols={L} kind={m.gate ? 'sequential' : 'diverging'} max={m.gate ? 1 : undefined} label={`${m.name}, one row per unit`} rowName={(k) => `unit ${k + 1}`} colName={(t) => `${L - t} steps back`} maxCell={40} minCell={2} />
        </div>
        <div className="row between small muted" style={{ marginTop: 6 }}>
          <span>One row per unit.{m.gate ? ` Average ${fmt(mean.reduce((s, q) => s + q, 0) / L, 2)}.` : ''}</span>
          {m.gate ? <ScaleKey kind="sequential" lo="0, closed" hi="1, open" /> : <ScaleKey lo="negative" hi="positive" />}
        </div>
        <p className="small muted" style={{ marginTop: 6 }}>{about[m.name]}</p>
      </>}
    </Panel>
  );
}

function Reach({ snap, cfg }: { snap: Snap; cfg: ForecastConfig }) {
  const c = useColors();
  const [kind, setKind] = useState<'state' | 'input'>('state');
  const has = !!snap.reach.state;
  const show = has ? kind : 'input';
  const now = show === 'state' ? snap.reach.state! : snap.reach.input;
  const start = show === 'state' ? snap.fixed.initial.state! : snap.fixed.initial.input;
  const L = now.length;
  const x = Array.from({ length: L }, (_, i) => i - L);
  const floor = (v: ArrayLike<number>) => Array.from(v, (q) => Math.max(q, 1e-16));
  const ratio = now[0] / now[L - 1];
  return (
    <Panel w={6} title="How far back learning can reach" note={show === 'state' ? 'Size of the derivative of the prediction with respect to the state after each step, averaged over 16 validation windows.' : 'Size of the derivative of the prediction with respect to each input value, averaged over 16 validation windows.'}>
      {has && <div className="row" style={{ marginBottom: 8 }}><Segmented label="Derivative with respect to" value={kind} onChange={setKind} options={[{ value: 'state', label: 'State' }, { value: 'input', label: 'Input' }]} /></div>}
      <LineChart series={[{ name: 'Before training', x, y: floor(start), color: c.ink3, dash: true }, { name: 'Now', x, y: floor(now), color: c.cat[0] }]} xLabel="Steps before the forecast" yLabel="Gradient size" logY height={230} />
      <p className="small muted" style={{ marginTop: 6 }}>
        {show === 'state'
          ? <>A step of learning can only fix what the gradient reaches. {ratio < 1e-3 ? `Here the first step receives ${fmt(ratio, 2)} times the gradient of the last one: it has all but vanished, so whatever happened ${L} steps ago teaches the network almost nothing.` : ratio > 10 ? `Here the first step receives ${fmt(ratio, 2)} times the gradient of the last one: it grows on the way back, which can make training unstable without clipping.` : `Here the first step still receives ${fmt(ratio, 2)} times the gradient of the last one.`}</>
          : `Peaks show which past steps this ${nameOf(cfg.cell)} actually uses.`}
        {cfg.series === 'echo' && ' On the echo series the useful input lies exactly 20 steps back.'}
      </p>
    </Panel>
  );
}

