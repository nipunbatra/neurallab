import { useMemo, useState } from 'react';
import { TRAIN, generate } from '../../data/tabular';
import { meanStd } from '../../engine/metrics';
import { meanBand } from '../../lib/bands';
import { useBatch } from '../../lib/jobs';
import type { SessionJob, SessionResult } from '../../nn/jobs';
import { defaultConfig, domainOf, type LabConfig } from '../../nn/session';
import { LineChart } from '../../ui/charts';
import { Button, Check, Group, Lab, Level, Note, Panel, Progress, Select, Slider } from '../../ui/controls';
import { DataControls } from '../../ui/dataset';
import { fmt, pct, plural } from '../../ui/format';
import { CurvePlot, FieldPlot, type PlotPoint } from '../../ui/plots';
import { Strip } from '../../ui/strip';
import { useColors } from '../../ui/theme';
import { Evidence } from './Evidence';

type Id = 'none' | 'small' | 'decay' | 'l1' | 'dropout' | 'jitter' | 'early' | 'data';
const CONDITIONS: { id: Id; label: string; about: string }[] = [
  { id: 'none', label: 'No regularization', about: 'The baseline every other row is compared with.' },
  { id: 'decay', label: 'Weight decay', about: 'Pulls every weight towards zero.' },
  { id: 'l1', label: 'L1 penalty', about: 'Pulls weights to zero at a constant rate, so many end up tiny.' },
  { id: 'dropout', label: 'Dropout', about: 'Silences random units at each step.' },
  { id: 'jitter', label: 'Input jitter', about: 'Augments the data with fresh noise at each step.' },
  { id: 'early', label: 'Early stopping', about: 'Keeps the weights with the best validation loss.' },
  { id: 'small', label: 'Smaller network', about: 'Four units per layer.' },
  { id: 'data', label: 'Four times the data', about: 'Not a regularizer, but often the strongest remedy.' },
];
type Vary = 'all' | 'init' | 'data';

export function Regularizers({ tabs }: { tabs: React.ReactNode }) {
  const c = useColors();
  const [data, setData] = useState({ ...defaultConfig.data, kind: 'moons' as LabConfig['data']['kind'], n: 60, noise: 0.35, labelNoise: 0.1 });
  const [on, setOn] = useState<Record<Id, boolean>>({ none: true, small: true, decay: true, l1: false, dropout: true, jitter: true, early: true, data: true });
  const [str, setStr] = useState({ decay: 0.3, l1: 0.002, dropout: 0.4, jitter: 0.3 });
  const [width, setWidth] = useState(48);
  const [epochs, setEpochs] = useState(300);
  const [seeds, setSeeds] = useState(8);
  const [vary, setVary] = useState<Vary>('all');
  const [measure, setMeasure] = useState<'error' | 'loss'>('error');
  const [sel, setSel] = useState<Id>('none');
  const [run, setRun] = useState(0);
  const batch = useBatch<SessionJob>();
  const [done, setDone] = useState<{ ids: Id[]; seeds: number; data: LabConfig['data']; jobs: SessionJob[] } | null>(null);

  const make = (id: Id, s: number): LabConfig => {
    const train = data.n * (id === 'data' ? 4 : 1);
    const val = Math.max(40, Math.round(train * 0.5)), test = 1000;
    const n = train + val + test;
    const seed = (k: number) => k * 101 + s;
    const base: LabConfig = {
      ...defaultConfig,
      data: { ...data, n, valFrac: val / n, testFrac: test / n, seed: vary === 'init' ? data.seed : data.seed + 1000 * s },
      net: { ...defaultConfig.net, hidden: id === 'small' ? [4, 4] : [width, width], activation: 'relu', init: 'heNormal', dropout: id === 'dropout' ? str.dropout : 0 },
      seed: vary === 'data' ? 1 : seed(1),
      train: { ...defaultConfig.train, epochs, seed: vary === 'data' ? 1 : seed(2), l1: id === 'l1' ? str.l1 : 0, augment: id === 'jitter' ? str.jitter : 0, earlyStopping: id === 'early', patience: 25,
        optimizer: { ...defaultConfig.train.optimizer, kind: 'adamw', lr: 0.01, weightDecay: id === 'decay' ? str.decay : 0 } },
    };
    return base;
  };
  const ids = CONDITIONS.filter((q) => on[q.id] || q.id === 'none').map((q) => q.id);
  const start = () => {
    const jobs: SessionJob[] = ids.flatMap((id) => Array.from({ length: seeds }, (_, s) => ({ kind: 'session' as const, config: make(id, s), test: true, field: 44, points: 100 })));
    setDone({ ids, seeds, data, jobs });
    setRun(0);
    setSel('none');
    void batch.run(jobs);
  };
  const D = done;
  const res = (id: Id): (SessionResult | null)[] => D ? D.ids.includes(id) ? batch.results.slice(D.ids.indexOf(id) * D.seeds, (D.ids.indexOf(id) + 1) * D.seeds) : [] : [];
  const cls = (D?.data ?? data) && generate({ ...(D?.data ?? data), n: 40 }).task === 'classification';
  const err = (r: SessionResult | null, w: 'train' | 'test'): number | null => (r ? (measure === 'loss' ? r.final[w]! : cls ? 1 - (w === 'train' ? r.final.trainMetric : r.final.testMetric!) : w === 'train' ? r.final.trainMetric : r.final.testMetric!) : null);
  const f = (v: number) => (measure === 'error' && cls ? pct(v, 1) : fmt(v));
  const name = measure === 'loss' ? 'loss' : cls ? 'error rate' : 'RMSE';
  const label = (id: Id) => CONDITIONS.find((q) => q.id === id)!.label;
  const color = (id: Id) => (id === 'none' ? c.ink2 : c.cat[0]);

  const rows = (D?.ids ?? []).map((id) => {
    const te = res(id).map((r) => err(r, 'test'));
    const tr = res(id).map((r) => err(r, 'train'));
    const base = res('none').map((r) => err(r, 'test'));
    const diff = te.map((v, i) => (v !== null && base[i] !== null ? v - base[i]! : null)).filter((v): v is number => v !== null);
    const ok = (v: (number | null)[]) => v.filter((q): q is number => q !== null);
    return { id, te, tr: ok(tr), diff, better: diff.filter((d) => d < 0).length, sTe: meanStd(ok(te)), sTr: meanStd(ok(tr)), sD: meanStd(diff) };
  });
  const complete = rows.length > 0 && !batch.running && rows.every((r) => r.te.every((v) => v !== null));
  const curves = res(sel).filter((r): r is SessionResult => !!r);
  const tb = meanBand(curves.map((r) => ({ x: r.history.map((h) => h.epoch), y: r.history.map((h) => h.train) })));
  const vb = meanBand(curves.map((r) => ({ x: r.history.map((h) => h.epoch), y: r.history.map((h) => h.val) })));
  const helped = rows.filter((r) => r.id !== 'none' && r.sD.mean + r.sD.ci95 < 0);
  const hurt = rows.filter((r) => r.id !== 'none' && r.sD.mean - r.sD.ci95 > 0);
  const unclear = rows.filter((r) => r.id !== 'none' && !helped.includes(r) && !hurt.includes(r));
  const baseRow = rows.find((r) => r.id === 'none');

  return (
    <Lab title="Generalization" lead="A network with room to spare can memorize a small, noisy training set. Compare remedies fairly: same data, same starting weights, many repeats, and an interval around every average."
      controls={<>
        <Group title="Data"><DataControls value={data} onChange={(d) => setData(d as typeof data)} maxPoints={600} /><p className="small muted">Points are training examples. Half as many go to validation, and 1,000 fresh ones to testing.</p></Group>
        <Group title="Remedies">
          {CONDITIONS.map((q) => (
            <div key={q.id} className="stack tight">
              <Check label={q.label} checked={on[q.id] || q.id === 'none'} disabled={q.id === 'none'} onChange={(v) => setOn({ ...on, [q.id]: v })} />
              {on[q.id] && q.id === 'decay' && <Slider label="Strength" name="Weight decay strength" value={str.decay} min={0.001} max={3} log onChange={(decay) => setStr({ ...str, decay })} />}
              {on[q.id] && q.id === 'l1' && <Slider label="Strength" name="L1 strength" value={str.l1} min={0.0001} max={0.05} log onChange={(l1) => setStr({ ...str, l1 })} />}
              {on[q.id] && q.id === 'dropout' && <Slider label="Share silenced" value={str.dropout} min={0.05} max={0.8} step={0.05} onChange={(dropout) => setStr({ ...str, dropout })} />}
              {on[q.id] && q.id === 'jitter' && <Slider label="Noise size" value={str.jitter} min={0.02} max={1} step={0.02} onChange={(jitter) => setStr({ ...str, jitter })} />}
            </div>
          ))}
        </Group>
        <Group title="Experiment">
          <Slider label="Runs per remedy" value={seeds} min={3} max={30} int onChange={setSeeds} />
          <Slider label="Units per hidden layer" value={width} min={4} max={128} int log onChange={setWidth} />
          <Slider label="Epochs" value={epochs} min={50} max={1000} int log onChange={setEpochs} />
          <Level from="advanced"><Select<Vary> label="What changes between runs" value={vary} onChange={setVary} options={[{ value: 'all', label: 'Data sample and initial weights' }, { value: 'data', label: 'Only the data sample' }, { value: 'init', label: 'Only the initial weights and shuffling' }]} /></Level>
          <Button variant="primary" onClick={start} disabled={batch.running}>Run {plural(ids.length * seeds, 'training')}</Button>
        </Group>
      </>}>
      {tabs}
      {batch.running && <Progress value={batch.progress} label={`${batch.results.filter(Boolean).length} of ${batch.jobs.length} finished`} onStop={batch.stop} />}
      {batch.error && <Note kind="bad">{batch.error}</Note>}
      {!D ? <Panel title="Ready to run"><p>Each remedy will train {seeds} networks with two hidden layers of {width} units on {data.n} noisy points. Runs with the same number share their data and starting weights, so differences come from the remedy.</p><p className="muted">Before you run it, guess which remedy wins.</p><div><Button variant="primary" onClick={start}>Run {plural(ids.length * seeds, 'training')}</Button></div></Panel> : <>
        <Panel title={`Test ${name}`} note="Lower is better. Click a dot to see that run’s decision regions below." actions={<Select label="Measure" hideLabel value={measure} onChange={setMeasure} options={[{ value: 'error', label: cls ? 'Error rate' : 'RMSE' }, { value: 'loss', label: 'Loss' }]} />}>
          <Strip axis={`Test ${name}`} format={f} picked={run} onPick={(id, k) => { setSel(id as Id); setRun(k); }} reference={baseRow && baseRow.sTe.n ? { at: baseRow.sTe.mean, label: 'baseline mean' } : undefined}
            rows={rows.map((r) => ({ key: r.id, label: label(r.id), color: color(r.id), values: r.te }))} />
        </Panel>
        <Panel title="Paired comparison" note="Run by run, how much each remedy changes the test result relative to the baseline trained on the same data. The last row draws a larger sample of its own.">
          <div className="scroll-x"><table className="data">
            <thead><tr><th>Remedy</th><th className="n">Training {name}</th><th className="n">Test {name}</th><th className="n">Gap</th><th className="n">Change from baseline</th><th className="n">Better in</th></tr></thead>
            <tbody>{rows.map((r) => <tr key={r.id}><td>{label(r.id)}</td><td className="n">{r.sTr.n ? f(r.sTr.mean) : '–'}</td><td className="n">{r.sTe.n ? f(r.sTe.mean) : '–'}</td><td className="n">{r.sTe.n ? f(r.sTe.mean - r.sTr.mean) : '–'}</td>
              <td className="n">{r.id === 'none' || r.diff.length < 2 ? '–' : <>{r.sD.mean > 0 ? '+' : ''}{f(r.sD.mean)} <span className="muted">± {f(r.sD.ci95)}</span></>}</td><td className="n">{r.id === 'none' ? '–' : `${r.better} of ${r.diff.length}`}</td></tr>)}</tbody>
          </table></div>
        </Panel>
        <Panel title="Learning curves" actions={<Select label="Remedy" hideLabel value={sel} onChange={setSel} options={D.ids.map((id) => ({ value: id, label: label(id) }))} />} note={`Mean of ${plural(curves.length, 'run')} with a 95% interval.`}>
          {tb.x.length > 0 && <LineChart height={260} xLabel="Epoch" yLabel="Loss" series={[{ name: 'Training', color: c.ink, x: tb.x, y: tb.y, band: tb.band }, { name: 'Validation', color: c.cat[2], x: vb.x, y: vb.y, band: vb.band }]} />}
        </Panel>
        <Evidence
          observed={complete ? <ul>
            <li>The baseline’s test {name} exceeds its training {name} by {f(baseRow!.sTe.mean - baseRow!.sTr.mean)}.</li>
            {helped.length > 0 && <li>Better than the baseline, with an interval clear of zero: {helped.map((r) => label(r.id).toLowerCase()).join(', ')}.</li>}
            {hurt.length > 0 && <li>Worse, with an interval clear of zero: {hurt.map((r) => label(r.id).toLowerCase()).join(', ')}.</li>}
            {unclear.length > 0 && <li>No clear difference with {D.seeds} runs: {unclear.map((r) => label(r.id).toLowerCase()).join(', ')}.</li>}
          </ul> : <p className="muted">Finish the runs to see a summary.</p>}
          general={<ul><li>No regularizer helps on every problem. Too much of any of them causes underfitting.</li><li>These intervals cover variation between runs on this one problem. They say nothing about other datasets.</li><li>With several remedies compared at once, one in twenty 95% intervals misses the truth by chance.</li></ul>} />
        <Panel title={`Run ${run + 1}, what each network learned`}>
          <div className="mini-grid">{D.ids.map((id) => <Learned key={id} title={label(id)} cfg={D.jobs[D.ids.indexOf(id) * D.seeds + run].config} r={res(id)[run] ?? null} selected={id === sel} />)}</div>
        </Panel>
      </>}
    </Lab>
  );
}

function Learned({ title, cfg, r, selected }: { title: string; cfg: LabConfig; r: SessionResult | null; selected: boolean }) {
  const c = useColors();
  const key = JSON.stringify(cfg.data);
  const { ds, domain, pts } = useMemo(() => {
    const ds = generate(cfg.data);
    const pts: PlotPoint[] = [];
    for (let i = 0; i < ds.n; i++) if (ds.split[i] === TRAIN) pts.push({ x: ds.X[i * ds.d], y: ds.task === 'classification' ? ds.X[i * ds.d + 1] : ds.y[i], k: ds.task === 'classification' ? ds.y[i] : -1 });
    return { ds, pts, domain: domainOf(ds, cfg.data) };
  }, [key]);
  const grid = useMemo(() => Array.from({ length: 160 }, (_, i) => domain.x0 + (i / 159) * (domain.x1 - domain.x0)), [domain]);
  return (
    <figure className="mini" data-selected={selected}>
      <figcaption>{title}{r?.diverged ? ' (diverged)' : ''}</figcaption>
      {ds.task === 'classification' ? <FieldPlot domain={domain} field={r?.field} G={r?.fieldSize} K={ds.classes} points={pts} radius={2.4} axes={false} boundary label={`${title}: decision regions`} />
        : <CurvePlot domain={domain} height={170} label={`${title}: fitted curve`} curves={r?.field ? [{ x: grid, y: r.field.subarray(0, 160), name: 'Fit', color: c.ink }] : []} points={pts.map((p) => ({ x: p.x, y: p.y }))} />}
    </figure>
  );
}
