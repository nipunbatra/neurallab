import { useMemo, useState } from 'react';
import { SHIFTS, TEST, TRAIN, generate, type ShiftKind } from '../../data/tabular';
import { meanBand } from '../../lib/bands';
import { useBatch } from '../../lib/jobs';
import type { Job, SessionJob } from '../../nn/jobs';
import { defaultConfig, type LabConfig } from '../../nn/session';
import { LineChart } from '../../ui/charts';
import { Button, Group, Lab, Note, Panel, Progress, Select, Slider } from '../../ui/controls';
import { DataControls } from '../../ui/dataset';
import { fmt, pct, plural } from '../../ui/format';
import { CurvePlot, FieldPlot, MarkerKey, type PlotPoint } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { Evidence } from './Evidence';

/** Shifted points can leave the training range, and what the network does out there is the point. */
const WIDE = { x0: -6, x1: 6, y0: -4, y1: 4 };
const AMOUNTS = Array.from({ length: 11 }, (_, i) => i / 10);
type ShiftJob = Extract<Job, { kind: 'shift' }>;

export function Shift({ tabs }: { tabs: React.ReactNode }) {
  const c = useColors();
  const [data, setData] = useState<LabConfig['data']>({ ...defaultConfig.data, kind: 'moons', n: 200, noise: 0.15 });
  const [kind, setKind] = useState<ShiftKind>('rotate');
  const [seeds, setSeeds] = useState(8);
  const [amount, setAmount] = useState(0.5);
  const batch = useBatch<ShiftJob | SessionJob>();
  const [ran, setRan] = useState<{ cfg: LabConfig; kind: ShiftKind; seeds: number } | null>(null);
  const cls = useMemo(() => generate({ ...data, n: 40 }).task === 'classification', [data]);
  const kinds = SHIFTS.filter((s) => s.value !== 'none' && (cls || s.value !== 'prior'));
  const use = kinds.some((k) => k.value === kind) ? kind : 'translate';
  const make = (s: number): LabConfig => {
    const n = data.n + 200 + 800;
    return { ...defaultConfig, data: { ...data, n, valFrac: 200 / n, testFrac: 800 / n, shift: 'none', seed: data.seed + 1000 * s }, net: { ...defaultConfig.net, hidden: [16, 16] }, seed: s + 1, train: { ...defaultConfig.train, epochs: 200, seed: s + 1, optimizer: { ...defaultConfig.train.optimizer, lr: 0.01 } } };
  };
  const start = () => {
    setRan({ cfg: make(0), kind: use, seeds });
    void batch.run([{ kind: 'session', config: make(0), field: 80, domain: cls ? undefined : WIDE }, ...Array.from({ length: seeds }, (_, s) => ({ kind: 'shift' as const, config: make(s), shift: use, amounts: AMOUNTS }))]);
  };
  const R = ran;
  const model = batch.jobs[0]?.kind === 'session' ? (batch.results[0] as { field: Float32Array; fieldSize: number } | null) : null;
  const runs = batch.results.slice(1).filter((v): v is NonNullable<typeof v> => !!v) as unknown as { metric: number[]; confidence: number[]; ece: number[]; loss: number[]; valMetric: number }[];
  const band = (k: 'metric' | 'confidence' | 'loss') => meanBand(runs.map((r) => ({ x: AMOUNTS, y: r[k] })));
  const acc = band('metric');
  const conf = band('confidence');
  const loss = band('loss');
  const rCls = R ? generate({ ...R.cfg.data, n: 40 }).task === 'classification' : cls;
  const scene = useMemo(() => {
    if (!R) return null;
    const ds = generate({ ...R.cfg.data, shift: amount > 0 ? R.kind : 'none', shiftAmount: amount });
    const tr: PlotPoint[] = [], te: PlotPoint[] = [];
    let shown = 0;
    for (let i = 0; i < ds.n; i++) {
      const p = { x: ds.X[i * ds.d], y: ds.task === 'classification' ? ds.X[i * ds.d + 1] : ds.y[i], k: ds.task === 'classification' ? ds.y[i] : -1 };
      if (ds.split[i] === TRAIN) tr.push({ ...p, faded: true });
      else if (ds.split[i] === TEST && shown++ < 220) te.push({ ...p, hollow: true });
    }
    return { ds, tr, te };
  }, [R, amount]);
  const dom = { x0: -4, x1: 4, y0: -4, y1: 4 };
  const at = Math.round(amount * 10);
  const drop = acc.y.length ? acc.y[0] - acc.y[acc.y.length - 1] : 0;

  return (
    <Lab title="Generalization" lead="Train on one distribution, then test on a gradually different one. The network receives no hint that anything changed, and its confidence often fails to say so."
      controls={<>
        <Group title="Training data"><DataControls value={data} onChange={setData} maxPoints={600} /></Group>
        <Group title="Shift in the test data">
          <Select<ShiftKind> label="Kind" value={use} onChange={setKind} options={kinds} />
          <Slider label="Networks trained" value={seeds} min={3} max={24} int onChange={setSeeds} />
          <Button variant="primary" onClick={start} disabled={batch.running}>Train {plural(seeds, 'network')}</Button>
        </Group>
      </>}>
      {tabs}
      {batch.running && <Progress value={batch.progress} label={`${runs.length} of ${R?.seeds ?? seeds} networks scored`} onStop={batch.stop} />}
      {batch.error && <Note kind="bad">{batch.error}</Note>}
      {!R ? <Panel title="Ready to run"><p>This trains {seeds} networks on unshifted data. Each is then scored, unchanged, on test sets shifted by eleven increasing amounts.</p><p className="muted">Predict which falls faster as the data move: accuracy, or the network’s confidence.</p><div><Button variant="primary" onClick={start}>Train {plural(seeds, 'network')}</Button></div></Panel> : <>
        <Panel title="Same network, moving test data" w={6} note={`${SHIFTS.find((s) => s.value === R.kind)!.label}, amount ${amount.toFixed(1)}.`}>
          {scene && (rCls ? <FieldPlot domain={dom} field={model?.field} G={model?.fieldSize} K={scene.ds.classes} points={[...scene.tr, ...scene.te]} boundary label="Decision regions with training and shifted test points" />
            : <CurvePlot domain={WIDE} height={330} label="Fitted curve with training and shifted test points" curves={model ? [{ x: Float64Array.from({ length: model.fieldSize }, (_, i) => WIDE.x0 + (i / (model.fieldSize - 1)) * (WIDE.x1 - WIDE.x0)), y: model.field.subarray(0, model.fieldSize), name: 'Network', color: c.ink }] : []} points={[...scene.tr.map((p) => ({ x: p.x, y: p.y, faded: true })), ...scene.te.map((p) => ({ x: p.x, y: p.y, hollow: true }))]} />)}
          <Slider label="Amount of shift" value={amount} min={0} max={1} step={0.1} onChange={setAmount} />
          <p className="small muted row tight"><MarkerKey k={0} color={c.ink3} />training <MarkerKey k={0} color={c.ink} hollow />test</p>
        </Panel>
        <Panel title={rCls ? 'Accuracy and confidence' : 'Test error'} w={6} note="Mean over networks with a 95% interval.">
          {acc.x.length > 0 && (rCls
            ? <LineChart height={300} xLabel="Amount of shift" yLabel="Share" format={(v) => pct(v, 1)} refs={[{ axis: 'x', at: amount, label: 'shown' }]} onPick={(x) => setAmount(Math.round(x * 10) / 10)} series={[{ name: 'Accuracy', color: c.cat[4], ...acc, points: true }, { name: 'Average confidence', color: c.cat[1], ...conf, points: true }]} />
            : <LineChart height={300} xLabel="Amount of shift" yLabel="RMSE" refs={[{ axis: 'x', at: amount, label: 'shown' }]} onPick={(x) => setAmount(Math.round(x * 10) / 10)} series={[{ name: 'Test RMSE', color: c.cat[4], ...acc, points: true }]} />)}
          {rCls && acc.y.length > at && <p className="small">At this shift the networks are right {pct(acc.y[at], 0)} of the time and claim {pct(conf.y[at], 0)} confidence on average.</p>}
        </Panel>
        <Panel title="Test loss" w={6}>{loss.x.length > 0 && <LineChart height={220} logY xLabel="Amount of shift" yLabel="Loss" series={[{ name: 'Test loss', color: c.cat[4], ...loss, points: true }]} />}</Panel>
        <Panel title="Why validation did not warn you" w={6}>
          <p>The validation set came from the training distribution, so it measured {runs.length ? <b>{rCls ? pct(runs.reduce((s, r) => s + r.valMetric, 0) / runs.length, 1) : fmt(runs.reduce((s, r) => s + r.valMetric, 0) / runs.length)}</b> : '…'} however far the test data moved.</p>
          <p className="muted small">A held-out set certifies performance only on data that look like it. Noticing a shift needs a separate check, such as comparing input statistics over time or labelling a few new examples.</p>
        </Panel>
        <Evidence
          observed={runs.length < R.seeds ? <p className="muted">Finish training to see a summary.</p> : <ul>{rCls ? <><li>Accuracy {drop > 0.02 ? 'fell' : 'changed'} from {pct(acc.y[0], 1)} to {pct(acc.y[10], 1)} at the largest shift.</li><li>Confidence went from {pct(conf.y[0], 1)} to {pct(conf.y[10], 1)}. {conf.y[10] - acc.y[10] > 0.05 ? 'The networks became overconfident.' : 'It stayed close to accuracy here.'}</li></> : <li>Test RMSE went from {fmt(acc.y[0])} to {fmt(acc.y[10])}.</li>}</ul>}
          general={<ul><li>Nothing in ordinary training promises anything about a different distribution.</li><li>Shift does not always hurt. A change that stays inside well-separated regions can leave accuracy untouched.</li><li>Some shifts can be handled when you know their form, such as a change in class proportions.</li></ul>} />
      </>}
    </Lab>
  );
}
