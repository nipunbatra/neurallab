import { useMemo, useRef, useState } from 'react';
import { TRUTH, type DatasetKind } from '../../data/tabular';
import type { HistoryPoint } from '../../nn/session';
import { testLooks, usePlayground } from '../../store/playground';
import { LineChart } from '../../ui/charts';
import { Button, Check, Icon, Level, Note, Panel, Segmented, Tabs } from '../../ui/controls';
import { fmt, pct } from '../../ui/format';
import { CurvePlot, FieldPlot, MarkerKey, type PlotPoint } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { go } from '../../lib/router';

export function PredictionPanel() {
  const { info, snap, config, patch, testOpen } = usePlayground();
  const c = useColors();
  const [show, setShow] = useState({ train: true, val: true, test: false });
  const [hard, setHard] = useState(false);
  const [brush, setBrush] = useState(0);
  const [tool, setTool] = useState<'add' | 'relabel' | 'erase'>('add');
  const drag = useRef<number | null>(null);
  const ds = info?.dataset;
  const editable = config.data.kind === 'custom';
  const visible = useMemo(() => {
    if (!ds) return [];
    const on = [show.train, show.val, show.test && testOpen];
    return Array.from({ length: ds.n }, (_, i) => i).filter((i) => editable || on[ds.split[i]]);
  }, [ds, show, testOpen, editable]);
  const points = useMemo<PlotPoint[]>(() => {
    if (!ds || ds.task !== 'classification') return [];
    return visible.map((i) => ({ x: ds.X[i * ds.d], y: ds.d > 1 ? ds.X[i * ds.d + 1] : 0, k: ds.y[i], hollow: ds.split[i] !== 0, ring: ds.split[i] === 2 ? c.ink2 : undefined }));
  }, [ds, visible, c]);
  const xy = useMemo(() => (ds ? visible.map((i) => ({ x: ds.X[i * ds.d], y: ds.y[i], hollow: ds.split[i] !== 0, ring: ds.split[i] === 2 ? c.ink2 : undefined, color: c.ink2 })) : []), [ds, visible, c]);
  const curves = useMemo(() => {
    if (!info || info.task !== 'regression' || !snap) return [];
    const G = snap.fieldSize;
    const x = Float64Array.from({ length: G }, (_, i) => info.domain.x0 + (i / (G - 1)) * (info.domain.x1 - info.domain.x0));
    const y = snap.field.subarray(0, G);
    const sd = snap.field.length === 2 * G ? snap.field.subarray(G) : null;
    const truth = TRUTH[config.data.kind as DatasetKind];
    return [
      ...(truth ? [{ name: 'True function', x, y: x.map(truth), color: c.ink3, dash: true, gap: 0.6 }] : []),
      { name: sd ? 'Network, with one and two learned standard deviations' : 'Network', x, y, color: c.cat[1], bands: sd ? [{ half: sd.map((v) => 2 * v), opacity: 0.16 }, { half: sd, opacity: 0.2 }] : undefined, width: 2.6 },
    ];
  }, [info, snap, c, config.data.kind]);

  if (!info || !snap || !ds) return <Panel title="Prediction"><div style={{ aspectRatio: '1' }} /></Panel>;
  const name = (i: number) => ['training', 'validation', 'test'][ds.split[i]];

  const edit = (e: { type: 'down' | 'move' | 'up'; x: number; y: number; hit: number; alt: boolean }) => {
    const pts = config.data.points ?? [];
    const put = (p: typeof pts) => patch((k) => ({ ...k, data: { ...k.data, points: p, n: p.length } }));
    const clip = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));
    const D = info.domain;
    if (e.type === 'down') {
      if (e.hit >= 0) {
        if (tool === 'erase' || e.alt) { if (pts.length > 4) put(pts.filter((_, i) => i !== e.hit)); return; }
        if (tool === 'relabel') { put(pts.map((p, i) => (i === e.hit ? { ...p, y: brush } : p))); return; }
        drag.current = e.hit;
      } else if (tool === 'add') put([...pts, { x: [clip(e.x, D.x0, D.x1), clip(e.y, D.y0, D.y1)], y: brush }]);
    } else if (e.type === 'move' && drag.current !== null) {
      const i = drag.current;
      put(pts.map((p, k) => (k === i ? { ...p, x: [clip(e.x, D.x0, D.x1), clip(e.y, D.y0, D.y1)] } : p)));
    } else if (e.type === 'up') drag.current = null;
  };

  return (
    <Panel title="Prediction" actions={info.task === 'classification' && !editable ? <Check label="Hard classes" checked={hard} onChange={setHard} /> : undefined}>
      {editable && (
        <div className="row tight" style={{ marginBottom: 8 }}>
          <Segmented label="Tool" value={tool} onChange={setTool} options={[{ value: 'add', label: 'Add, move' }, { value: 'relabel', label: 'Relabel' }, { value: 'erase', label: 'Erase' }]} />
          <span className="row tight" role="radiogroup" aria-label="Class to draw">
            {[0, 1, 2, 3].map((k) => <button key={k} type="button" className="chip" role="radio" aria-checked={brush === k} aria-label={`Class ${'ABCD'[k]}`} onClick={() => setBrush(k)} style={brush === k ? { background: 'var(--sunk)', color: 'var(--ink)', outline: '2px solid var(--ink)' } : undefined}><MarkerKey k={k} color={c.cat[k]} /></button>)}
          </span>
        </div>
      )}
      {info.task === 'classification' ? (
        <FieldPlot
          domain={info.domain} field={snap.field} G={snap.fieldSize} K={info.classes} points={points} hard={hard} xName={ds.names[0]} yName={ds.names[1]}
          label={`Decision regions over ${ds.names[0]} and ${ds.names[1]}, training accuracy ${pct(snap.now.trainMetric)}`}
          onPointer={editable ? edit : undefined} tooltip={(q) => { const i = visible[q]; return <>{ds.classNames[ds.y[i]]}, {name(i)}{ds.flipped[i] ? ', label flipped' : ''}{ds.outlier[i] ? ', outlier' : ''}</>; }}
        />
      ) : <CurvePlot domain={info.domain} curves={curves} points={xy} label={`Regression fit, training RMSE ${fmt(snap.now.trainMetric)}`} xName={ds.names[0]} yName={ds.targetName} height={300} />}
      <div className="row between small" style={{ marginTop: 8 }}>
        {info.task === 'classification' && (
          <ul className="legend">{ds.classNames.map((n, k) => <li key={k}><MarkerKey k={k} color={c.cat[k % 6]} />{n}</li>)}</ul>
        )}
        {editable && <span className="muted">Hollow points are for validation, ringed ones for testing.</span>}
        {!editable && (
          <span className="row tight">
            <Check label="Training" checked={show.train} onChange={(train) => setShow({ ...show, train })} />
            <Check label="Validation (hollow)" checked={show.val} onChange={(val) => setShow({ ...show, val })} />
            {testOpen && <Check label="Test (ringed)" checked={show.test} onChange={(test) => setShow({ ...show, test })} />}
          </span>
        )}
      </div>
    </Panel>
  );
}

const series = (h: HistoryPoint[], k: keyof HistoryPoint) => ({ x: h.map((p) => p.epoch), y: h.map((p) => (p[k] as number | undefined) ?? NaN) });

export function CurvesPanel() {
  const { history, info, snap, testOpen, openTest, testOpenedAt, config } = usePlayground();
  const looks = usePlayground(testLooks);
  const c = useColors();
  const [tab, setTab] = useState<'loss' | 'metric' | 'grad' | 'lr'>('loss');
  const [log, setLog] = useState(false);
  if (!info || !snap) return <Panel title="Learning curves"><div style={{ height: 210 }} /></Panel>;
  const cls = info.task === 'classification';
  const metric = cls ? 'Accuracy' : 'RMSE';
  const lines = (a: keyof HistoryPoint, b: keyof HistoryPoint, t: keyof HistoryPoint) => [
    { name: 'Training', color: c.ink, ...series(history, a) },
    ...(config.data.valFrac > 0 ? [{ name: 'Validation', color: c.cat[2], ...series(history, b) }] : []),
    ...(testOpen ? [{ name: 'Test', color: c.cat[4], ...series(history, t) }] : []),
  ];
  return (
    <Panel title="Learning curves" actions={tab !== 'metric' || !cls ? <Check label="Log scale" checked={log} onChange={setLog} /> : undefined}>
      <Tabs label="Curve" value={tab} onChange={setTab} options={[{ value: 'loss', label: 'Loss' }, { value: 'metric', label: metric }, { value: 'grad', label: 'Gradient norm' }, { value: 'lr', label: 'Learning rate' }]} />
      {tab === 'loss' && <LineChart series={lines('train', 'val', 'test')} xLabel="Epoch" yLabel={cls ? 'Cross-entropy' : info.loss === 'gaussianNLL' ? 'Negative log-likelihood' : info.loss === 'huber' ? 'Huber loss' : 'Mean squared error'} logY={log} height={190} />}
      {tab === 'metric' && <LineChart series={lines('trainMetric', 'valMetric', 'testMetric')} xLabel="Epoch" yLabel={metric} logY={log && !cls} height={190} format={cls ? pct : undefined} yDomain={cls ? [0, 1.02] : undefined} refs={[{ axis: 'y', at: info.baseline, label: cls ? `always guess majority ${pct(info.baseline, 0)}` : `always guess the mean ${fmt(info.baseline)}` }]} />}
      {tab === 'grad' && <LineChart series={[{ name: 'Gradient norm before clipping', color: c.cat[2], ...series(history, 'gradNorm') }]} xLabel="Epoch" yLabel="Global L2 norm" title="Gradient norm of the last batch, before clipping" logY={log} height={190} />}
      {tab === 'lr' && <LineChart series={[{ name: 'Learning rate', color: c.ink, ...series(history, 'lr') }]} xLabel="Epoch" yLabel="Learning rate" title="Learning rate after the schedule" logY={log} height={190} />}
      <table className="data" style={{ marginTop: 10 }}>
        <thead><tr><th>Current weights</th><th className="n">Loss</th><th className="n">{metric}</th></tr></thead>
        <tbody>
          <tr><td>Training</td><td className="n">{fmt(snap.now.train, 4)}</td><td className="n">{cls ? pct(snap.now.trainMetric) : fmt(snap.now.trainMetric)}</td></tr>
          <tr><td>Validation</td><td className="n">{fmt(snap.now.val, 4)}</td><td className="n">{cls ? pct(snap.now.valMetric) : fmt(snap.now.valMetric)}</td></tr>
          <tr>
            <td>Test</td>
            {testOpen ? <><td className="n">{fmt(snap.now.test, 4)}</td><td className="n">{cls ? pct(snap.now.testMetric ?? NaN) : fmt(snap.now.testMetric)}</td></>
              : <td colSpan={2} className="n"><Button size="sm" icon="lock" disabled={config.data.testFrac === 0} onClick={openTest}>Open test set</Button></td>}
          </tr>
        </tbody>
      </table>
      <p className="small muted" style={{ marginTop: 6 }}>
        {testOpen ? `Test set opened at epoch ${testOpenedAt}. Choices made after that are no longer blind, and saved runs record it.${looks > 1 ? ` You have now scored ${looks} different models on this test set.` : ''}` : 'Tune with the validation set. Open the test set once, when you have finished choosing.'}
      </p>
      <Level from="advanced"><div style={{ marginTop: 8 }}><Button size="sm" onClick={() => go('evaluation')}>Full evaluation</Button></div></Level>
    </Panel>
  );
}

export function RunMessage() {
  const { snap, error } = usePlayground();
  const text = error ?? snap?.message;
  if (!text) return null;
  return <div style={{ marginBottom: '0.8rem' }}><Note kind={error || text.startsWith('Training diverged') ? 'bad' : 'good'}>{text}</Note></div>;
}
export { Icon };
