import { useEffect, useMemo, useRef, useState } from 'react';
import { METHODS, defaultsOf, errorOf, methodOf, type Detail, type Fitted, type MethodId, type Params, type SweepPoint, type TreeView } from '../../classical/catalog';
import { TRUTH, defaultData, taskOf, type DataConfig, type Dataset } from '../../data/tabular';
import type { ClassificationReport, RegressionReport } from '../../engine/metrics';
import type { Domain } from '../../nn/session';
import type { ClassicalRequest } from '../../workers/classical.worker';
import { Bars, Histogram, LineChart } from '../../ui/charts';
import { Button, Check, Group, Lab, Panel, Slider, Stats, Tabs } from '../../ui/controls';
import { DataControls } from '../../ui/dataset';
import { duration, fmt, pct } from '../../ui/format';
import { CurvePlot, FieldPlot, MarkerKey, contour, type Curve, type PlotPoint } from '../../ui/plots';
import { useColors, useLevel, type Colors } from '../../ui/theme';
import { histogram } from '../../engine/metrics';
import { Unsupervised } from './Unsupervised';

interface Reply { id: number; bench?: { dataset: Dataset; domain: Domain }; fitted?: Fitted; failed?: MethodId; curve?: SweepPoint[]; error?: string; done?: boolean }

/** One long-lived worker; the newest request always wins. */
function useClassical() {
  const w = useRef<Worker | null>(null);
  const seq = useRef(0);
  const sink = useRef<(r: Reply) => void>(() => undefined);
  useEffect(() => {
    const worker = new Worker(new URL('../../workers/classical.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e: MessageEvent<Reply>) => { if (e.data.id === seq.current) sink.current(e.data); };
    w.current = worker;
    return () => worker.terminate();
  }, []);
  return useMemo(() => (m: Omit<Extract<ClassicalRequest, { type: 'fit' }>, 'id'> | Omit<Extract<ClassicalRequest, { type: 'curve' }>, 'id'>, on: (r: Reply) => void) => {
    sink.current = on;
    w.current?.postMessage({ ...m, id: ++seq.current });
  }, []);
}

type Bench = { dataset: Dataset; domain: Domain };
const START: MethodId[] = ['logistic', 'knn', 'nb', 'tree', 'forest', 'svmRbf', 'gp', 'mlp', 'linear', 'poly', 'kernel'];

type View = 'supervised' | 'unsupervised';

export default function Classical() {
  const [data, setData] = useState<DataConfig>({ ...defaultData, n: 300, noise: 0.35 });
  const [tab, setTab] = useState<View>('supervised');
  return tab === 'supervised' ? <Supervised data={data} setData={setData} tabs={<Tabs<View> label="Kind of learning" value={tab} onChange={setTab} options={TABS} />} />
    : <Unsupervised tabs={<Tabs<View> label="Kind of learning" value={tab} onChange={setTab} options={TABS} />} />;
}
const TABS: { value: View; label: string }[] = [{ value: 'supervised', label: 'Compare classifiers and regressors' }, { value: 'unsupervised', label: 'Clusters and components' }];

function Supervised({ data, setData, tabs }: { data: DataConfig; setData(d: DataConfig): void; tabs: React.ReactNode }) {
  const c = useColors();
  const task = taskOf(data);
  const cls = task === 'classification';
  const [on, setOn] = useState<Set<MethodId>>(new Set(START));
  const [params, setParams] = useState<Partial<Record<MethodId, Params>>>({});
  const [pick, setPick] = useState<MethodId>('svmRbf');
  const [bench, setBench] = useState<Bench | null>(null);
  const [fits, setFits] = useState<Partial<Record<MethodId, Fitted | { error: string }>>>({});
  const [test, setTest] = useState(false);
  const ask = useClassical();
  const methods = METHODS.filter((m) => m.tasks.includes(task));
  const shown = methods.filter((m) => on.has(m.id));
  const chosen = methods.find((m) => m.id === pick) ?? shown[0] ?? methods[0];
  const key = JSON.stringify([data, shown.map((m) => [m.id, params[m.id]]), test]);

  useEffect(() => {
    const t = setTimeout(() => ask({ type: 'fit', data, G: 48, test, items: shown.map((m) => ({ method: m.id, params: params[m.id] ?? defaultsOf(m) })) }, (r) => {
      if (r.bench) { setBench(r.bench); setFits((f) => Object.fromEntries(Object.entries(f).filter(([k]) => on.has(k as MethodId)))); }
      if (r.fitted) setFits((f) => ({ ...f, [r.fitted!.id]: r.fitted! }));
      if (r.failed) setFits((f) => ({ ...f, [r.failed!]: { error: r.error! } }));
    }), 60);
    return () => clearTimeout(t);
  }, [key]);

  const points = useBenchPoints(bench);
  const ranked = shown.map((m) => ({ m, f: fits[m.id] })).filter((r): r is { m: typeof r.m; f: Fitted } => !!r.f && !('error' in r.f && !('field' in r.f)));
  return (
    <Lab
      title="Classical methods"
      lead="Every method below is fitted to the same training points and judged on the same validation points. Watch the shape of each answer, not only its score."
      controls={<>
        <Group title="Data"><DataControls value={data} onChange={(d) => { setTest(false); setData(d); }} /></Group>
        <Group title="Methods">
          <div className="stack tight">{methods.map((m) => <Check key={m.id} label={m.label} checked={on.has(m.id)} onChange={(v) => setOn((s) => { const n = new Set(s); if (v) n.add(m.id); else n.delete(m.id); return n; })} />)}</div>
        </Group>
      </>}
    >
      <div>{tabs}</div>
      <Panel title={cls ? 'Decision regions' : 'Fitted functions'} note={cls ? 'Colour strength is the model’s confidence, or its score where it has no probabilities. The dark line is where it changes its mind.' : 'The dotted line is the function that generated the data. Shaded bands are two predictive standard deviations, where a model provides them.'}
        actions={bench && cls ? <ul className="legend">{bench.dataset.classNames.map((n, k) => <li key={k}><MarkerKey k={k} color={c.cat[k % 6]} />{n}</li>)}</ul> : undefined}>
        <div className="method-grid">
          {shown.map((m) => {
            const f = fits[m.id];
            const ok = f && 'field' in f ? f : null;
            return (
              <button key={m.id} type="button" className="method-card" aria-pressed={chosen.id === m.id} onClick={() => { setPick(m.id); document.getElementById('method-detail')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); }}>
                <span className="method-head"><b>{m.label}</b><span>{ok ? (cls ? pct((ok.val as ClassificationReport).accuracy) : `RMSE ${fmt((ok.val as RegressionReport).rmse)}`) : ''}</span></span>
                {bench && ok ? <Fit f={ok} bench={bench} points={points} data={data} small /> : <span className="method-wait">{f && 'error' in f ? f.error : 'Fitting'}</span>}
                <span className="small muted">{m.idea}</span>
              </button>
            );
          })}
        </div>
        {shown.length === 0 && <p className="muted">Tick at least one method in the controls.</p>}
      </Panel>
      <Panel title="Scores on identical splits" actions={test ? <span className="small muted">Test set open</span> : <Button size="sm" icon="lock" onClick={() => setTest(true)}>Open test set</Button>}>
        <ScoreTable rows={ranked} cls={cls} test={test} onPick={setPick} picked={chosen.id} />
      </Panel>
      {bench && <MethodDetail key={`${chosen.id}${task}`} id={chosen.id} data={data} bench={bench} points={points} params={params[chosen.id] ?? defaultsOf(chosen)} setParams={(p) => setParams((q) => ({ ...q, [chosen.id]: p }))} />}
    </Lab>
  );
}

function useBenchPoints(bench: Bench | null) {
  const c = useColors();
  return useMemo(() => {
    if (!bench) return { cls: [] as PlotPoint[], reg: [] as { x: number; y: number; hollow: boolean; color: string }[], idx: [] as number[] };
    const ds = bench.dataset;
    const idx = Array.from({ length: ds.n }, (_, i) => i).filter((i) => ds.split[i] !== 2);
    return {
      idx,
      cls: ds.task === 'classification' ? idx.map((i) => ({ x: ds.X[i * ds.d], y: ds.d > 1 ? ds.X[i * ds.d + 1] : 0, k: ds.y[i], hollow: ds.split[i] === 1 })) : [],
      reg: ds.task === 'regression' ? idx.map((i) => ({ x: ds.X[i * ds.d], y: ds.y[i], hollow: ds.split[i] === 1, color: c.ink3 })) : [],
    };
  }, [bench, c]);
}

function Fit({ f, bench, points, data, small, overlay, overlayKey, field, tooltip, onHover }: {
  f: Fitted; bench: Bench; points: ReturnType<typeof useBenchPoints>; data: DataConfig; small?: boolean; field?: Float32Array;
  overlay?(ctx: CanvasRenderingContext2D, sx: (v: number) => number, sy: (v: number) => number, c: Colors): void; overlayKey?: unknown; tooltip?(i: number): React.ReactNode; onHover?(i: number): void;
}) {
  const c = useColors();
  const ds = bench.dataset;
  const curves = useMemo<Curve[]>(() => {
    if (ds.task !== 'regression') return [];
    const x = Float64Array.from({ length: f.G }, (_, i) => bench.domain.x0 + (i / (f.G - 1)) * (bench.domain.x1 - bench.domain.x0));
    const truth = TRUTH[data.kind];
    return [
      ...(truth ? [{ name: 'True function', x, y: x.map(truth), color: c.ink3, dash: true, gap: 0.6 }] : []),
      { name: methodOf(f.id).label, x, y: field ?? f.field, color: c.cat[1], width: small ? 2 : 2.6, bands: f.sd ? [{ half: f.sd.map((v) => 2 * v), opacity: 0.18 }, ...(f.epistemic && !small ? [{ half: f.epistemic.map((v) => 2 * v), opacity: 0.3 }] : [])] : undefined },
    ];
  }, [f, field, ds, bench, c, data.kind]);
  if (ds.task === 'regression') return <CurvePlot domain={bench.domain} curves={curves} points={points.reg} label={`${methodOf(f.id).label} fit`} height={small ? 170 : 320} legend={!small} xName={small ? undefined : ds.names[0]} yName={small ? undefined : ds.targetName} overlay={overlay} overlayKey={overlayKey} />;
  return (
    <FieldPlot domain={bench.domain} field={field ?? f.field} G={f.G} K={ds.classes} points={points.cls} axes={!small} radius={small ? 1.9 : undefined} label={`${methodOf(f.id).label} decision regions`} xName={ds.names[0]} yName={ds.names[1]}
      overlay={overlay} overlayKey={overlayKey} tooltip={tooltip} onPointer={onHover ? (e) => { if (e.type === 'move') onHover(e.hit); } : undefined} cursor="default" />
  );
}

function ScoreTable({ rows, cls, test, onPick, picked }: { rows: { m: { id: MethodId; label: string }; f: Fitted }[]; cls: boolean; test: boolean; onPick(id: MethodId): void; picked: MethodId }) {
  const sorted = [...rows].sort((a, b) => errorOf(a.f.val) - errorOf(b.f.val));
  const best = sorted.length ? errorOf(sorted[0].f.val) : 0;
  const v = (r: ClassificationReport | RegressionReport | undefined) => (!r ? '–' : 'accuracy' in r ? pct(r.accuracy) : fmt(r.rmse));
  return (
    <>
      <div className="scroll-x">
        <table className="data">
          <thead><tr><th>Method</th><th className="n">Training {cls ? 'accuracy' : 'RMSE'}</th><th className="n">Validation</th>{test && <th className="n">Test</th>}<th className="n">{cls ? 'Log loss' : 'MAE'}</th><th className="n">Fit time</th><th>Size</th><th className="hide-sm">Assumes</th></tr></thead>
          <tbody>{sorted.map(({ m, f }) => (
            <tr key={m.id} aria-selected={m.id === picked}>
              <td><button type="button" className="linkish" style={{ whiteSpace: 'nowrap' }} onClick={() => onPick(m.id)}>{m.label}</button></td>
              <td className="n">{v(f.train)}</td><td className="n" style={{ fontWeight: errorOf(f.val) === best ? 700 : undefined }}>{v(f.val)}</td>{test && <td className="n">{v(f.test)}</td>}
              <td className="n">{'nll' in f.val && 'accuracy' in f.val ? (f.probabilistic ? fmt(f.val.nll) : '–') : fmt((f.val as RegressionReport).mae)}</td>
              <td className="n">{f.fitMs < 0.1 ? '<0.1 ms' : f.fitMs < 10 ? `${f.fitMs.toFixed(1)} ms` : duration(f.fitMs)}</td><td className="small">{f.complexity}</td><td className="small muted hide-sm">{methodOf(m.id).assumes}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p className="small muted" style={{ marginTop: 8 }}>
        {cls ? 'Log loss is shown only for methods that model probabilities. ' : ''}Differences of a few points on a validation set this small are often luck. Change the data seed to see how the order moves.
      </p>
    </>
  );
}

function MethodDetail({ id, data, bench, points, params, setParams }: { id: MethodId; data: DataConfig; bench: Bench; points: ReturnType<typeof useBenchPoints>; params: Params; setParams(p: Params): void }) {
  const m = methodOf(id);
  const c = useColors();
  const ask = useClassical();
  const askCurve = useClassical();
  const research = useLevel('research');
  const [f, setF] = useState<Fitted | null>(null);
  const [curve, setCurve] = useState<SweepPoint[] | null>(null);
  const [member, setMember] = useState(-1);
  const [near, setNear] = useState(-1);
  const sweep = m.hypers.find((h) => h.sweep);
  const cls = bench.dataset.task === 'classification';
  const rest = JSON.stringify([data, { ...params, [sweep?.key ?? '']: 0 }]);

  useEffect(() => {
    const t = setTimeout(() => ask({ type: 'fit', data, G: 88, detail: true, items: [{ method: id, params }] }, (r) => { if (r.fitted) setF(r.fitted); }), 40);
    return () => clearTimeout(t);
  }, [JSON.stringify([data, params])]);
  useEffect(() => {
    if (!sweep) return;
    setCurve(null);
    const t = setTimeout(() => askCurve({ type: 'curve', data, method: id, params, key: sweep.key, repeats: id === 'mlp' ? 3 : 8 }, (r) => { if (r.curve) setCurve(r.curve); }), 350);
    return () => clearTimeout(t);
  }, [rest]);

  const d = f?.detail ?? {};
  const field = member >= 0 && d.members?.[member] ? d.members[member] : undefined;
  const ringed = useMemo(() => {
    const s = new Set(d.support ?? []);
    if (!s.size) return points;
    return { ...points, cls: points.cls.map((p, q) => (s.has(points.idx[q]) ? { ...p, ring: c.ink } : { ...p, faded: true })) };
  }, [points, d.support, c]);
  const nearest = id === 'knn' && cls && near >= 0 ? kNearestIn(bench, points.idx[near], params.k) : null;

  return (
    <>
      <Panel id="method-detail" title={m.label} w={7} note={`${m.idea} ${m.assumes}`}>
        {!f ? <p className="muted">Fitting.</p> : (
          <div className="stack">
            <Fit f={f} bench={bench} points={ringed} data={data} field={field} overlayKey={[d, c, nearest]} onHover={id === 'knn' ? setNear : undefined}
              tooltip={(q) => { const i = points.idx[q]; return <>{bench.dataset.classNames[bench.dataset.y[i]]}, {bench.dataset.split[i] ? 'validation' : 'training'}{d.support?.includes(i) ? ', support vector' : ''}</>; }}
              overlay={(ctx, sx, sy, k) => { drawDetail(ctx, sx, sy, k, d, f, bench); if (nearest) drawNeighbours(ctx, sx, sy, k, bench, points.idx[near], nearest); }} />
            {id === 'knn' && cls && <p className="small muted">Point at any example to see the neighbours that vote on it.</p>}
            {d.support && <p className="small muted">Ringed points are the support vectors. Remove every other point and the boundary stays put.{d.margin ? ' Thin lines mark the margin, where the decision value is −1 and 1.' : ''}</p>}
            {d.gaussians && <p className="small muted">Ellipses contain about 39% and 86% of each Gaussian (one and two standard deviations).</p>}
            {d.latentSd && <p className="small muted">Thin contours show the standard deviation of the hidden function. It rises away from the data, and predictions fade towards 50%.</p>}
            {d.members && (
              <div className="row tight"><span className="small muted">Show</span>
                <Button size="sm" pressed={member < 0} onClick={() => setMember(-1)}>The whole forest</Button>
                {d.members.map((_, i) => <Button key={i} size="sm" pressed={member === i} onClick={() => setMember(i)}>Tree {i + 1}</Button>)}
              </div>
            )}
          </div>
        )}
      </Panel>
      <Panel title="Settings and complexity" w={5}>
        <div className="stack">
          {m.hypers.filter((h) => !(cls && h.key === 'noise')).map((h) => <Slider key={h.key} label={h.label} value={params[h.key]} min={h.min} max={h.max} log={h.log} int={h.int} step={h.step} hint={h.hint} onChange={(v) => setParams({ ...params, [h.key]: v })} />)}
          {m.hypers.length === 0 && <p className="muted small">This method has nothing to tune. Its shape is fixed in advance.</p>}
          {f && <Stats items={[{ label: cls ? 'Training accuracy' : 'Training RMSE', value: cls ? pct(1 - errorOf(f.train)) : fmt(errorOf(f.train)) }, { label: cls ? 'Validation accuracy' : 'Validation RMSE', value: cls ? pct(1 - errorOf(f.val)) : fmt(errorOf(f.val)) }, { label: 'Size', value: <span style={{ fontSize: '0.95rem' }}>{f.complexity}</span> }]} />}
          {sweep && (
            <div>
              <h3>{cls ? 'Error rate' : 'RMSE'} against {sweep.label.toLowerCase()}</h3>
              {curve ? (
                <LineChart height={190} xLabel={sweep.label} yLabel={cls ? 'Error rate' : 'RMSE'} logX={sweep.log} onPick={(v) => setParams({ ...params, [sweep.key]: v })} refs={[{ axis: 'x', at: params[sweep.key], label: 'now' }]}
                  series={[{ name: 'Training', color: c.ink, x: curve.map((p) => p.value), y: curve.map((p) => p.train), band: curve.map((p) => p.trainCi), points: true }, { name: 'Validation', color: c.cat[2], x: curve.map((p) => p.value), y: curve.map((p) => p.val), band: curve.map((p) => p.valCi), points: true }]} />
              ) : <p className="small muted" style={{ height: 190 }}>Refitting on {id === 'mlp' ? 3 : 8} fresh samples of this dataset.</p>}
              <p className="small muted">Mean and 95% confidence band over {id === 'mlp' ? 3 : 8} {data.kind === 'csv' || data.kind === 'custom' ? 're-splits of your data' : 'fresh datasets'}. Click the chart to use a value.</p>
            </div>
          )}
          {d.weights && <div><h3>Coefficients on standardized inputs</h3><Bars signed items={d.weights.map((w) => ({ key: w.name, label: w.name, value: w.value, color: w.value < 0 ? c.cat[0] : c.cat[1] }))} /></div>}
          {d.importance && d.importance.length > 1 && <div><h3>Share of the impurity decrease per input</h3><Bars items={d.importance.map((w) => ({ key: w.name, label: w.name, value: w.value }))} format={(v) => pct(v, 0)} max={1} /></div>}
          {d.projection && bench.dataset.classes <= 6 && <Projection d={d} names={bench.dataset.classNames} />}
          {research && f && <p className="small muted">Fitted in {f.fitMs.toFixed(2)} ms, predicted the validation set in {f.predictMs.toFixed(2)} ms, on one CPU thread in a worker.</p>}
        </div>
      </Panel>
      {d.tree && <Panel title="The questions this tree asks" note="Left branches answer yes. Bars show the mix of training labels that reaches each box."><div className="scroll-x"><TreeDiagram t={d.tree} cls={cls} /></div></Panel>}
    </>
  );
}

function kNearestIn(b: Bench, i: number, k: number): number[] {
  const ds = b.dataset;
  const tr = Array.from({ length: ds.n }, (_, j) => j).filter((j) => ds.split[j] === 0);
  // Same metric as the classifier: distances after standardizing with training statistics.
  const s = Array.from({ length: ds.d }, (_, a) => { const v = tr.map((j) => ds.X[j * ds.d + a]); const m = v.reduce((x, y) => x + y, 0) / v.length; return Math.sqrt(v.reduce((x, y) => x + (y - m) ** 2, 0) / v.length) || 1; });
  const dist = (j: number) => { let t = 0; for (let a = 0; a < ds.d; a++) t += ((ds.X[j * ds.d + a] - ds.X[i * ds.d + a]) / s[a]) ** 2; return t; };
  return tr.map((j) => [dist(j), j]).sort((a, b2) => a[0] - b2[0]).slice(0, k).map((q) => q[1]);
}

function drawNeighbours(ctx: CanvasRenderingContext2D, sx: (v: number) => number, sy: (v: number) => number, c: Colors, b: Bench, i: number, near: number[]) {
  const { X, d } = b.dataset;
  ctx.strokeStyle = c.ink;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (const j of near) { ctx.moveTo(sx(X[i * d]), sy(X[i * d + 1])); ctx.lineTo(sx(X[j * d]), sy(X[j * d + 1])); }
  ctx.stroke();
}

function drawDetail(ctx: CanvasRenderingContext2D, sx: (v: number) => number, sy: (v: number) => number, c: Colors, d: Detail, f: Fitted, b: Bench) {
  const { domain: D } = b;
  const G = f.G;
  const trace = (z: Float32Array, level: number) => {
    const s = contour((r, q) => z[r * G + q], G, G, level);
    const X = (u: number) => sx(D.x0 + ((u + 0.5) / G) * (D.x1 - D.x0));
    const Y = (u: number) => sy(D.y1 - ((u + 0.5) / G) * (D.y1 - D.y0));
    for (let i = 0; i < s.length; i += 4) { ctx.moveTo(X(s[i]), Y(s[i + 1])); ctx.lineTo(X(s[i + 2]), Y(s[i + 3])); }
  };
  ctx.strokeStyle = c.ink;
  if (d.margin) { ctx.beginPath(); trace(d.margin, 1); trace(d.margin, -1); ctx.lineWidth = 1; ctx.stroke(); }
  if (d.latentSd) {
    const hi = Math.max(...d.latentSd);
    const lo = Math.min(...d.latentSd);
    ctx.beginPath();
    for (const q of [0.25, 0.5, 0.75]) trace(d.latentSd, lo + q * (hi - lo));
    ctx.lineWidth = 1; ctx.strokeStyle = c.ink2; ctx.stroke();
  }
  for (const s of d.splits ?? []) {
    ctx.beginPath();
    if (s.axis === 0) { ctx.moveTo(sx(s.at), sy(s.lo)); ctx.lineTo(sx(s.at), sy(s.hi)); } else { ctx.moveTo(sx(s.lo), sy(s.at)); ctx.lineTo(sx(s.hi), sy(s.at)); }
    ctx.lineWidth = Math.max(0.8, 3.2 - s.depth * 0.6);
    ctx.strokeStyle = c.ink2;
    ctx.stroke();
  }
  if (d.axis) {
    ctx.beginPath();
    ctx.moveTo(sx(d.axis.x - 20 * d.axis.dx), sy(d.axis.y - 20 * d.axis.dy));
    ctx.lineTo(sx(d.axis.x + 20 * d.axis.dx), sy(d.axis.y + 20 * d.axis.dy));
    ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.setLineDash([2, 5]); ctx.lineCap = 'round'; ctx.stroke(); ctx.setLineDash([]);
  }
  for (const g of d.gaussians ?? []) ellipse(ctx, sx, sy, g, c.cat[g.k % 6], c);
}

export function ellipse(ctx: CanvasRenderingContext2D, sx: (v: number) => number, sy: (v: number) => number, g: { x: number; y: number; cov: [number, number, number]; w?: number }, color: string, c: Colors) {
  const [a, b, d] = g.cov;
  const t = (a + d) / 2;
  const q = Math.sqrt(((a - d) / 2) ** 2 + b * b);
  const l1 = Math.sqrt(Math.max(t + q, 0));
  const l2 = Math.sqrt(Math.max(t - q, 0));
  const th = 0.5 * Math.atan2(2 * b, a - d);
  for (const r of [1, 2]) {
    ctx.beginPath();
    for (let i = 0; i <= 64; i++) {
      const u = (i / 64) * 2 * Math.PI;
      const ex = r * l1 * Math.cos(u);
      const ey = r * l2 * Math.sin(u);
      ctx.lineTo(sx(g.x + ex * Math.cos(th) - ey * Math.sin(th)), sy(g.y + ex * Math.sin(th) + ey * Math.cos(th)));
    }
    ctx.strokeStyle = c.panel; ctx.lineWidth = 4; ctx.globalAlpha = 0.75; ctx.stroke();
    ctx.globalAlpha = 1; ctx.strokeStyle = color; ctx.lineWidth = r === 1 ? 2.4 : 1.6; ctx.stroke();
  }
}

function Projection({ d, names }: { d: Detail; names: string[] }) {
  const c = useColors();
  const { v, y } = d.projection!;
  const lo = Math.min(...v);
  const hi = Math.max(...v);
  return (
    <div className="stack tight">
      <h3>Training points along the discriminant direction</h3>
      {names.map((n, k) => <Histogram key={k} {...histogram(Array.from(v).filter((_, i) => y[i] === k), 28, lo, hi)} label={n} color={c.cat[k % 6]} height={52} />)}
    </div>
  );
}

function TreeDiagram({ t, cls }: { t: TreeView; cls: boolean }) {
  const c = useColors();
  const nodes: { t: TreeView; x: number; y: number; p?: [number, number] }[] = [];
  let leaf = 0;
  const W = 104;
  const place = (n: TreeView, y: number): number => {
    let x: number;
    if (n.left && n.right) {
      const a = place(n.left, y + 1);
      const b = place(n.right, y + 1);
      x = (a + b) / 2;
      nodes.filter((q) => q.t === n.left || q.t === n.right).forEach((q) => { q.p = [x, y]; });
    } else x = leaf++ * W + W / 2;
    nodes.push({ t: n, x, y });
    return x;
  };
  place(t, 0);
  const H = (Math.max(...nodes.map((n) => n.y)) + 1) * 72;
  const cy = (y: number) => y * 72 + 4;
  return (
    <svg width={Math.max(leaf * W, 200)} height={H} role="img" aria-label="Decision tree diagram" className="chart">
      {nodes.map((n, i) => n.p && <path key={`e${i}`} d={`M${n.p[0]} ${cy(n.p[1]) + 44}C${n.p[0]} ${cy(n.y) - 8} ${n.x} ${cy(n.y) - 18} ${n.x} ${cy(n.y)}`} fill="none" stroke={c.lineStrong} strokeWidth={Math.max(1, Math.min(9, Math.sqrt(n.t.n) / 1.8))} />)}
      {nodes.map((n, i) => (
        <g key={i} transform={`translate(${n.x - 48} ${cy(n.y)})`}>
          <rect width={96} height={44} rx={5} fill={c.panel} stroke={c.lineStrong} />
          <text x={48} y={16} textAnchor="middle" style={{ fill: c.ink, fontWeight: 600 }}>{n.t.label || (cls ? '' : fmt(n.t.value[0]))}</text>
          <text x={48} y={n.t.label ? 41 : 20} textAnchor="middle" style={{ fontSize: 10.5 }}>{n.t.label ? '' : cls ? `${n.t.n} points` : ''}</text>
          {cls ? n.t.value.map((v, k) => { const off = n.t.value.slice(0, k).reduce((a, b) => a + b, 0); return <rect key={k} x={8 + 80 * off} y={26} width={80 * v} height={8} fill={c.cat[k % 6]} />; }) : <text x={48} y={34} textAnchor="middle">{n.t.label ? `mean ${fmt(n.t.value[0], 2)}` : `${n.t.n} points`}</text>}
        </g>
      ))}
    </svg>
  );
}
