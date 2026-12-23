import { useEffect, useMemo, useRef, useState } from 'react';
import { calibration, histogram, prCurve, rocCurve } from '../../engine/metrics';
import { atThreshold, intervalCoverage, outcomes, regions, riskCoverage, subgroups } from '../../eval/analysis';
import { defaultConfig, domainOf, inputDomain, type SplitReport } from '../../nn/session';
import { architecture, datasetLabel, testLooks, usePlayground } from '../../store/playground';
import { Histogram, LineChart } from '../../ui/charts';
import { Button, Group, Lab, Level, Note, Panel, RunBar, Segmented, Select, Slider } from '../../ui/controls';
import { fmt, int, pct, plural } from '../../ui/format';
import { CurvePlot, FieldPlot, Heatmap, ScaleKey, type PlotPoint } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { go } from '../../lib/router';

const SPLITS = ['Training', 'Validation', 'Test'];

export default function Evaluation() {
  const { info, snap, config, running, start, toggle, report, testOpen, openTest, engine, error, send, configure } = usePlayground();
  const looks = usePlayground(testLooks);
  const c = useColors();
  const [split, setSplit] = useState<0 | 1 | 2>(1);
  const [reps, setReps] = useState<(SplitReport | null)[]>([null, null, null]);
  const [threshold, setThreshold] = useState(0.5);
  const [cell, setCell] = useState<[number, number] | null>(null);
  const [by, setBy] = useState('class');
  const [picked, setPicked] = useState<number | null>(null);
  const [positive, setPositive] = useState(1);
  useEffect(() => { start(); }, []);
  const epoch = snap?.epoch ?? 0;
  const busy = useRef(false);
  const behind = useRef(false);
  const [again, setAgain] = useState(0);
  // While training runs, refresh as fast as the worker answers. A snapshot that arrives meanwhile is caught up with afterwards.
  useEffect(() => {
    if (!info || !snap) { setReps([null, null, null]); return; }
    if (busy.current) { behind.current = true; return; }
    busy.current = true;
    void Promise.all([report(0), report(1), testOpen ? report(2) : Promise.resolve(null)]).then((r) => {
      setReps(r.map((q) => q ?? null));
      busy.current = false;
      if (behind.current) { behind.current = false; setAgain((n) => n + 1); }
    });
  }, [info, snap, testOpen, again]);
  useEffect(() => { if (split === 2 && !testOpen) setSplit(1); }, [testOpen]);
  useEffect(() => { setCell(null); setPicked(null); setBy(info?.task === 'classification' ? 'class' : 'x0'); }, [info]);

  const r = reps[split];
  const cls = info?.task === 'classification';
  const K = info?.classes ?? 0;
  const ds = info?.dataset;
  const o = useMemo(() => (r && (cls ? !!r.P : !!r.pred) && r.idx.length ? outcomes(r, K, threshold) : []), [r, cls, K, threshold]);
  // Confidence in the likelier class, for the panels that ask how well probabilities rank and calibrate.
  const likelier = useMemo(() => (r?.P && r.idx.length ? outcomes(r, K) : []), [r, K]);
  const ready = !!info && !!r && !!ds && o.length > 0 && (!cls || !!r.classification) && r.idx[r.idx.length - 1] < ds.n;
  const seal = !testOpen;

  return (
    <Lab title="Evaluation" lead="One number hides a lot. Take the network from the playground apart by class, by region, by confidence and by example, and keep the test set sealed until you have finished choosing."
      controls={<>
        <Group title="Model under test">
          {info && <table className="data"><tbody><tr><td>Data</td><td>{datasetLabel(config)}</td></tr><tr><td>Network</td><td>{architecture(info.graph)}</td></tr><tr><td>Loss</td><td>{fmt(snap?.now.val)} on validation</td></tr></tbody></table>}
          <div className="row tight"><Button size="sm" onClick={() => go('playground')}>Edit in the playground</Button><Button size="sm" onClick={() => configure({ ...defaultConfig, data: { ...defaultConfig.data, kind: 'imbalance', n: 800, noise: 0.35, labelNoise: 0.04, balance: 0.85 }, net: { ...defaultConfig.net, hidden: [12, 8] } }, { play: true })}>Try a harder problem</Button></div>
        </Group>
        <Group title="Split">
          <Segmented<0 | 1 | 2> label="Split" fill value={split} onChange={(v) => { if (v === 2 && seal) return; setSplit(v); setCell(null); setPicked(null); }} options={[{ value: 0, label: 'Training' }, { value: 1, label: 'Validation' }, { value: 2, label: 'Test' }]} />
          {seal ? <>
            <p className="small muted">The test set is sealed. Nothing here computes its scores, so it cannot steer your choices.</p>
            <Button size="sm" icon="lock" disabled={config.data.testFrac === 0} onClick={() => { openTest(); setTimeout(() => setSplit(2)); }}>Open the test set</Button>
          </> : <p className="small muted">{looks > 1 ? <>You have scored <b>{looks} different models</b> on this test set. Picking the best of them makes its score too optimistic.</> : 'Opened. If you change the model because of what you see here, this set stops being a fair judge.'}</p>}
        </Group>
        {ready && cls && K === 2 && <Group title="Decision threshold">
          <Slider label={`Predict ${ds.classNames[1]} at or above`} name="Threshold" value={threshold} min={0.01} max={0.99} step={0.01} onChange={setThreshold} />
          {split !== 1 && <p className="small muted">Choose the threshold on validation data, then read the result here.</p>}
        </Group>}
      </>}>
      <RunBar running={running} disabled={!info} onToggle={toggle} onReset={() => configure(config, { clear: false })} onStep={() => send({ type: 'stepEpoch' })} stepLabel="Train one epoch" engine={engine}
        stats={[{ label: 'Epoch', value: int(epoch) }, { label: 'Judged on', value: `${SPLITS[split]}, ${r ? int(r.idx.length) : 0}` }]} />
      {error && <Note kind="bad">{error}</Note>}
      {epoch === 0 && <Note>This network has not been trained yet, so these are the scores of random weights. Press Train.</Note>}
      {!ready ? <Panel><p className="muted">{r && r.idx.length === 0 ? 'This split has no examples. Raise its share in the playground’s data settings.' : info || !error ? 'Scoring the model…' : 'Correct the settings in the playground to see scores.'}</p></Panel>
        : cls ? classification() : regression()}
    </Lab>
  );

  function splitTable(rows: { name: string; get(q: SplitReport): number; f(v: number): string }[]) {
    return (
      <div className="scroll-x"><table className="data">
        <thead><tr><th>Score</th>{SPLITS.map((s, i) => <th key={s} className="n" aria-current={i === split}>{s}</th>)}</tr></thead>
        <tbody>{rows.map((q) => <tr key={q.name}><td>{q.name}</td>{reps.map((x, i) => <td key={i} className="n" style={i === split ? { fontWeight: 650 } : undefined}>{i === 2 && seal ? <span className="muted">sealed</span> : x && x.idx.length && (cls ? x.classification : x.regression) ? q.f(q.get(x)) : '–'}</td>)}</tr>)}</tbody>
      </table></div>
    );
  }

  function breakdown() {
    const names = [...(cls ? [{ value: 'class', label: 'True class' }, { value: 'confidence', label: 'Model confidence' }] : []), ...(ds!.outlier.some(Boolean) || ds!.flipped.some(Boolean) ? [{ value: 'origin', label: 'Clean, outlier or flipped' }] : []), ...ds!.names.slice(0, 12).map((n, j) => ({ value: `x${j}`, label: `Value of ${n}` }))];
    const groups = subgroups(ds!, o, names.some((n) => n.value === by) ? by : names[0].value);
    const overall = o.reduce((s, q) => s + q.err, 0) / o.length;
    const max = Math.max(...groups.map((g) => g.hi), overall) * 1.05 || 1;
    return (
      <Panel title={cls ? 'Error by subgroup' : 'Absolute error by subgroup'} w={6} actions={<Select label="Group by" hideLabel value={names.some((n) => n.value === by) ? by : names[0].value} onChange={setBy} options={names} />} note={`Overall ${cls ? pct(overall) : fmt(overall)}${cls && K === 2 ? ` at threshold ${threshold.toFixed(2)}` : ''}. Lines are 95% intervals, wide where a group is small.`}>
        <div className="sub-rows">
          {groups.map((g) => (
            <div key={g.name} className="sub-row">
              <span>{g.name} <span className="muted small">{plural(g.n, 'example')}</span></span>
              <span className="sub-bar"><i style={{ width: `${(g.score / max) * 100}%` }} /><b style={{ left: `${(g.lo / max) * 100}%`, width: `${((g.hi - g.lo) / max) * 100}%` }} /><u style={{ left: `${(overall / max) * 100}%` }} /></span>
              <span className="n">{cls ? pct(g.score) : fmt(g.score)}</span>
            </div>
          ))}
        </div>
      </Panel>
    );
  }

  function classification() {
    const rep = r!.classification!;
    const names = ds!.classNames;
    const pos = K === 2 ? 1 : Math.min(positive, K - 1);
    const th = K === 2 ? atThreshold(r!.y, r!.P!, threshold) : null;
    const M = th ? [[th.tn, th.fp], [th.fn, th.tp]] : rep.confusion;
    const flat = M.flat();
    const rowSum = M.map((q) => q.reduce((a, b) => a + b, 0));
    const share = flat.map((v, i) => v / Math.max(1, rowSum[Math.floor(i / K)]));
    const list = o.map((q, i) => ({ ...q, i })).filter((q) => (cell ? q.y === cell[0] && q.pred === cell[1] : q.pred !== q.y)).sort((a, b) => b.conf - a.conf);
    const roc = rocCurve(r!.y, r!.P!, K, pos);
    const pr = prCurve(r!.y, r!.P!, K, pos);
    const prev = Array.from(r!.y).filter((v) => v === pos).length / r!.y.length;
    const cal = calibration(r!.y, r!.P!, K, 10);
    const D = info!.domain;
    const pts: PlotPoint[] = o.map((q) => ({ x: ds!.X[q.row * ds!.d], y: ds!.X[q.row * ds!.d + 1], k: q.y, faded: q.pred === q.y && picked !== q.row, ring: picked === q.row ? c.ink : q.pred !== q.y ? c.bad : undefined }));
    const reg = regions(ds!, o, D, 8);
    const rc = riskCoverage(likelier, (q) => q.conf);
    const probs = histogram(likelier.map((q) => q.conf), 20, 1 / K, 1);
    return <>
      <Panel title="Scores" w={6} note={K === 2 ? 'At a threshold of 0.5. Macro scores average the classes equally.' : 'Macro scores average the classes equally.'}>
        {splitTable([
          { name: 'Accuracy', get: (q) => q.classification!.accuracy, f: pct }, { name: 'Balanced accuracy', get: (q) => q.classification!.balancedAccuracy, f: pct },
          { name: 'Precision, macro', get: (q) => q.classification!.macroPrecision, f: pct }, { name: 'Recall, macro', get: (q) => q.classification!.macroRecall, f: pct }, { name: 'F1, macro', get: (q) => q.classification!.macroF1, f: pct },
          { name: 'ROC area', get: (q) => q.classification!.auc, f: (v) => fmt(v) }, { name: 'Negative log-likelihood', get: (q) => q.classification!.nll, f: (v) => fmt(v) }, { name: 'Brier score', get: (q) => q.classification!.brier, f: (v) => fmt(v) }, { name: 'Calibration error', get: (q) => q.classification!.ece, f: pct },
        ])}
        <p className="small muted" style={{ marginTop: 8 }}>Always guessing the most common training class scores {pct(info!.baseline)}.</p>
      </Panel>
      <Panel title="Confusion matrix" w={6} note={`Rows are the truth, columns the prediction${K === 2 ? ` at threshold ${threshold.toFixed(2)}` : ''}. Click a cell to list its examples.`} actions={cell && <Button size="sm" onClick={() => setCell(null)}>Show all mistakes</Button>}>
        <Heatmap data={share} rows={K} cols={K} kind="sequential" min={0} max={1} maxCell={K > 4 ? 52 : 84} minCell={34} showValues format={(v) => pct(v, 0)} rowLabels colLabels rowName={(i) => names[i]} colName={(j) => names[j]} selected={cell} onPick={(a, b) => setCell([a, b])} label="Confusion matrix, share of each true class" />
        <div className="scroll-x" style={{ marginTop: 10 }}><table className="data"><thead><tr><th>Class</th><th className="n">Precision</th><th className="n">Recall</th><th className="n">F1</th><th className="n">Examples</th></tr></thead><tbody>{names.map((n, k) => {
          const hit = M[k][k], said = M.reduce((q, row) => q + row[k], 0);
          const p = said ? hit / said : 0, q = rowSum[k] ? hit / rowSum[k] : 0;
          return <tr key={k}><td>{n}</td><td className="n">{said ? pct(p) : 'never predicted'}</td><td className="n">{rowSum[k] ? pct(q) : '–'}</td><td className="n">{p + q ? pct((2 * p * q) / (p + q)) : pct(0)}</td><td className="n">{rowSum[k]}</td></tr>;
        })}</tbody></table></div>
      </Panel>
      <Panel title="Where the mistakes are" w={7} note={`${plural(list.length, cell ? 'example' : 'mistake')}. Ringed points are misclassified.`}>
        <FieldPlot domain={D} field={snap?.field} G={snap?.fieldSize} K={K} points={pts} boundary threshold={K === 2 ? threshold : undefined} xName={ds!.names[0]} yName={ds!.names[1]} label="Predictions with misclassified examples ringed" onPointer={(e) => { if (e.type === 'down') setPicked(e.hit >= 0 ? o[e.hit].row : null); }} tooltip={(i) => <><b>{names[o[i].y]}</b><br />predicted {names[o[i].pred]}, confidence {pct(o[i].conf)}</>} />
        {ds!.d > 2 && <p className="small muted">The background is a slice with every other input at its training mean, so a point can look correct here and still be wrong.</p>}
      </Panel>
      <Panel title={cell ? `${names[cell[0]]} predicted as ${names[cell[1]]}` : 'Most confident mistakes'} w={5} note="Click a row to find the point on the map.">
        {list.length === 0 ? <p className="muted">{cell ? 'No examples in this cell.' : 'No mistakes on this split.'}</p> : (
          <div className="scroll-x" style={{ maxHeight: 420, overflowY: 'auto' }}><table className="data"><thead><tr>{ds!.names.slice(0, 4).map((n) => <th key={n} className="n">{n}</th>)}<th>Truth</th><th>Predicted</th><th className="n">Probability</th></tr></thead>
            <tbody>{list.slice(0, 60).map((q) => <tr key={q.row} aria-selected={picked === q.row} style={{ cursor: 'pointer' }} tabIndex={0} onKeyDown={(e) => { if (e.key === 'Enter') setPicked(q.row); }} onClick={() => setPicked(q.row)}>{Array.from({ length: Math.min(4, ds!.d) }, (_, j) => <td key={j} className="n">{fmt(ds!.X[q.row * ds!.d + j])}</td>)}<td>{names[q.y]}{ds!.flipped[q.row] ? ' (flipped)' : ''}</td><td>{names[q.pred]}</td><td className="n">{pct(r!.P![q.i * K + q.pred])}</td></tr>)}</tbody></table></div>
        )}
      </Panel>
      <Panel title="ROC curve" w={6} actions={K > 2 && <Select label="Class" hideLabel value={pos} onChange={setPositive} options={names.map((n, k) => ({ value: k, label: `${n} against the rest` }))} />} note="How many true positives you gain for each false alarm you accept, over all thresholds.">
        <LineChart height={250} xLabel="False positive rate" yLabel="True positive rate" xDomain={[0, 1]} yDomain={[0, 1.02]} title={`Area ${fmt(roc.auc)}`} series={[{ name: 'Model', color: c.cat[4], x: roc.x, y: roc.y }, { name: 'Guessing', color: c.ink3, x: [0, 1], y: [0, 1], dash: true }, ...(th ? [{ name: `Threshold ${threshold.toFixed(2)}`, color: c.cat[1], x: [th.fpr], y: [th.recall], points: true }] : [])]} />
      </Panel>
      <Panel title="Precision and recall" w={6} note="More informative than ROC when the positive class is rare.">
        <LineChart height={250} xLabel="Recall" yLabel="Precision" xDomain={[0, 1]} yDomain={[0, 1.02]} title={`Average precision ${fmt(pr.auc)}`} refs={[{ axis: 'y', at: prev, label: `guessing, ${pct(prev, 0)}` }]} series={[{ name: 'Model', color: c.cat[4], x: pr.x, y: pr.y }, ...(th ? [{ name: `Threshold ${threshold.toFixed(2)}`, color: c.cat[1], x: [th.recall], y: [th.precision], points: true }] : [])]} />
      </Panel>
      <Panel title="Calibration" w={6} note="When the model says 80%, is it right 80% of the time? Points under the diagonal are overconfident.">
        <LineChart height={250} xLabel="Average confidence" yLabel="Accuracy" xDomain={[0, 1]} yDomain={[0, 1.02]} title={`Expected calibration error ${pct(cal.ece)}`} series={[{ name: 'Model', color: c.cat[4], x: cal.bins.filter((b) => b.count).map((b) => b.confidence), y: cal.bins.filter((b) => b.count).map((b) => b.accuracy), points: true }, { name: 'Perfect', color: c.ink3, x: [0, 1], y: [0, 1], dash: true }]} />
        <Histogram {...probs} label="Confidence in the likelier class" height={80} />
      </Panel>
      {breakdown()}
      <Panel title="Error rate by region" w={6} note={`Each tile averages the examples that fall in it${K === 2 ? `, at threshold ${threshold.toFixed(2)}` : ''}. Empty tiles have none.`}>
        <Heatmap data={reg.mean} rows={8} cols={8} kind="sequential" min={0} max={1} maxCell={44} label="Error rate over the input space" format={(v) => (Number.isFinite(v) ? pct(v, 0) : 'no examples')} rowName={(i) => `${ds!.names[1]} near ${fmt(D.y1 - ((i + 0.5) / 8) * (D.y1 - D.y0), 2)}`} colName={(j) => `${ds!.names[0]} near ${fmt(D.x0 + ((j + 0.5) / 8) * (D.x1 - D.x0), 2)}`} />
        <ScaleKey kind="sequential" lo="0% wrong" hi="100% wrong" />
      </Panel>
      <Level from="advanced"><Panel title="Can it tell when it is unsure?" w={6} note="Answer with the likelier class, only when most confident, and see how the error falls. A flat line means confidence carries no information.">
        <LineChart height={250} xLabel="Share of examples answered" yLabel="Error rate" format={(v) => pct(v)} title={`Average along the curve ${pct(rc.area)}`} series={[{ name: 'Model', color: c.cat[4], x: rc.coverage, y: rc.risk }]} refs={[{ axis: 'y', at: 1 - rep.accuracy, label: 'answering everything' }]} />
      </Panel></Level>
    </>;
  }

  function regression() {
    const y = r!.y, p = r!.pred!;
    const resid = Array.from(y, (v, i) => p[i] - v);
    const h = histogram(resid, 30);
    const D = domainOf(ds!, config.data);
    const worst = o.map((q, i) => ({ ...q, i })).sort((a, b) => b.err - a.err);
    const all = [...y, ...p];
    const lo = Math.min(...all), hi = Math.max(...all), m = (hi - lo || 1) * 0.06;
    const box = { x0: lo - m, x1: hi + m, y0: lo - m, y1: hi + m };
    const G = snap?.fieldSize ?? 0;
    const xs = Array.from({ length: G }, (_, i) => D.x0 + (i / (G - 1)) * (D.x1 - D.x0));
    const F = snap?.field;
    const sd = r!.sd;
    const cov = sd ? intervalCoverage(y, p, sd) : null;
    const rc = sd ? riskCoverage(o, (q) => -q.conf) : null;
    const reg = r!.regression!;
    const ID = inputDomain(ds!, config.data);
    const tiles = ds!.d > 1 ? regions(ds!, o, ID, 8) : null;
    return <>
      <Panel title="Scores" w={6}>
        {splitTable([{ name: 'RMSE', get: (q) => q.regression!.rmse, f: (v) => fmt(v) }, { name: 'MAE', get: (q) => q.regression!.mae, f: (v) => fmt(v) }, { name: 'R²', get: (q) => q.regression!.r2, f: (v) => fmt(v) }, { name: 'Average signed error', get: (q) => q.regression!.bias, f: (v) => fmt(v) },
          ...(reg.nll !== undefined ? [{ name: 'Negative log-likelihood', get: (q: SplitReport) => q.regression!.nll!, f: (v: number) => fmt(v) }, { name: 'Inside the 90% interval', get: (q: SplitReport) => q.regression!.coverage90!, f: pct }] : [])])}
        <p className="small muted" style={{ marginTop: 8 }}>Always predicting the training mean gives an RMSE of {fmt(info!.baseline)}.{reg.nll === undefined ? ' Choose the Gaussian loss in the playground to train a network that also predicts its own uncertainty.' : ''}</p>
      </Panel>
      <Panel title="Predicted against actual" w={6} note="Perfect predictions lie on the diagonal.">
        <CurvePlot domain={box} height={300} label="Predicted against actual values" xName="Actual" yName="Predicted" curves={[{ x: [box.x0, box.x1], y: [box.x0, box.x1], name: 'Perfect', color: c.ink3, dash: true }]} points={o.map((q, i) => ({ x: y[i], y: p[i], ring: picked === q.row ? c.ink : undefined }))} tooltip={(i) => <>actual {fmt(y[i])}<br />predicted {fmt(p[i])}</>} onPointer={(e) => { if (e.type === 'down') setPicked(e.hit >= 0 ? o[e.hit].row : null); }} />
      </Panel>
      <Panel title="Fit and largest misses" w={7} note="The ten worst errors are ringed.">
        <CurvePlot domain={D} height={330} label="Fitted curve with the largest errors ringed" xName={ds!.names[0]} yName={ds!.targetName} curves={F && F.length >= G ? [{ x: xs, y: F.subarray(0, G), name: 'Prediction', color: c.cat[4], ...(F.length === 2 * G ? { bands: [{ half: F.subarray(G).map((v) => 1.96 * v), opacity: 0.16 }] } : {}) }] : []}
          points={o.map((q) => ({ x: ds!.X[q.row * ds!.d], y: q.y, ring: picked === q.row ? c.ink : worst.slice(0, 10).some((w) => w.row === q.row) ? c.bad : undefined }))} />
      </Panel>
      <Panel title="Largest errors" w={5} note="Click a row to find the point.">
        <div className="scroll-x" style={{ maxHeight: 380, overflowY: 'auto' }}><table className="data"><thead><tr>{ds!.names.slice(0, 3).map((n) => <th key={n} className="n">{n}</th>)}<th className="n">Actual</th><th className="n">Predicted</th><th className="n">Error</th></tr></thead>
          <tbody>{worst.slice(0, 40).map((q) => <tr key={q.row} aria-selected={picked === q.row} style={{ cursor: 'pointer' }} onClick={() => setPicked(q.row)}>{Array.from({ length: Math.min(3, ds!.d) }, (_, j) => <td key={j} className="n">{fmt(ds!.X[q.row * ds!.d + j])}</td>)}<td className="n">{fmt(q.y)}</td><td className="n">{fmt(q.pred)}</td><td className="n">{fmt(q.pred - q.y)}</td></tr>)}</tbody></table></div>
      </Panel>
      <Panel title="Residuals" w={6} note="Predicted minus actual. A shape other than a bell around zero hints at something the model missed."><Histogram {...h} label="Residual" height={200} markers={[{ at: 0, label: 'zero' }]} /></Panel>
      {breakdown()}
      {cov && <Panel title="Are the intervals honest?" w={6} note="Share of targets that fall inside intervals of each promised size."><LineChart height={250} xLabel="Promised share" yLabel="Actual share" xDomain={[0, 1]} yDomain={[0, 1.02]} series={[{ name: 'Model', color: c.cat[4], x: cov.nominal, y: cov.actual, points: true }, { name: 'Perfect', color: c.ink3, x: [0, 1], y: [0, 1], dash: true }]} /></Panel>}
      {rc && <Panel title="Can it tell when it is unsure?" w={6} note="Mean absolute error when only the predictions with the smallest predicted spread are kept."><LineChart height={250} xLabel="Share of examples answered" yLabel="Mean absolute error" series={[{ name: 'Model', color: c.cat[4], x: rc.coverage, y: rc.risk }]} /></Panel>}
      {tiles && <Panel title="Absolute error by region" w={6}><Heatmap data={tiles.mean} rows={8} cols={8} kind="sequential" maxCell={44} label="Mean absolute error over the first two inputs" format={(v) => (Number.isFinite(v) ? fmt(v) : 'no examples')} /></Panel>}
    </>;
  }
}
