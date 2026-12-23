/** One method, one map: live progress, neighbours of a chosen point, scores and what the map distorts. */
import { useEffect, useMemo, useState } from 'react';
import { classGeometry, cosineMatrix, rankCorrelation } from '../../repr/metrics';
import type { Fixed, MapRun, MapSnap } from '../../repr/task';
import type { Loop } from '../../lib/loop';
import { LineChart } from '../../ui/charts';
import { Button, Check, Note, Panel, RunBar } from '../../ui/controls';
import { duration, fmt, int, pct } from '../../ui/format';
import { CurvePlot, ScaleKey } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { METHODS, SCORES } from './about';
import { At, Column, MapPlot, PairMatrix, Sheet, Thumb, TintChips, defaultTint, nameOf, orderedRows, type Tint } from './plots';

export type WithFixed<S> = S & { fixed: Fixed };
const K = 10;

/** The k nearest rows to row i by Euclidean distance. */
export function nearestTo(X: ArrayLike<number>, d: number, i: number, k: number): number[] {
  const n = X.length / d;
  const D = Float64Array.from({ length: n }, (_, j) => { let s = 0; for (let q = 0; q < d; q++) s += (X[i * d + q] - X[j * d + q]) ** 2; return s; });
  return Array.from({ length: n }, (_, j) => j).filter((j) => j !== i).sort((a, b) => D[a] - D[b]).slice(0, k);
}

export function MapView({ loop, run }: { loop: Loop<MapSnap>; run: MapRun }) {
  const c = useColors();
  const snap = loop.snap?.mode === 'map' && loop.snap.fixed ? (loop.snap as WithFixed<MapSnap>) : null;
  const f = snap?.fixed;
  const info = METHODS[run.method];
  const [tint, setTint] = useState<Tint | null>(null);
  const [pick, setPick] = useState(0);
  const [lines, setLines] = useState(true);
  const colors = useMemo(() => tint ?? (f ? defaultTint(f) : []), [tint, f?.K]);
  useEffect(() => { setTint(null); setPick(0); }, [run.data.kind, run.data.clusters]);
  const chosen = f ? Math.min(pick, f.n - 1) : 0;
  const inInput = useMemo(() => (f ? nearestTo(f.X, f.d, chosen, K) : []), [f, chosen]);
  const inMap = useMemo(() => (snap ? nearestTo(snap.xy, 2, chosen, K) : []), [snap?.xy, chosen]);
  const inCode = useMemo(() => (snap?.features ? nearestTo(snap.features.data, snap.features.dim, chosen, K) : null), [snap?.features, chosen]);
  const learned = run.method === 'autoencoder' || run.method === 'contrastive';
  const exact = run.method === 'pca';

  const bar = exact ? null : (
    <RunBar
      running={loop.running} onToggle={loop.toggle} onStep={() => loop.step(1)} onReset={loop.reset} busy={loop.busy} verb={info.verb}
      engine={run.method === 'umap' ? 'umap-js, seeded' : 'JavaScript reference engine'}
      stats={snap ? [
        { label: 'Step', value: `${int(snap.step)} of ${int(Math.max(1, Math.ceil(snap.step / snap.total)) * snap.total)}` },
        ...(snap.loss?.value.length ? [{ label: snap.loss.name, value: fmt(snap.loss.value.at(-1), 3) }] : []),
        { label: 'Trustworthiness', value: fmt(snap.scores.map.trust, 3) },
        ...(snap.params ? [{ label: 'Parameters', value: int(snap.params) }] : []),
        { label: 'Compute time', value: duration(loop.ms) },
      ] : undefined}
    />
  );
  if (!snap || !f) return <>{bar}{loop.error ? <Note kind="bad">{loop.error}</Note> : <Panel w={12}><p className="muted">{loop.busy ?? 'Preparing'}</p></Panel>}</>;
  const shared = inInput.filter((j) => inMap.includes(j)).length;
  return (
    <>
      {bar}
      {loop.error && <Note kind="bad">{loop.error}</Note>}
      <Column w="w7">
        <At n={1}>
          <Panel title={`${info.label} map of ${int(f.n)} points`} actions={<Check label="Lines to input neighbours" checked={lines} onChange={setLines} />}>
            <MapPlot fixed={f} xy={snap.xy} tint={colors} selected={chosen} links={lines ? inInput : undefined} onPick={setPick} label={`${info.label} map at step ${snap.step}`} />
            <div className="stack tight" style={{ marginTop: 10 }}>
              <div className="row between">
                {f.t ? <ScaleKey kind="sequential" lo="one end of the sheet" hi="other end" /> : <TintChips fixed={f} tint={colors} onChange={setTint} />}
                {snap.early && snap.step > 0 && <span className="small muted">Early exaggeration is on</span>}
              </div>
              <p className="small muted">
                {info.idea} {snap.share !== null && (exact ? `These two directions hold ${pct(snap.share, 0)} of the variance.` : `The code has ${snap.features?.dim} dimensions. This drawing shows its two main directions, ${pct(snap.share, 0)} of its variance.`)}
                {snap.features && snap.share === null && `The code has ${snap.features.dim} dimensions, drawn here with t-SNE.`}
              </p>
            </div>
          </Panel>
        </At>
        <At n={4}><Distortion fixed={f} snap={snap} /></At>
        <At n={5}><Similarity fixed={f} snap={snap} /></At>
        <At n={6}>
          <Panel title={`How to read ${learned ? 'this code' : 'this map'}`}>
            <p className="small"><b>What it keeps.</b> {info.keeps}</p>
            <p className="small" style={{ marginTop: 4 }}><b>What it does not.</b> {info.loses}</p>
            <ul className="small muted" style={{ paddingLeft: '1.1rem', display: 'grid', gap: '0.35rem', marginTop: 8 }}>{info.notes.map((q) => <li key={q}>{q}</li>)}</ul>
          </Panel>
        </At>
      </Column>
      <Column w="w5">
        <At n={2}>
          <Panel title="Neighbours of one point" actions={<Button size="sm" onClick={() => setPick((chosen + 37) % f.n)}>Another point</Button>}>
            <div className="stack tight">
              <div className="row" style={{ flexWrap: 'nowrap' }}><Thumb fixed={f} i={chosen} size={64} /><div className="grow"><b>{nameOf(f, chosen)}</b><p className="small muted">{shared} of its {K} nearest are the same on the map. Click the map to choose another point.</p></div></div>
              <NearRow title="Nearest in the input" fixed={f} ids={inInput} shared={inMap} onPick={setPick} />
              {inCode && <NearRow title="Nearest in the learned code" fixed={f} ids={inCode} shared={inInput} onPick={setPick} />}
              <NearRow title="Nearest on the map" fixed={f} ids={inMap} shared={inInput} onPick={setPick} />
            </div>
          </Panel>
        </At>
        {f.t && <At n={2}><Sheet fixed={f} selected={chosen} links={lines ? inInput : undefined} /></At>}
        <At n={3}><ScoreTable snap={snap} hasClasses={f.K > 1} /></At>
        {run.method === 'contrastive' && <At n={4}><Views loop={loop} fixed={f} run={run} /></At>}
        {!exact && (
          <At n={5}>
            <Panel title="Progress">
              {snap.loss && <LineChart series={[{ name: snap.loss.name, x: snap.loss.step, y: snap.loss.value, color: c.ink }]} xLabel="Step" yLabel={snap.loss.name} title={snap.loss.name} height={160} />}
              <LineChart series={[{ name: 'Trustworthiness', x: snap.quality.step, y: snap.quality.trust, color: c.cat[2] }, { name: 'Continuity', x: snap.quality.step, y: snap.quality.continuity, color: c.cat[4] }]} xLabel="Step" yLabel="Score" height={160} />
              {run.method === 'tsne' && <p className="small muted" style={{ marginTop: 6 }}>For the first {run.tsne.early} steps the optimizer follows an exaggerated target, so the divergence stays high and drops when that phase ends. Values are comparable only at the same perplexity.</p>}
            </Panel>
          </At>
        )}
      </Column>
    </>
  );
}

export function NearRow({ title, fixed, ids, shared, onPick }: { title: string; fixed: Fixed; ids: number[]; shared: number[]; onPick(i: number): void }) {
  return (
    <div>
      <p className="small" style={{ marginBottom: 2 }}>{title}</p>
      <div className="rep-near">
        {ids.map((i) => <button key={i} type="button" className={shared.includes(i) ? 'shared' : ''} aria-label={`${nameOf(fixed, i)}${shared.includes(i) ? ', in both lists' : ''}`} onClick={() => onPick(i)}><Thumb fixed={fixed} i={i} size={36} /><span>{fixed.t ? `${Math.round(fixed.t[i] * 100)}%` : fixed.K > 1 ? fixed.names[fixed.y[i]] : i + 1}{shared.includes(i) ? ' ✓' : ''}</span></button>)}
      </div>
    </div>
  );
}

function ScoreTable({ snap, hasClasses }: { snap: MapSnap; hasClasses: boolean }) {
  const { input, map, features, step } = snap.scores;
  return (
    <Panel title="Scores" note={step === snap.step ? undefined : `Measured at step ${int(step)}.`}>
      <table className="data">
        <thead><tr><th>Score</th><th className="n">Input</th>{features && <th className="n">Code</th>}<th className="n">Map</th></tr></thead>
        <tbody>
          {SCORES.filter((s) => hasClasses || !s.labels).map((s) => (
            <tr key={s.key}>
              <td>{s.label}<div className="small muted">{s.about}</div></td>
              <td className="n">{s.labels ? fmt(input[s.key], 3) : <span className="muted">1</span>}</td>{features && <td className="n">{fmt(features[s.key], 3)}</td>}<td className="n">{fmt(map[s.key], 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {!hasClasses && <p className="small muted" style={{ marginTop: 8 }}>This data has no classes, so only the neighbourhood scores apply.</p>}
    </Panel>
  );
}

/** Class sizes and gaps in the input against the same quantities on the map. */
function Distortion({ fixed: f, snap }: { fixed: Fixed; snap: MapSnap }) {
  const c = useColors();
  const g = useMemo(() => (f.K > 1 ? { a: classGeometry(f.X, f.d, f.y, f.K), b: classGeometry(snap.xy, 2, f.y, f.K) } : null), [f, snap.xy]);
  if (!g) return <Panel title="Invented clusters"><p className="small">Every point here comes from one round Gaussian. Any clumps on this map are noise that the method has tightened. Try a low perplexity or few neighbours, then run it again with another seed: the clumps move.</p></Panel>;
  const rel = (v: number[]) => { const m = Math.max(...v) || 1; return v.map((q) => q / m); };
  const [ga, gb] = [rel(g.a.pairs.map((p) => p.dist)), rel(g.b.pairs.map((p) => p.dist))];
  const [sa, sb] = [rel(g.a.spread), rel(g.b.spread)];
  const line = { x: [0, 1], y: [0, 1], color: c.ink3, name: 'Same as the input', dash: true, width: 1.5 };
  const domain = { x0: 0, x1: 1.08, y0: 0, y1: 1.08 };
  return (
    <Panel title="Do sizes and gaps survive?">
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '1rem' }}>
        <div>
          <p className="small"><b>Gaps between classes</b><br />Rank agreement {fmt(rankCorrelation(ga, gb), 2)}</p>
          <CurvePlot domain={domain} curves={[line]} points={ga.map((x, i) => ({ x, y: gb[i], color: c.cat[4] }))} height={190} xName="In the input" yName="On the map" label="Distance between class centres in the input and on the map" tooltip={(i) => `${f.names[g.a.pairs[i].a]} and ${f.names[g.a.pairs[i].b]}`} />
        </div>
        <div>
          <p className="small"><b>Spread of each class</b><br />Rank agreement {fmt(rankCorrelation(sa, sb), 2)}</p>
          <CurvePlot domain={domain} curves={[line]} points={sa.map((x, i) => ({ x, y: sb[i], color: c.cat[2] }))} height={190} xName="In the input" yName="On the map" label="Spread of each class in the input and on the map" tooltip={(i) => (f.K === 10 ? `Digit ${f.names[i]}` : f.names[i])} />
        </div>
      </div>
      <p className="small muted" style={{ marginTop: 8 }}>Both axes are relative to the largest value. On a faithful map the points follow the dashed line. Points far from it are sizes or gaps you should not read off the map.</p>
    </Panel>
  );
}

function Similarity({ fixed: f, snap }: { fixed: Fixed; snap: MapSnap }) {
  const rows = useMemo(() => orderedRows(f), [f]);
  const input = useMemo(() => cosineMatrix(f.X, f.d, rows), [f, rows]);
  const other = useMemo(() => {
    if (snap.features) return cosineMatrix(snap.features.data, snap.features.dim, rows);
    // Angles mean nothing on a map, so closeness is 1 / (1 + squared distance), in units of the typical near distance.
    const m = rows.length;
    const D = new Float32Array(m * m);
    for (let a = 0; a < m; a++) for (let b = 0; b < m; b++) D[a * m + b] = (snap.xy[2 * rows[a]] - snap.xy[2 * rows[b]]) ** 2 + (snap.xy[2 * rows[a] + 1] - snap.xy[2 * rows[b] + 1]) ** 2;
    const unit = Float32Array.from(D).sort()[Math.floor(D.length * 0.05)] || 1;
    return D.map((v) => 1 / (1 + v / unit));
  }, [snap.features, snap.xy, rows]);
  return (
    <Panel title="Every pair at once">
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1rem' }}>
        <div className="stack tight"><p className="small"><b>Input.</b> Cosine similarity</p><PairMatrix data={input} rows={rows} fixed={f} kind="diverging" label="Cosine similarity of all pairs in the input" /></div>
        <div className="stack tight"><p className="small"><b>{snap.features ? 'Learned code.' : 'Map.'}</b> {snap.features ? 'Cosine similarity' : 'Closeness'}</p><PairMatrix data={other} rows={rows} fixed={f} kind={snap.features ? 'diverging' : 'sequential'} label="Similarity of all pairs in the representation" /></div>
      </div>
      <div className="row" style={{ marginTop: 8 }}><ScaleKey lo="similar" hi="opposite" />{!snap.features && <ScaleKey kind="sequential" lo="far apart" hi="close" />}</div>
      <p className="small muted" style={{ marginTop: 6 }}>{f.t ? 'Points are ordered along the sheet.' : f.K > 1 ? 'Points are ordered by class. Squares on the diagonal are classes that hold together; colour elsewhere shows classes that mix.' : 'With no classes there is no order to find.'} Cosine similarity is taken after subtracting the average point.</p>
    </Panel>
  );
}

/** What the contrastive encoder is told to treat as the same thing. */
function Views({ loop, fixed: f, run }: { loop: Loop<MapSnap>; fixed: Fixed; run: MapRun }) {
  const [data, setData] = useState<Float32Array | null>(null);
  const each = 4;
  const key = JSON.stringify([run.encoder.augment, run.data]);
  useEffect(() => { let on = true; loop.call<Float32Array | null>('views', [4, each]).then((v) => { if (on) setData(v); }, () => {}); return () => { on = false; }; }, [key, !!f]);
  if (!data || data.length !== 4 * (each + 1) * f.d) return null;
  return (
    <Panel title="Views it must match">
      <div style={{ display: 'grid', gridTemplateColumns: `repeat(${each + 1}, minmax(0, 52px))`, gap: 6 }}>
        <span className="small muted">Point</span><span className="small muted" style={{ gridColumn: `span ${each}` }}>Random views</span>
        {Array.from({ length: 4 * (each + 1) }, (_, i) => <Thumb key={i} fixed={f} data={data} i={i} size={48} />)}
      </div>
      <p className="small muted" style={{ marginTop: 8 }}>The encoder learns to give all views in a row similar codes, and different codes to other rows.</p>
    </Panel>
  );
}

export function useSettledMap(loop: Loop<MapSnap>): void {
  const stale = !!loop.snap && !loop.running && loop.snap.scores?.step !== loop.snap.step;
  useEffect(() => { if (stale) void loop.call('settle', [], true); }, [stale]);
}
