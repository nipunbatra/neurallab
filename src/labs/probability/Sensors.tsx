import { useMemo, useRef, useState } from 'react';
import { RNG } from '../../engine/rng';
import { gpFit, placementScores, type GpSpec, type PlacementRule } from '../../prob/gp';
import { LineChart } from '../../ui/charts';
import { Button, Check, Lab, Panel, Segmented, Slider, Stats } from '../../ui/controls';
import { fmt } from '../../ui/format';
import { ScaleKey, type PlotPoint } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { ScalarMap, clamp, type XY } from './plots';

const D = { x0: 0, x1: 10, y0: 0, y1: 10 };
const G = 40;
const CG = 13;
const cells = (n: number) => Float64Array.from(Array.from({ length: n * n }, (_, i) => [((i % n) + 0.5) * (10 / n), 10 - (Math.floor(i / n) + 0.5) * (10 / n)]).flat());
const MAP = cells(G);
const CAND = cells(CG);
const TRUE_LENGTH = 2.6;

/** A smooth random field: 300 random cosines, which approximate a draw from a GP with an RBF kernel of length 2.6 and unit variance. */
function field(seed: number): (x: number, y: number) => number {
  const r = new RNG(seed * 31 + 5);
  const w = Array.from({ length: 300 }, () => [r.normal(0, 1 / TRUE_LENGTH), r.normal(0, 1 / TRUE_LENGTH), r.uniform(0, 2 * Math.PI)]);
  return (x, y) => { let s = 0; for (const [a, b, p] of w) s += Math.cos(a * x + b * y + p); return s * Math.sqrt(2 / w.length); };
}
const reading = (f: (x: number, y: number) => number, s: XY, noise: number, seed: number) => f(s.x, s.y) + noise * new RNG(Math.round(s.x * 1e4) * 7 + Math.round(s.y * 1e4) * 13 + seed).normal();

export function Sensors() {
  const c = useColors();
  const [seed, setSeed] = useState(2);
  const [length, setLength] = useState(TRUE_LENGTH);
  const [noise, setNoise] = useState(0.15);
  const [rule, setRule] = useState<PlacementRule>('mutual');
  const [sensors, setSensors] = useState<XY[]>([{ x: 2, y: 7.5 }, { x: 7.3, y: 3.1 }]);
  const [erase, setErase] = useState(false);
  const drag = useRef<number | null>(null);
  const spec: GpSpec = useMemo(() => ({ a: { kind: 'rbf', length, variance: 1, period: 1 }, op: 'none', b: { kind: 'rbf', length: 1, variance: 1, period: 1 }, noise }), [length, noise]);
  const f = useMemo(() => field(seed), [seed]);
  const truth = useMemo(() => Float64Array.from({ length: G * G }, (_, i) => f(MAP[2 * i], MAP[2 * i + 1])), [f]);
  const flat = (s: XY[]) => s.flatMap((p) => [p.x, p.y]);
  const run = (s: XY[]) => gpFit(spec, flat(s), 2, s.map((p) => reading(f, p, noise, seed))).predict(MAP);
  const post = useMemo(() => run(sensors), [spec, f, sensors]);
  const sd = useMemo(() => post.variance.map(Math.sqrt), [post]);
  const score = useMemo(() => placementScores(spec, flat(sensors), CAND, 2, rule), [spec, sensors, rule]);
  const pick = (s: ArrayLike<number>) => { let b = 0; for (let i = 0; i < s.length; i++) if (s[i] > s[b] + 1e-12) b = i; return b; };
  const next = pick(score);
  const finite = Array.from(score).filter(Number.isFinite);
  const summary = (p: { mean: Float64Array; variance: Float64Array }) => ({
    rmse: Math.sqrt(p.mean.reduce((s, v, i) => s + (v - truth[i]) ** 2, 0) / truth.length), sd: Math.sqrt(p.variance.reduce((s, v) => s + v, 0) / p.variance.length),
  });
  const now = summary(post);

  // Budget curves: the same rule from an empty map, against the average of random layouts.
  const plan = useMemo(() => {
    const n = 14;
    const N = Array.from({ length: n + 1 }, (_, i) => i);
    const eval1 = (s: XY[]) => summary(run(s)).sd;
    const greedy = (r: PlacementRule) => {
      const s: XY[] = [];
      const out = [eval1(s)];
      for (let i = 0; i < n; i++) { const k = pick(placementScores(spec, flat(s), CAND, 2, r)); s.push({ x: CAND[2 * k], y: CAND[2 * k + 1] }); out.push(eval1(s)); }
      return out;
    };
    const rnd = N.map(() => 0);
    for (let j = 0; j < 5; j++) { const r = new RNG(j + 1); const s: XY[] = []; for (let i = 0; i <= n; i++) { rnd[i] += eval1(s) / 5; s.push({ x: r.uniform(0, 10), y: r.uniform(0, 10) }); } }
    return { N, variance: greedy('variance'), mutual: greedy('mutual'), rnd };
  }, [spec]);

  const pts: PlotPoint[] = sensors.map((s) => ({ x: s.x, y: s.y, k: 1 }));
  const edit = (e: { type: 'down' | 'move' | 'up'; x: number; y: number; hit: number; alt: boolean }) => {
    const p = { x: clamp(e.x, 0, 10), y: clamp(e.y, 0, 10) };
    if (e.type === 'down') { if (e.hit >= 0) { if (erase || e.alt) setSensors(sensors.filter((_, i) => i !== e.hit)); else drag.current = e.hit; } else if (!erase && sensors.length < 40) setSensors([...sensors, p]); }
    else if (e.type === 'move' && drag.current !== null) { const k = drag.current; setSensors(sensors.map((s, i) => (i === k ? p : s))); } else if (e.type === 'up') drag.current = null;
  };
  const span = Math.max(1.5, ...Array.from(truth, Math.abs));
  const star = (ctx: CanvasRenderingContext2D, sx: (v: number) => number, sy: (v: number) => number) => { ctx.beginPath(); ctx.arc(sx(CAND[2 * next]), sy(CAND[2 * next + 1]), 9, 0, 7); ctx.strokeStyle = c.panel; ctx.lineWidth = 5; ctx.stroke(); ctx.strokeStyle = c.ink; ctx.lineWidth = 2.2; ctx.stroke(); };

  return (
    <Lab
      title="Sensor placement" lead="A few sensors must describe a whole map. The process says where it is still guessing, and that says where the next sensor should go."
      controls={<div className="stack">
        <Segmented<PlacementRule> label="Choose the next site by" showLabel fill value={rule} onChange={setRule} options={[{ value: 'variance', label: 'Variance' }, { value: 'mutual', label: 'Information' }]} />
        <p className="small muted">{rule === 'variance' ? 'Go where the prediction is least certain. This often picks the edge of the map, where half of what a sensor sees is outside.' : 'Go where a reading says most about the unmeasured sites. This favours positions with neighbours on all sides.'}</p>
        <Button variant="primary" disabled={sensors.length >= 40} onClick={() => setSensors([...sensors, { x: CAND[2 * next], y: CAND[2 * next + 1] }])}>Place the suggested sensor</Button>
        <div className="row tight"><Button size="sm" onClick={() => setSensors(sensors.slice(0, -1))} disabled={!sensors.length}>Remove last</Button><Button size="sm" onClick={() => setSensors([])}>Clear</Button></div>
        <Check label="Click removes sensors" checked={erase} onChange={setErase} />
        <Slider label="Length scale of the model" value={length} min={0.5} max={8} step={0.1} onChange={setLength} hint={`The simulated field has length scale ${TRUE_LENGTH}.`} />
        <Slider label="Sensor noise" value={noise} min={0.02} max={1} step={0.02} onChange={setNoise} />
        <Slider label="Field seed" value={seed} min={0} max={99} int onChange={setSeed} />
        <Stats items={[{ label: 'Sensors', value: sensors.length }, { label: 'Map error (RMSE)', value: fmt(now.rmse) }, { label: 'Expected error', value: fmt(now.sd) }]} />
      </div>}
    >
      <Panel w={6} title="Estimated field" note="Click to place a sensor, drag to move it. Alt-click removes it.">
        <ScalarMap domain={D} aspect={0.86} label="Posterior mean of the field" points={pts} layer={{ data: post.mean, cols: G, domain: D, kind: 'diverging', lo: -span, hi: span, levels: [-1, 0, 1] }} overlayKey={post} onPointer={edit} tooltip={(i) => <>reading {fmt(reading(f, sensors[i], noise, seed))}</>} xName="km east" yName="km north" />
        <div style={{ marginTop: 6 }}><ScaleKey lo={fmt(-span, 1)} hi={fmt(span, 1)} /></div>
      </Panel>
      <Panel w={6} title="Where the map is guessing" note="Posterior standard deviation at each place, on the same axes. The ring marks the suggested next site.">
        <ScalarMap domain={D} aspect={0.86} label="Posterior standard deviation of the field" points={pts} layer={{ data: sd, cols: G, domain: D, lo: 0, hi: 1, levels: [0.25, 0.5, 0.75] }} overlay={star} overlayKey={[sd, next]} onPointer={edit} />
        <div style={{ marginTop: 6 }}><ScaleKey kind="sequential" lo="certain" hi="prior spread, 1" /></div>
      </Panel>
      <Panel w={4} title="Simulated field" note="What the sensors are trying to recover. The model never sees this map.">
        <ScalarMap domain={D} aspect={0.86} label="True field" points={pts} layer={{ data: truth, cols: G, domain: D, kind: 'diverging', lo: -span, hi: span, levels: [-1, 0, 1] }} overlayKey={truth} />
      </Panel>
      <Panel w={4} title={rule === 'variance' ? 'Score by variance' : 'Score by mutual information'} note={`Computed on ${CG}×${CG} candidate sites.`}>
        <ScalarMap domain={D} aspect={0.86} label="Placement score of each candidate site" layer={{ data: score.map((v) => (Number.isFinite(v) ? v : Math.min(...finite))), cols: CG, domain: D }} overlay={star} overlayKey={[score, next]} />
        <div style={{ marginTop: 6 }}><ScaleKey kind="sequential" lo={fmt(Math.min(...finite), 2)} hi={fmt(Math.max(...finite), 2)} /></div>
      </Panel>
      <Panel w={4} title="Expected error by budget" note="Starting from an empty map. Random is the average of five layouts.">
        <LineChart height={230} xLabel="Sensors" yLabel="Root mean posterior variance" series={[{ name: 'Variance rule', x: plan.N, y: plan.variance, color: c.cat[0] }, { name: 'Information rule', x: plan.N, y: plan.mutual, color: c.cat[1] }, { name: 'Random', x: plan.N, y: plan.rnd, color: c.cat[2] }]} />
      </Panel>
      <Panel title="Why readings do not matter for placement">
        <p className="prose">For a Gaussian process with fixed settings, the posterior variance depends on where the sensors are and not on what they report. A whole layout can be planned before the first reading. That stops being true once the length scale or the noise is learned from the readings.</p>
      </Panel>
    </Lab>
  );
}
