import { useDeferredValue, useEffect, useMemo, useRef, useState } from 'react';
import { OPTIMIZERS, SCHEDULES, defaultOptimizer, type OptimizerKind, type ScheduleKind } from '../../nn/optim';
import { SURFACES, compile, curvature, runPath, stepsTo, type Path, type Surface } from '../../optim/surface';
import { LineChart } from '../../ui/charts';
import { Button, Check, Group, Lab, Level, Note, Panel, Select, Slider, Tabs } from '../../ui/controls';
import { fmt } from '../../ui/format';
import { Tex } from '../../ui/math';
import { MarkerKey } from '../../ui/plots';
import { useColors, useLevel } from '../../ui/theme';
import { NetworkSlice } from './NetworkSlice';
import { SurfaceMap } from './SurfaceMap';

export const RULES: Record<OptimizerKind, { tex: string; words: string }> = {
  sgd: { tex: 'w \\leftarrow w - \\eta\\, g', words: 'Step against the gradient.' },
  momentum: { tex: 'v \\leftarrow \\mu v + g,\\quad w \\leftarrow w - \\eta\\, v', words: 'Keep a running sum of gradients, so consistent directions build up speed and zig-zags cancel.' },
  nesterov: { tex: 'v \\leftarrow \\mu v + g,\\quad w \\leftarrow w - \\eta (g + \\mu v)', words: 'Momentum that looks one step ahead, which damps the overshoot.' },
  rmsprop: { tex: 's \\leftarrow \\beta_2 s + (1-\\beta_2) g^2,\\quad w \\leftarrow w - \\eta\\, g / (\\sqrt{s} + \\epsilon)', words: 'Divide each coordinate by its recent gradient size, so steep and shallow directions move equally fast.' },
  adam: { tex: 'w \\leftarrow w - \\eta\\, \\hat m / (\\sqrt{\\hat s} + \\epsilon)', words: 'Momentum on the gradient plus RMSProp scaling, both corrected for starting at zero.' },
  adamw: { tex: 'w \\leftarrow (1 - \\eta\\lambda) w - \\eta\\, \\hat m / (\\sqrt{\\hat s} + \\epsilon)', words: 'Adam with weight decay applied directly to the weights. Without decay it equals Adam.' },
};

export default function Optimization() {
  const [view, setView] = useState<'surface' | 'network'>('surface');
  const tabs = <Tabs<'surface' | 'network'> label="View" value={view} onChange={setView} options={[{ value: 'surface', label: 'Two variables' }, { value: 'network', label: 'Inside a real network' }]} />;
  return view === 'surface' ? <SurfaceView tabs={tabs} /> : <NetworkSlice tabs={tabs} />;
}

const ROWS = 100;
const COLS = 140;

function SurfaceView({ tabs }: { tabs: React.ReactNode }) {
  const c = useColors();
  const advanced = useLevel('advanced');
  const [id, setId] = useState('valley');
  const [custom, setCustom] = useState('x^2 + 3*y^2 + 2*sin(2*x)*y');
  const def = SURFACES.find((s) => s.id === id);
  const [start, setStart] = useState<[number, number]>(def!.start);
  const [on, setOn] = useState<Record<OptimizerKind, boolean>>({ sgd: true, momentum: true, nesterov: false, rmsprop: false, adam: true, adamw: false });
  const [lrs, setLrs] = useState<Partial<Record<OptimizerKind, number>>>({});
  const [steps, setSteps] = useState(120);
  const [schedule, setSchedule] = useState<ScheduleKind>('constant');
  const [mu, setMu] = useState(0.9);
  const [wd, setWd] = useState(0);
  const [noise, setNoise] = useState(0);
  const [clip, setClip] = useState(false);
  const [seed, setSeed] = useState(1);
  const [vectors, setVectors] = useState(true);
  const [k, setK] = useState(120);
  const [playing, setPlaying] = useState(false);

  const compiled = useMemo<{ s: Surface | null; error: string }>(() => { try { return { s: compile(def ? def.expr : custom), error: '' }; } catch (e) { return { s: null, error: (e as Error).message }; } }, [def, custom]);
  const good = useRef<Surface | null>(null);
  if (compiled.s) good.current = compiled.s;
  const s = good.current!;
  const view = def?.view ?? [-4, 4, -3, 3];
  const domain = useMemo(() => ({ x0: view[0], x1: view[1], y0: view[2], y1: view[3] }), [id]);
  const values = useMemo(() => {
    const v = new Float64Array(ROWS * COLS);
    for (let r = 0; r < ROWS; r++) for (let q = 0; q < COLS; q++) v[r * COLS + q] = s.f(domain.x0 + ((q + 0.5) / COLS) * (domain.x1 - domain.x0), domain.y1 - ((r + 0.5) / ROWS) * (domain.y1 - domain.y0));
    return v;
  }, [s, domain]);

  const kinds = OPTIMIZERS.filter((o) => on[o.value]);
  const lrOf = (o: OptimizerKind) => lrs[o] ?? def?.lr[o] ?? 0.03;
  const conf = (kind: OptimizerKind, lr: number) => ({ optimizer: { ...defaultOptimizer, kind, lr, momentum: mu, weightDecay: wd }, schedule, steps, start, noise, seed, clip: clip ? 1 : 0 });
  const paths = useMemo(() => kinds.map((o) => ({ ...o, p: runPath(s, conf(o.value, lrOf(o.value))) })), [s, on, lrs, steps, schedule, mu, wd, noise, seed, clip, start, id]);
  const at = Math.min(k, steps);
  useEffect(() => {
    if (!playing) return;
    if (at >= steps) { setPlaying(false); return; }
    const t = setTimeout(() => setK(Math.min(steps, at + Math.max(1, Math.round(steps / 150)))), 45);
    return () => clearTimeout(t);
  }, [playing, at, steps]);
  const choose = (v: string) => { setId(v); const d = SURFACES.find((q) => q.id === v); if (d) setStart(d.start); setLrs({}); setK(steps); };
  const color = (o: OptimizerKind) => c.cat[OPTIMIZERS.findIndex((q) => q.value === o)];

  const best = def ? def.fmin : Math.min(...values, ...paths.map((q) => Math.min(...q.p.f.filter(Number.isFinite))));
  const f0 = s.f(start[0], start[1]);
  const target = best + 0.01 * (f0 - best);
  const cur = curvature(s, start[0], start[1]);
  const sweep = useDeferredValue(useMemo(() => ({ s, kinds: kinds.map((o) => o.value), start, steps, schedule, mu, wd, noise, seed, clip, on: advanced }), [s, on, start, steps, schedule, mu, wd, noise, seed, clip, advanced]));
  const sens = useMemo(() => {
    if (!sweep.on) return null;
    const xs = Array.from({ length: 29 }, (_, i) => 10 ** (-4 + i / 6));
    return sweep.kinds.map((kind) => ({ kind, x: xs, y: xs.map((lr) => { const p = runPath(sweep.s, { optimizer: { ...defaultOptimizer, kind, lr, momentum: sweep.mu, weightDecay: sweep.wd }, schedule: sweep.schedule, steps: sweep.steps, start: sweep.start, noise: sweep.noise, seed: sweep.seed, clip: sweep.clip ? 1 : 0 }); return p.diverged ? NaN : Math.max(p.f[p.f.length - 1] - best, 1e-12); }) }));
  }, [sweep, best]);
  const gap = (p: Path) => Array.from(p.f, (v) => (Number.isFinite(v) ? Math.max(v - best, 1e-12) : NaN));
  const X = Array.from({ length: steps + 1 }, (_, i) => i);

  return (
    <Lab
      title="Optimization"
      lead="Release several optimizers from the same point and watch how each one travels downhill. They use the same update code that trains the networks in this lab."
      controls={<>
        <Group title="Surface">
          <Select label="Function" value={id} onChange={choose} options={[...SURFACES.map((q) => ({ value: q.id, label: q.label })), { value: 'custom', label: 'Your own formula' }]} />
          {def ? <p className="small muted">{def.about}</p> : <div className="stack tight"><label className="small" htmlFor="fxy">f(x, y)</label><input id="fxy" className="text" value={custom} spellCheck={false} aria-invalid={!!compiled.error} onChange={(e) => setCustom(e.target.value)} />{compiled.error && <Note kind="bad">{compiled.error}</Note>}</div>}
        </Group>
        <Group title="Optimizers">
          {OPTIMIZERS.map((o) => (
            <div key={o.value} className="stack tight">
              <Check label={<span className="row tight"><MarkerKey k={OPTIMIZERS.indexOf(o)} color={color(o.value)} />{o.label}</span>} checked={on[o.value]} onChange={(v) => setOn({ ...on, [o.value]: v })} />
              {on[o.value] && <Slider label="Learning rate" name={`${o.label} learning rate`} value={lrOf(o.value)} min={1e-4} max={3} log onChange={(v) => setLrs({ ...lrs, [o.value]: v })} />}
            </div>
          ))}
        </Group>
        <Group title="Run">
          <Slider label="Steps" value={steps} min={10} max={600} int onChange={(v) => { setSteps(v); setK(v); }} />
          <Select label="Learning-rate schedule" value={schedule} onChange={setSchedule} options={SCHEDULES} />
          <Slider label="Gradient noise" value={noise} min={0} max={5} step={0.05} onChange={setNoise} hint="Random error added to every gradient, as a small batch would." />
          <Level from="advanced">
            <Slider label="Momentum" value={mu} min={0} max={0.99} step={0.01} onChange={setMu} />
            <Slider label="Weight decay" value={wd} min={0} max={0.5} step={0.01} onChange={setWd} />
            <Check label="Clip gradients to length 1" checked={clip} onChange={setClip} />
            <Slider label="Seed for the noise" value={seed} min={1} max={50} int onChange={setSeed} />
          </Level>
        </Group>
      </>}
    >
      <div>{tabs}</div>
      <Panel title="Paths downhill" note="Click or drag to move the start. Darker water is lower. Each cross is a known minimum."
        actions={<>
          <Button size="sm" variant="primary" icon={playing ? 'pause' : 'play'} onClick={() => { if (at >= steps) setK(0); setPlaying(!playing); }}>{playing ? 'Pause' : 'Play'}</Button>
          <Button size="sm" onClick={() => { setPlaying(false); setK(Math.min(steps, at >= steps ? 1 : at + 1)); }}>One step</Button>
          <Button size="sm" onClick={() => { if (def) setStart(def.start); setLrs({}); }}>Reset</Button>
        </>}>
        <SurfaceMap values={values} rows={ROWS} cols={COLS} domain={domain} xLabel="x" yLabel="y" zLabel="f" label={`${def?.label ?? 'Custom function'} with ${paths.length} optimizer paths`} minima={def?.minima} aspect={0.62}
          start={start} onStart={(x, y) => { setStart([x, y]); setK(steps); }} upto={at / steps}
          paths={paths.map((q) => ({ key: q.value, name: q.label, color: color(q.value), k: OPTIMIZERS.findIndex((o) => o.value === q.value), x: q.p.x, y: q.p.y,
            vectors: vectors && at < steps && Number.isFinite(q.p.gx[at]) ? [{ dx: -q.p.gx[at], dy: -q.p.gy[at], kind: 'gradient' as const }, ...(q.p.mx[at] || q.p.my[at] ? [{ dx: -q.p.mx[at], dy: -q.p.my[at], kind: 'momentum' as const }] : [])] : undefined }))} />
        <Slider label="Step shown" value={at} min={0} max={steps} int onChange={(v) => { setPlaying(false); setK(v); }} />
        <div className="row small">
          <Check label="Show vectors before the last step" checked={vectors} onChange={setVectors} />
          <span className="muted">Solid arrow: downhill direction from the gradient. Dashed arrow: accumulated momentum. Lengths are compressed.</span>
        </div>
      </Panel>
      <Panel title="Distance above the best value" w={7}>
        {paths.length ? <LineChart height={250} logY xLabel="Step" yLabel="f − best value" title={def ? 'Straight lines on this scale mean a constant rate of improvement.' : 'Best value is the lowest one seen on the map or by any path.'} series={paths.map((q) => ({ name: q.label, color: color(q.value), x: X, y: gap(q.p) }))} refs={[{ axis: 'x', at, label: 'shown' }, { axis: 'y', at: target - best, label: '1% of start' }]} onPick={(x) => setK(Math.round(x))} /> : <Note>Tick at least one optimizer.</Note>}
      </Panel>
      <Panel title="Who got there" w={5} note={`Starting value ${fmt(f0)}. Success means staying below ${fmt(target)}.`}>
        <div className="scroll-x"><table className="data">
          <thead><tr><th>Optimizer</th><th className="n">f at step {at}</th><th className="n">Steps to 1%</th></tr></thead>
          <tbody>{paths.map((q) => { const n = stepsTo(q.p, target); return <tr key={q.value}><td><span className="row tight"><MarkerKey k={OPTIMIZERS.findIndex((o) => o.value === q.value)} color={color(q.value)} />{q.label}</span></td><td className="n">{Number.isFinite(q.p.f[at]) ? fmt(q.p.f[at]) : 'diverged'}</td><td className="n">{q.p.diverged ? 'never' : n ?? 'not yet'}</td></tr>; })}</tbody>
        </table></div>
        <p className="small muted" style={{ marginTop: 10 }}>This ranking holds for these learning rates and this start. Change either and it can flip.</p>
      </Panel>
      <Panel title="Curvature at the start" w={5} note="The two curvatures say how steep the bowl is along its steepest and shallowest directions.">
        <table className="data"><tbody>
          <tr><td>Largest curvature</td><td className="n">{fmt(cur.eig[0])}</td></tr>
          <tr><td>Smallest curvature</td><td className="n">{fmt(cur.eig[1])}</td></tr>
          <tr><td>Condition number</td><td className="n">{cur.eig[1] > 0 ? fmt(cur.eig[0] / cur.eig[1]) : 'not a bowl here'}</td></tr>
          <tr><td>Plain descent is unstable above</td><td className="n">{cur.eig[0] > 0 ? <>η = {fmt(2 / cur.eig[0])}</> : '–'}</td></tr>
        </tbody></table>
        <p className="small muted" style={{ marginTop: 10 }}>The limit 2 / curvature is exact for quadratics. Elsewhere it describes only the neighbourhood of the start.</p>
      </Panel>
      <Panel title="Update rules" w={7}>
        <div className="stack">{kinds.map((o) => <div key={o.value}><b>{o.label}</b><p className="small muted">{RULES[o.value].words}</p><Tex block>{RULES[o.value].tex}</Tex></div>)}</div>
      </Panel>
      <Level from="advanced">
        <Panel title="Sensitivity to the learning rate" w={7} note="Each point is a complete run with a different learning rate. A gap means the run diverged.">
          {sens && sens.length > 0 && <LineChart height={240} logX logY xLabel="Learning rate" yLabel={`f − best after ${steps} steps`} series={sens.map((q) => ({ name: OPTIMIZERS.find((o) => o.value === q.kind)!.label, color: color(q.kind), x: q.x, y: q.y, points: true }))} />}
        </Panel>
        <Panel title="Learning rate over time" w={5}>
          <LineChart height={240} xLabel="Step" yLabel="Learning rate" logY={kinds.length > 1} series={paths.map((q) => ({ name: q.label, color: color(q.value), x: X.slice(0, -1), y: Array.from(q.p.lr).slice(0, -1).map((v) => (v > 0 ? v : NaN)) }))} />
        </Panel>
      </Level>
    </Lab>
  );
}
