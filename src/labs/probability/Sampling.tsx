import { useEffect, useMemo, useRef, useState } from 'react';
import { RNG } from '../../engine/rng';
import { autocorrelation, effectiveSampleSize, monteCarloError, move, splitRhat, type Move, type SamplerKind } from '../../prob/mcmc';
import { TARGETS, TARGET_DOMAIN as D, densityGrid, makeTarget, type TargetKind } from '../../prob/targets';
import { Legend, LineChart } from '../../ui/charts';
import { Button, Lab, Note, Panel, Segmented, Select, Slider, Stats } from '../../ui/controls';
import { fmt, int, pct } from '../../ui/format';
import { Tex } from '../../ui/math';
import { useColors } from '../../ui/theme';
import { ScalarMap } from './plots';

const STARTS: [number, number][] = [[-3, 3], [3, 3], [3, -3], [-3, -3]];
const MAX = 20000;
interface Chain { x: [number, number]; r: RNG; xs: number[]; ys: number[]; accepted: number; last: Move | null }
const fresh = (seed: number): Chain[] => STARTS.map((s, i) => ({ x: s, r: new RNG(seed * 100 + i), xs: [], ys: [], accepted: 0, last: null }));

export function Sampling() {
  const [tab, setTab] = useState<'mcmc' | 'plain'>('mcmc');
  const pick = <Segmented label="Method" fill value={tab} onChange={setTab} options={[{ value: 'mcmc', label: 'Chains' }, { value: 'plain', label: 'Integration' }]} />;
  return tab === 'mcmc' ? <Chains pick={pick} /> : <Integration pick={pick} />;
}

function Chains({ pick }: { pick: React.ReactNode }) {
  const c = useColors();
  const [kind, setKind] = useState<TargetKind>('gaussian');
  const [shape, setShape] = useState<Record<TargetKind, number>>({ gaussian: 0.9, banana: 0.5, bimodal: 1.6 });
  const [sampler, setSampler] = useState<SamplerKind>('mh');
  const [scale, setScale] = useState(0.8);
  const [eps, setEps] = useState(0.2);
  const [steps, setSteps] = useState(10);
  const [warm, setWarm] = useState(100);
  const [seed, setSeed] = useState(1);
  const [running, setRunning] = useState(false);
  const [, tick] = useState(0);
  const chains = useRef<Chain[]>(fresh(seed));
  const used: SamplerKind = sampler === 'gibbs' && kind !== 'gaussian' ? 'mh' : sampler;
  const target = useMemo(() => makeTarget({ kind, shape: shape[kind] }), [kind, shape]);
  const cfg = { kind: used, scale, eps, steps };
  const dens = useMemo(() => densityGrid(target, 90), [target]);
  const reset = () => { chains.current = fresh(seed); tick((v) => v + 1); };
  useEffect(() => { reset(); }, [target, used, scale, eps, steps, seed]);
  const advance = (n: number) => {
    for (const q of chains.current) for (let i = 0; i < n && q.xs.length < MAX; i++) {
      const m = move(target, cfg, q.x, q.r);
      q.x = m.x; q.last = m; q.xs.push(m.x[0]); q.ys.push(m.x[1]);
      if (m.accepted) q.accepted++;
    }
    tick((v) => v + 1);
  };
  useEffect(() => {
    if (!running) return;
    let id = 0;
    const loop = () => { advance(8); if (chains.current[0].xs.length >= MAX) setRunning(false); else id = requestAnimationFrame(loop); };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [running, target, used, scale, eps, steps]);

  const n = chains.current[0].xs.length;
  const cut = Math.min(warm, n);
  const kept = chains.current.map((q) => ({ x: q.xs.slice(cut), y: q.ys.slice(cut) }));
  const usable = n - cut >= 20;
  const stat = (k: 'x' | 'y') => {
    const all = kept.flatMap((q) => q[k]);
    const m = all.reduce((a, b) => a + b, 0) / all.length;
    return { mean: m, sd: Math.sqrt(all.reduce((a, b) => a + (b - m) ** 2, 0) / all.length), ess: effectiveSampleSize(kept.map((q) => q[k])), rhat: splitRhat(kept.map((q) => q[k])) };
  };
  const sx = usable ? stat('x') : null;
  const sy = usable ? stat('y') : null;
  const acc = chains.current.reduce((s, q) => s + q.accepted, 0) / Math.max(1, 4 * n);
  const acf = useMemo(() => (usable ? kept.map((q) => autocorrelation(q.x, 60)) : []), [n, cut]);
  const info = TARGETS.find((t) => t.value === kind)!;
  const trace = 600;
  const worth = sx && sy ? Math.min(sx.ess, sy.ess) : 0;
  const bad = sx && sy && Math.max(sx.rhat, sy.rhat) > 1.05;

  return (
    <Lab
      title="Monte Carlo" lead="Four chains start in the four corners. If they agree after the warm-up, that is evidence, not proof, that they have found the target."
      controls={<div className="stack">
        {pick}
        <div className="row tight"><Button variant="primary" icon={running ? 'pause' : 'play'} onClick={() => setRunning(!running)}>{running ? 'Pause' : 'Run'}</Button><Button icon="step" aria-label="One transition" onClick={() => { setRunning(false); advance(1); }} /><Button icon="reset" aria-label="Start again" onClick={() => { setRunning(false); reset(); }} /></div>
        <Button size="sm" onClick={() => advance(1000)} disabled={n >= MAX}>Run 1000 at once</Button>
        <Select<TargetKind> label="Target" value={kind} options={TARGETS} onChange={setKind} hint={info.about} />
        <Slider label={info.shape} value={shape[kind]} min={info.min} max={info.max} step={0.01} onChange={(v) => setShape({ ...shape, [kind]: v })} />
        <Select<SamplerKind> label="Sampler" value={used} onChange={setSampler} options={[{ value: 'mh', label: 'Random-walk Metropolis' }, { value: 'hmc', label: 'Hamiltonian Monte Carlo' }, ...(kind === 'gaussian' ? [{ value: 'gibbs' as const, label: 'Gibbs' }] : [])]} hint={kind !== 'gaussian' ? 'Gibbs needs exact conditionals, which only the Gaussian target has here.' : undefined} />
        {used === 'mh' && <Slider label="Proposal width" value={scale} min={0.02} max={8} log onChange={setScale} />}
        {used === 'hmc' && <><Slider label="Leapfrog step size" value={eps} min={0.01} max={1.5} log onChange={setEps} /><Slider label="Leapfrog steps" value={steps} min={1} max={50} int onChange={setSteps} /></>}
        <Slider label="Warm-up to discard" value={warm} min={0} max={1000} int onChange={setWarm} />
        <Slider label="Seed" value={seed} min={0} max={99} int onChange={setSeed} />
      </div>}
    >
      <Panel w={6} title="Target and chains" note={used === 'hmc' ? 'The lines are the latest leapfrog paths. A hollow end point was rejected.' : used === 'gibbs' ? 'Each transition moves along one axis, then the other.' : 'The line ends at the latest proposal. A hollow end point was rejected.'}>
        <ScalarMap
          domain={D} aspect={0.92} label={`${info.label} with ${4 * n} samples`} xName="x₁" yName="x₂" layer={{ data: dens, cols: 90, domain: D, lo: 0 }} overlayKey={[n, dens, cut]}
          overlay={(ctx, X, Y) => {
            chains.current.forEach((q, i) => {
              ctx.fillStyle = c.cat[i]; ctx.globalAlpha = 0.65;
              for (let j = Math.max(cut, n - 700); j < n; j++) { ctx.beginPath(); ctx.arc(X(q.xs[j]), Y(q.ys[j]), 1.7, 0, 7); ctx.fill(); }
              ctx.globalAlpha = 1;
              const m = q.last;
              if (!m) { ctx.beginPath(); ctx.arc(X(q.x[0]), Y(q.x[1]), 5, 0, 7); ctx.fill(); ctx.strokeStyle = c.panel; ctx.lineWidth = 1.5; ctx.stroke(); return; }
              const from: [number, number] = m.path ? m.path[0] : n > 1 ? [q.xs[n - 2], q.ys[n - 2]] : STARTS[i];
              ctx.beginPath();
              for (const p of m.path ?? [from, m.proposal]) ctx.lineTo(X(p[0]), Y(p[1]));
              ctx.strokeStyle = c.panel; ctx.lineWidth = 4.5; ctx.stroke(); ctx.strokeStyle = c.cat[i]; ctx.lineWidth = 2.2; ctx.stroke();
              ctx.beginPath(); ctx.arc(X(m.proposal[0]), Y(m.proposal[1]), 5, 0, 7); ctx.fillStyle = m.accepted ? c.cat[i] : c.panel; ctx.fill(); ctx.strokeStyle = m.accepted ? c.panel : c.cat[i]; ctx.lineWidth = 2; ctx.stroke();
            });
          }}
        />
        <div style={{ marginTop: 8 }}><Legend shape="dot" items={STARTS.map((_, i) => ({ name: `Chain ${i + 1}`, color: c.cat[i] }))} /></div>
      </Panel>
      <Panel w={6} title="Can this run be trusted?">
        <Stats items={[{ label: 'Draws per chain', value: int(n) }, { label: used === 'gibbs' ? 'Accepted, always' : 'Accepted', value: n ? pct(acc, 0) : '–' }, { label: 'Kept', value: int(4 * (n - cut)) }]} />
        <table className="data" style={{ marginTop: 10 }}>
          <thead><tr><th /><th className="n">x₁</th><th className="n">x₂</th></tr></thead>
          <tbody>
            <tr><td>Mean, exact value 0</td><td className="n">{fmt(sx?.mean)}</td><td className="n">{fmt(sy?.mean)}</td></tr>
            <tr><td>Standard deviation</td><td className="n">{fmt(sx?.sd)}</td><td className="n">{fmt(sy?.sd)}</td></tr>
            <tr><td>Exact standard deviation</td><td className="n">{fmt(Math.sqrt(target.cov[0]))}</td><td className="n">{fmt(Math.sqrt(target.cov[2]))}</td></tr>
            <tr><td>Effective sample size</td><td className="n">{sx ? int(sx.ess) : '–'}</td><td className="n">{sy ? int(sy.ess) : '–'}</td></tr>
            <tr><td>Split R-hat</td><td className="n">{fmt(sx?.rhat)}</td><td className="n">{fmt(sy?.rhat)}</td></tr>
          </tbody>
        </table>
        <div style={{ marginTop: 10 }}>
          {!usable ? <p className="small muted">Run the chains past the warm-up to see diagnostics.</p> : bad ? <Note kind="warn">R-hat is above 1.05, so the chains still disagree. {kind === 'bimodal' ? 'Each may be stuck in one mode.' : 'Run longer or change the step size.'}</Note>
            : worth < 400 ? <Note>The chains roughly agree, but {int(4 * (n - cut))} draws are worth only about {int(worth)} independent ones. A common minimum is 400.</Note>
              : <Note kind="good">The chains agree, and {int(4 * (n - cut))} draws are worth about {int(worth)} independent ones.</Note>}
          {used !== 'gibbs' && n > 200 && acc < 0.1 && <div style={{ marginTop: 8 }}><Note kind="warn">Most proposals are rejected. Use smaller steps.</Note></div>}
          {used === 'mh' && n > 200 && acc > 0.85 && <div style={{ marginTop: 8 }}><Note kind="warn">Nearly every proposal is accepted because the steps are tiny, so the chain crawls. Use wider proposals.</Note></div>}
        </div>
      </Panel>
      <Panel w={7} title="Trace of x₁" note={`The last ${trace} draws of each chain. Healthy chains overlap and show no drift.`}>
        <LineChart height={200} xLabel="Draw" yLabel="x₁" series={chains.current.map((q, i) => ({ name: `Chain ${i + 1}`, x: q.xs.slice(-trace).map((_, j) => Math.max(0, n - trace) + j + 1), y: q.xs.slice(-trace), color: c.cat[i], width: 1.3 }))} yDomain={[-4.5, 4.5]} table={false} refs={cut > n - trace && cut > 0 && cut < n ? [{ axis: 'x', at: cut, label: 'warm-up ends' }] : []} />
      </Panel>
      <Panel w={5} title="Memory in the chain" note="Correlation between x₁ now and x₁ some draws later. Faster decay means more information per draw.">
        <LineChart height={200} xLabel="Lag" yLabel="Autocorrelation" yDomain={[-0.3, 1.03]} series={acf.map((v, i) => ({ name: `Chain ${i + 1}`, x: Array.from(v, (_, j) => j), y: v, color: c.cat[i] }))} />
      </Panel>
      <Panel title="The arithmetic">
        {used === 'hmc' ? <><Tex block>{`H(q,p) = -\\log \\pi(q) + \\tfrac12\\lVert p\\rVert^2, \\quad p_{\\text{accept}} = \\min(1, e^{-\\Delta H})`}</Tex><p className="small muted">The last trajectories changed H by {chains.current.map((q) => fmt(q.last?.dH)).join(', ')}. An exact integrator would give zero and accept everything.</p></>
          : used === 'gibbs' ? <Tex block>{`x_1 \\mid x_2 \\sim \\mathcal N\\!\\left(\\rho x_2,\\; \\sigma^2(1-\\rho^2)\\right), \\qquad x_2 \\mid x_1 \\sim \\mathcal N\\!\\left(\\rho x_1,\\; \\sigma^2(1-\\rho^2)\\right)`}</Tex>
            : <Tex block>{`x' = x + s\\,\\varepsilon, \\qquad p_{\\text{accept}} = \\min\\!\\left(1, \\frac{\\pi(x')}{\\pi(x)}\\right)`}</Tex>}
      </Panel>
    </Lab>
  );
}

const SIZES = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000];
function Integration({ pick }: { pick: React.ReactNode }) {
  const c = useColors();
  const [radius, setRadius] = useState(1);
  const [n, setN] = useState(500);
  const [seed, setSeed] = useState(1);
  const truth = (Math.PI * radius * radius) / 4;
  const pts = useMemo(() => { const r = new RNG(seed); return Array.from({ length: n }, () => ({ x: r.uniform(-1, 1), y: r.uniform(-1, 1) })); }, [n, seed]);
  const inside = pts.filter((p) => p.x * p.x + p.y * p.y < radius * radius).length;
  const est = inside / n;
  const err = useMemo(() => monteCarloError((r) => r.uniform(-1, 1) ** 2 + r.uniform(-1, 1) ** 2 < radius * radius, truth, SIZES, 100, seed), [radius, seed]);
  return (
    <Lab
      title="Monte Carlo" lead="Throw points at a square and count how many land in the disc. The error falls with the square root of the number of points, in any number of dimensions."
      controls={<div className="stack">
        {pick}
        <Slider label="Points" value={n} min={10} max={5000} log int onChange={setN} />
        <Slider label="Disc radius" value={radius} min={0.2} max={1} step={0.01} onChange={setRadius} />
        <Slider label="Seed" value={seed} min={0} max={99} int onChange={setSeed} />
      </div>}
    >
      <Panel w={5} title="Points in the square">
        <ScalarMap domain={{ x0: -1, x1: 1, y0: -1, y1: 1 }} label={`${inside} of ${n} points inside`} points={pts.map((p) => ({ ...p, k: p.x * p.x + p.y * p.y < radius * radius ? 1 : 0 }))} radius={n > 1500 ? 1.4 : 2.4} overlayKey={radius} overlay={(ctx, sx, sy) => { ctx.fillStyle = c.sunk; ctx.fillRect(sx(-1), 0, sx(1) - sx(-1), sy(-1)); ctx.beginPath(); ctx.arc(sx(0), sy(0), sx(radius) - sx(0), 0, 7); ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.6; ctx.stroke(); }} />
      </Panel>
      <Panel w={7} title="Error against sample size" note="Root-mean-square error of the estimated share over 100 repeats, beside the theoretical line.">
        <LineChart height={240} logX logY xLabel="Points" yLabel="RMS error" series={[{ name: 'Measured', x: SIZES, y: err.map((e) => e.rmse), color: c.cat[2], points: true }, { name: 'Theory, √(p(1 − p)/n)', x: SIZES, y: SIZES.map((m) => Math.sqrt((truth * (1 - truth)) / m)), color: c.ink, dash: true }]} />
        <Stats items={[{ label: 'Estimated share', value: fmt(est, 4) }, { label: 'Exact share', value: fmt(truth, 4) }, { label: 'Standard error', value: fmt(Math.sqrt((est * (1 - est)) / n), 4) }, ...(radius === 1 ? [{ label: 'Estimate of π', value: fmt(4 * est, 4) }] : [])]} />
      </Panel>
    </Lab>
  );
}
