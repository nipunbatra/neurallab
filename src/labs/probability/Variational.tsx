import { useEffect, useMemo, useRef, useState } from 'react';
import { RNG } from '../../engine/rng';
import { MODE_SD, TARGETS, TARGET_DOMAIN as D, densityGrid, makeTarget, type Target, type TargetKind } from '../../prob/targets';
import { Vi, covOf, elbo, forwardKl, type Family, type Gauss2 } from '../../prob/vi';
import { Legend, LineChart } from '../../ui/charts';
import { Button, Check, Lab, Note, Panel, Select, Slider } from '../../ui/controls';
import { fmt, int } from '../../ui/format';
import { Tex } from '../../ui/math';
import { useColors } from '../../ui/theme';
import { ScalarMap, ellipse } from './plots';

const LIMIT = 4000;
const gap = (v: number) => fmt(Math.abs(v) < 1e-9 ? 0 : v);
const NAMES: Record<Family, string> = { meanfield: 'Mean field', full: 'Full covariance' };

/** KL(p ‖ q) by averaging log p − log q over exact draws from the target. */
function forwardGap(t: Target, q: Gauss2, draws: ArrayLike<number>): number {
  const l11 = Math.exp(q.a);
  const l22 = Math.exp(q.c);
  let s = 0;
  const n = draws.length / 2;
  for (let i = 0; i < n; i++) {
    const u = (draws[2 * i] - q.m[0]) / l11;
    const v = (draws[2 * i + 1] - q.m[1] - q.b * u) / l22;
    s += t.logp(draws[2 * i], draws[2 * i + 1]) + Math.log(2 * Math.PI) + q.a + q.c + 0.5 * (u * u + v * v);
  }
  return s / n;
}

export function Variational() {
  const c = useColors();
  const [kind, setKind] = useState<TargetKind>('gaussian');
  const [shape, setShape] = useState<Record<TargetKind, number>>({ gaussian: 0.9, banana: 0.5, bimodal: 1.6 });
  const [lr, setLr] = useState(0.03);
  const [samples, setSamples] = useState(8);
  const [seed, setSeed] = useState(1);
  const [start, setStart] = useState<[number, number]>([1.5, -2]);
  const [showForward, setShowForward] = useState(true);
  const [running, setRunning] = useState(false);
  const [, tick] = useState(0);
  const target = useMemo(() => makeTarget({ kind, shape: shape[kind] }), [kind, shape]);
  const make = () => (['meanfield', 'full'] as const).map((family) => new Vi(target, { family, lr, samples, seed, start, startSd: 0.4 }));
  const fits = useRef<Vi[]>([]);
  const key = JSON.stringify([kind, shape[kind], lr, samples, seed, start]);
  const built = useRef('');
  if (built.current !== key) { built.current = key; fits.current = make(); }
  const [mf, full] = fits.current;
  useEffect(() => {
    if (!running) return;
    let id = 0;
    const loop = () => { fits.current.forEach((f) => f.advance(3)); tick((v) => v + 1); if (fits.current[0].step >= LIMIT) setRunning(false); else id = requestAnimationFrame(loop); };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [running]);
  const advance = (n: number) => { fits.current.forEach((f) => f.advance(Math.min(n, LIMIT - f.step))); tick((v) => v + 1); };

  const dens = useMemo(() => densityGrid(target, 90), [target]);
  const draws = useMemo(() => { const r = new RNG(77); return Float64Array.from(Array.from({ length: 8000 }, () => target.sample(r)).flat()); }, [target]);
  const fwd = useMemo(() => forwardKl(target, 'full'), [target]);
  const info = TARGETS.find((t) => t.value === kind)!;
  const step = mf.step;
  const stride = Math.max(1, Math.floor(mf.history.length / 400));
  const xs = mf.history.map((_, i) => i).filter((i) => i % stride === 0 || i === mf.history.length - 1);
  const low = Math.max(-6, Math.min(...xs.map((i) => Math.min(mf.history[i], full.history[i]))));
  const rows: { name: string; q: Gauss2; color: string }[] = [
    { name: 'Mean field, reverse KL', q: mf.q, color: c.cat[1] }, { name: 'Full covariance, reverse KL', q: full.q, color: c.cat[2] }, { name: 'Full covariance, forward KL', q: fwd, color: c.cat[4] },
  ];
  const settled = step > 600;
  /** True when the fitted mean is nearer to a mode than to the midpoint. The modes lie at ±(shape, shape). */
  const one = (f: Vi) => Math.abs(f.q.m[0] + f.q.m[1]) / 2 > shape.bimodal / 2;
  const ratio = covOf(mf.q)[0] / target.cov[0];

  return (
    <Lab
      title="Variational inference" lead="Replace a hard distribution with the closest Gaussian. What closest means, and what the Gaussian is allowed to look like, decide what gets lost."
      controls={<div className="stack">
        <div className="row tight"><Button variant="primary" icon={running ? 'pause' : 'play'} disabled={step >= LIMIT} onClick={() => setRunning(!running)}>{running ? 'Pause' : 'Fit'}</Button><Button icon="step" aria-label="One gradient step" onClick={() => { setRunning(false); advance(1); }} /><Button icon="reset" aria-label="Start again" onClick={() => { setRunning(false); fits.current = make(); tick((v) => v + 1); }} /></div>
        <Button size="sm" disabled={step >= LIMIT} onClick={() => advance(1000)}>Take 1000 steps at once</Button>
        <Select<TargetKind> label="Target" value={kind} options={TARGETS} onChange={setKind} hint={info.about} />
        <Slider label={info.shape} value={shape[kind]} min={info.min} max={info.max} step={0.01} onChange={(v) => setShape({ ...shape, [kind]: v })} />
        <Slider label="Learning rate" value={lr} min={0.002} max={0.3} log onChange={setLr} hint="Shrinks slowly during the fit, so gradient noise dies away." />
        <Slider label="Draws per gradient" value={samples} min={1} max={128} log int onChange={setSamples} hint="Fewer draws give a noisier gradient, still correct on average." />
        <Slider label="Seed" value={seed} min={0} max={99} int onChange={setSeed} />
        <Check label="Show the forward KL solution" checked={showForward} onChange={setShowForward} />
      </div>}
    >
      <Panel w={7} title="Target and approximations" note="Click to move the starting point. Rings are one and two standard deviations.">
        <ScalarMap
          domain={D} aspect={0.88} label={`${info.label} with fitted Gaussians after ${step} steps`} xName="z₁" yName="z₂" cursor="crosshair" layer={{ data: dens, cols: 90, domain: D, lo: 0 }} overlayKey={[step, key, showForward]}
          onPointer={(e) => { if (e.type === 'down') { setRunning(false); setStart([+e.x.toFixed(2), +e.y.toFixed(2)]); } }}
          overlay={(ctx, sx, sy) => {
            [mf, full].forEach((f, i) => {
              ctx.beginPath(); for (const q of f.trail) ctx.lineTo(sx(q.m[0]), sy(q.m[1]));
              ctx.strokeStyle = c.cat[1 + i]; ctx.globalAlpha = 0.7; ctx.lineWidth = 1.5; ctx.stroke(); ctx.globalAlpha = 1;
            });
            for (const { q, color, name } of rows) {
              if (name.includes('forward') && !showForward) continue;
              for (const k of [1, 2]) ellipse(ctx, sx, sy, q.m, covOf(q), k, { stroke: color, width: 2.2, halo: c.panel, dash: name.includes('forward') ? [6, 4] : [] });
            }
          }}
        />
        <div style={{ marginTop: 8 }}><Legend items={rows.filter((r) => showForward || !r.name.includes('forward')).map((r) => ({ name: r.name, color: r.color, dash: r.name.includes('forward') }))} /></div>
      </Panel>
      <Panel w={5} title="Evidence lower bound" note="These targets are normalised, so the log evidence is exactly 0 and the gap below it is the reverse KL.">
        <LineChart height={220} xLabel="Gradient step" yLabel="ELBO" yDomain={[low * 1.04 - 0.02, 0.12]} refs={[{ axis: 'y', at: 0, label: 'log evidence' }]} series={[mf, full].map((f, i) => ({ name: NAMES[f.cfg.family], x: xs, y: xs.map((j) => Math.max(low, f.history[j])), color: c.cat[1 + i] }))} />
        <p className="small muted" style={{ marginTop: 6 }}>Step {int(step)}. Estimated with the same 4096 draws at every step, so the curve is comparable but can sit a little off the exact value.</p>
      </Panel>
      <Panel w={7} title="What each fit gets wrong">
        <div className="scroll-x"><table className="data">
          <thead><tr><th>Approximation</th><th className="n">sd of z₁</th><th className="n">sd of z₂</th><th className="n">Correlation</th><th className="n">KL(q‖p)</th><th className="n">KL(p‖q)</th></tr></thead>
          <tbody>
            <tr><td>Target, exact</td><td className="n">{fmt(Math.sqrt(target.cov[0]))}</td><td className="n">{fmt(Math.sqrt(target.cov[2]))}</td><td className="n">{fmt(target.cov[1] / Math.sqrt(target.cov[0] * target.cov[2]))}</td><td className="n">0</td><td className="n">0</td></tr>
            {rows.map((r) => { const v = covOf(r.q); return <tr key={r.name}><td>{r.name}</td><td className="n">{fmt(Math.sqrt(v[0]))}</td><td className="n">{fmt(Math.sqrt(v[2]))}</td><td className="n">{fmt(v[1] / Math.sqrt(v[0] * v[2]))}</td><td className="n">{gap(-elbo(target, r.q, FIXED))}</td><td className="n">{gap(forwardGap(target, r.q, draws))}</td></tr>; })}
          </tbody>
        </table></div>
        <div style={{ marginTop: 10 }}>
          {!settled ? <p className="small muted">Run the fit for several hundred steps before reading this table.</p>
            : kind === 'gaussian' ? <Note>{`Mean field keeps ${fmt(100 * ratio, 2)}% of the true variance of z₁. At the exact optimum it is 1 − ρ² = ${fmt(100 * (1 - shape.gaussian ** 2), 2)}%, and noisy gradients leave the fit close to that.`}</Note>
              : kind === 'bimodal' ? <Note>{shape.bimodal * Math.SQRT2 <= MODE_SD ? 'At this distance the two bumps merge into one mode, so every fit covers all of it. Move the modes apart to see the two directions of KL disagree.' : <>{one(mf) ? 'The mean-field fit sits on one mode and ignores the other, because the reverse KL punishes mass where the target has none.' : 'The modes are close enough here for the mean-field fit to straddle both.'} The forward KL punishes missing mass, so it covers both modes and the space between them.</>}</Note>
                : <Note>{shape.banana < 0.1 ? 'With almost no curvature the target is itself nearly Gaussian, so both kinds of fit can match it. Raise the curvature to see them differ.' : 'No Gaussian can bend. The reverse KL fit stays inside the thick part of the curve, and the forward KL fit spreads over all of it.'}</Note>}
          {settled && full.history[step] < mf.history[step] - 0.05 && <div style={{ marginTop: 8 }}><Note kind="warn">The full-covariance fit is worse here even though it could copy the mean-field one. It climbed to a local optimum. Click elsewhere on the map to start again.</Note></div>}
        </div>
      </Panel>
      <Panel w={5} title="The arithmetic">
        <Tex block>{`\\log p(x) = \\text{ELBO} + \\mathrm{KL}(q \\,\\|\\, p)`}</Tex>
        <Tex block>{`\\text{ELBO} = \\mathbb E_q[\\log p(x,z)] + \\mathrm H[q]`}</Tex>
        <Tex block>{`z = m + L\\varepsilon, \\quad \\varepsilon \\sim \\mathcal N(0, I)`}</Tex>
        <Tex block>{`\\nabla\\,\\text{ELBO} = \\mathbb E_\\varepsilon\\!\\left[\\nabla \\log p(x, m + L\\varepsilon)\\right] + \\nabla \\mathrm H[q]`}</Tex>
        <p className="small muted">Writing the sample as a function of m and L lets the gradient pass through it. Mean field forces L to be diagonal.</p>
      </Panel>
    </Lab>
  );
}

const FIXED = (() => { const r = new RNG(4242); return Float64Array.from({ length: 8000 }, () => r.normal()); })();
