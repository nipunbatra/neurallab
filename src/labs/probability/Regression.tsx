import { useMemo, useRef, useState } from 'react';
import { RNG } from '../../engine/rng';
import { basisSize, design, fitBlr, type Basis, type BasisKind } from '../../prob/blr';
import { Bars, Legend, LineChart } from '../../ui/charts';
import { Button, Check, Lab, Panel, Segmented, Slider, Stats } from '../../ui/controls';
import { fmt } from '../../ui/format';
import { Tex } from '../../ui/math';
import { CurvePlot, type Curve } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { ScalarMap, editPoints, ellipse, linspace, type XY } from './plots';

const D = { x0: -4, x1: 4, y0: -3.5, y1: 3.5 };
/** Equal units on both axes for a plot whose height is 0.84 of its width. */
const frame = (x: number, y: number, r: number) => ({ x0: x - r, x1: x + r, y0: y - 0.84 * r, y1: y + 0.84 * r });
const grid = linspace(D.x0, D.x1, 161);

const START: XY[] = [[-2.6, -1.1], [-1.9, -0.9], [-1.2, -0.2], [0.4, 0.5], [1.1, 0.8]].map(([x, y]) => ({ x, y }));

export function Regression() {
  const c = useColors();
  const [kind, setKind] = useState<BasisKind>('line');
  const [size, setSize] = useState({ poly: 5, rbf: 8 });
  const [width, setWidth] = useState(1);
  const [priorSd, setPrior] = useState(1);
  const [sigma, setSigma] = useState(0.3);
  const [pts, setPts] = useState<XY[]>(START);
  const [draws, setDraws] = useState(6);
  const [seed, setSeed] = useState(1);
  const [erase, setErase] = useState(false);
  const [zoom, setZoom] = useState(false);
  const drag = useRef<number | null>(null);
  const basis: Basis = { kind, size: kind === 'poly' ? size.poly : kind === 'rbf' ? size.rbf : 1, width, lo: D.x0, hi: D.x1 };
  const x = useMemo(() => pts.map((p) => p.x), [pts]);
  const y = useMemo(() => pts.map((p) => p.y), [pts]);
  const key = JSON.stringify(basis);
  const post = useMemo(() => fitBlr(basis, x, y, priorSd, sigma), [key, x, y, priorSd, sigma]);
  const pred = useMemo(() => post.predict(grid), [post]);

  const samples = useMemo(() => {
    const r = new RNG(seed);
    return Array.from({ length: draws }, () => post.sample(r));
  }, [post, draws, seed]);
  const curves = useMemo<Curve[]>(() => {
    const P = design(basis, grid);
    const n = basisSize(basis);
    const total = pred.epistemic.map((v) => 2 * Math.sqrt(v + sigma * sigma));
    return [
      { name: 'Posterior mean', x: grid, y: pred.mean, color: c.ink, width: 2.8, bands: [{ half: total, opacity: 0.2, color: c.cat[1] }, { half: pred.epistemic.map((v) => 2 * Math.sqrt(v)), opacity: 0.4, color: c.cat[2] }] },
      ...samples.map((w) => ({ name: 'Functions drawn from the posterior', x: grid, y: grid.map((_, i) => { let s = 0; for (let j = 0; j < n; j++) s += P[i * n + j] * w[j]; return s; }), color: c.cat[2], width: 1.3, alpha: 0.75 })),
    ];
  }, [pred, samples, sigma, key, c]);

  const evidence = useMemo(() => {
    if (kind === 'line') return null;
    const sizes = Array.from({ length: kind === 'poly' ? 11 : 15 }, (_, i) => i + (kind === 'poly' ? 0 : 1));
    return { sizes, fits: sizes.map((s) => fitBlr({ ...basis, size: s }, x, y, priorSd, sigma)) };
  }, [key, x, y, priorSd, sigma]);
  const best = evidence ? evidence.sizes[evidence.fits.reduce((b, f, i) => (f.logEvidence > evidence.fits[b].logEvidence ? i : b), 0)] : 0;

  return (
    <Lab
      title="Bayesian linear regression" lead="The model is linear in its weights, so the posterior over them has a closed form. Every click below recomputes it exactly."
      controls={<div className="stack">
        <Segmented<BasisKind> label="Basis" fill value={kind} onChange={setKind} options={[{ value: 'line', label: 'Line' }, { value: 'poly', label: 'Polynomial' }, { value: 'rbf', label: 'Bumps' }]} />
        {kind === 'poly' && <Slider label="Degree" value={size.poly} min={0} max={10} int onChange={(poly) => setSize({ ...size, poly })} />}
        {kind === 'rbf' && <><Slider label="Number of bumps" value={size.rbf} min={1} max={15} int onChange={(rbf) => setSize({ ...size, rbf })} /><Slider label="Bump width" value={width} min={0.2} max={3} step={0.05} onChange={setWidth} /></>}
        <Slider label="Prior standard deviation of weights" value={priorSd} min={0.05} max={10} log onChange={setPrior} />
        <Slider label="Noise standard deviation" value={sigma} min={0.02} max={2} log onChange={setSigma} />
        <Slider label="Functions to draw" value={draws} min={0} max={20} int onChange={setDraws} />
        <div className="row tight"><Button size="sm" onClick={() => setSeed(seed + 1)}>Draw again</Button><Button size="sm" onClick={() => setPts([])}>Clear points</Button><Button size="sm" onClick={() => setPts(START)}>Example points</Button></div>
        <Check label="Click removes points" checked={erase} onChange={setErase} />
      </div>}
    >
      <Panel w={7} title="Data space" note="Click to add an observation, drag to move it. Alt-click removes it.">
        <CurvePlot domain={D} curves={curves} points={pts.map((p) => ({ ...p, color: c.ink }))} height={360} xName="x" yName="y" label={`Bayesian regression with ${pts.length} observations`} legend={false} onPointer={editPoints(pts, setPts, drag, D, (a, b) => ({ x: a, y: b }), erase)} />
        <div className="row" style={{ marginTop: 8 }}>
          <Legend items={[{ name: 'Posterior mean', color: c.ink }, ...(draws ? [{ name: 'Functions drawn from the posterior', color: c.cat[2] }] : [])]} />
          <Legend shape="box" items={[{ name: 'Epistemic, ± 2 sd', color: c.cat[2] }, { name: 'With noise added, ± 2 sd', color: c.cat[1] }]} />
        </div>
      </Panel>
      {kind === 'line' ? (
        <Panel w={5} title="Weight space" actions={<Button size="sm" pressed={zoom} onClick={() => setZoom(!zoom)}>Zoom to posterior</Button>} note="Every point here is one line in data space. Rings hold 39% and 86% of the probability.">
          <ScalarMap
            domain={zoom ? frame(post.mean[0], post.mean[1], 3.2 * Math.sqrt(Math.max(post.cov[0], post.cov[3]))) : frame(0, 0, 2.9)} aspect={0.84} label={`Posterior over intercept ${fmt(post.mean[0])} and slope ${fmt(post.mean[1])}`} xName="intercept" yName="slope" points={samples.map((w) => ({ x: w[0], y: w[1], k: 2 }))}
            overlayKey={[post, priorSd, zoom]}
            overlay={(ctx, sx, sy) => {
              for (const k of [1, 2]) ellipse(ctx, sx, sy, [0, 0], [priorSd ** 2, 0, priorSd ** 2], k, { stroke: c.cat[0], dash: [6, 4], width: 1.8 });
              for (const k of [2, 1]) ellipse(ctx, sx, sy, post.mean, [post.cov[0], post.cov[1], post.cov[3]], k, { stroke: c.cat[2], fill: c.cat[2], width: 2.2 });
            }}
          />
          <div style={{ marginTop: 8 }}><Legend items={[{ name: 'Prior', color: c.cat[0], dash: true }, { name: 'Posterior, with the drawn lines as points', color: c.cat[2] }]} /></div>
        </Panel>
      ) : (
        <Panel w={5} title="Posterior weights" note="Mean of each weight. The dark line spans one posterior standard deviation each way.">
          <Bars signed items={Array.from(post.mean, (v, i) => ({ key: String(i), label: i === 0 ? 'constant' : kind === 'poly' ? `power ${i}` : `bump ${i}`, value: v, sd: Math.sqrt(post.cov[i * post.D + i]), color: c.cat[2] }))} />
        </Panel>
      )}
      <Panel w={evidence ? 6 : 7} title="Two sources of uncertainty" note="Epistemic uncertainty shrinks where you add data. Aleatoric uncertainty is the assumed noise, and no amount of data removes it.">
        <LineChart height={200} xLabel="x" yLabel="Standard deviation" yDomain={[0, Math.max(...pred.epistemic.map((v) => Math.sqrt(v + sigma * sigma))) * 1.08]} series={[
          { name: 'Epistemic', x: grid, y: pred.epistemic.map(Math.sqrt), color: c.cat[2] }, { name: 'Aleatoric', x: grid, y: grid.map(() => sigma), color: c.cat[1] }, { name: 'Total', x: grid, y: pred.epistemic.map((v) => Math.sqrt(v + sigma * sigma)), color: c.ink },
        ]} />
      </Panel>
      {evidence ? (
        <Panel w={6} title="Evidence picks the size" note={`On these points the evidence is highest for ${kind === 'poly' ? `degree ${best}` : `${best} bump${best === 1 ? '' : 's'}`}. It rewards fit and charges for flexibility the data did not need.`}>
          <LineChart height={200} xLabel={kind === 'poly' ? 'Degree' : 'Number of bumps'} yLabel="Log probability" onPick={(v) => setSize({ ...size, [kind]: v })} series={[
            { name: 'Log evidence', x: evidence.sizes, y: evidence.fits.map((f) => f.logEvidence), color: c.ink, points: true }, { name: 'Fit at the posterior mean', x: evidence.sizes, y: evidence.fits.map((f) => f.fit), color: c.cat[0] },
          ]} refs={[{ axis: 'x', at: basis.size, label: 'current' }]} />
        </Panel>
      ) : (
        <Panel w={5} title="This fit">
          <Stats items={[{ label: 'Log evidence', value: fmt(post.logEvidence) }, { label: 'Fit part', value: fmt(post.fit) }, { label: 'Complexity part', value: fmt(post.penalty) }]} />
          <div style={{ marginTop: 10 }}><Tex block>{`S^{-1} = \\tfrac{1}{s^2} I + \\tfrac{1}{\\sigma^2}\\Phi^\\top\\Phi, \\quad m = \\tfrac{1}{\\sigma^2} S\\,\\Phi^\\top y`}</Tex><Tex block>{`\\operatorname{Var}[y_*] = \\underbrace{\\sigma^2}_{\\text{aleatoric}} + \\underbrace{\\phi_*^\\top S\\,\\phi_*}_{\\text{epistemic}}`}</Tex></div>
        </Panel>
      )}
      {kind !== 'line' && <Panel title="The arithmetic"><Tex block>{`S^{-1} = \\tfrac{1}{s^2} I + \\tfrac{1}{\\sigma^2}\\Phi^\\top\\Phi, \\qquad m = \\tfrac{1}{\\sigma^2} S\\,\\Phi^\\top y, \\qquad \\operatorname{Var}[y_*] = \\underbrace{\\sigma^2}_{\\text{aleatoric}} + \\underbrace{\\phi_*^\\top S\\,\\phi_*}_{\\text{epistemic}}`}</Tex>{kind === 'rbf' && <p className="small muted">Bumps fade to zero away from their centres, so outside their range this model grows falsely sure. A Gaussian process does not have that flaw.</p>}</Panel>}
    </Lab>
  );
}
