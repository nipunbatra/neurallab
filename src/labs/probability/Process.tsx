import { useMemo, useRef, useState } from 'react';
import { RNG } from '../../engine/rng';
import { GP_KERNELS, evidenceSurface, gpFit, gpKernel, gpMatrix, gpOptimise, normals, sampleGaussian, type GpKind, type GpSpec, type Part } from '../../prob/gp';
import { Legend, LineChart } from '../../ui/charts';
import { Button, Check, Group, Lab, Note, Panel, Segmented, Select, Slider, Stats } from '../../ui/controls';
import { fmt } from '../../ui/format';
import { Tex } from '../../ui/math';
import { CurvePlot, Heatmap, ScaleKey, type Curve } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { ScalarMap, editPoints, linspace, type XY } from './plots';

const D = { x0: -5, x1: 5, y0: -3.2, y1: 3.2 };
const S = { x0: -1, x1: 1.2, y0: -2, y1: 0.4 };
const G = 121;
const grid = linspace(D.x0, D.x1, G);
const coarse = linspace(D.x0, D.x1, 36);
const DEFAULT: GpSpec = { a: { kind: 'rbf', length: 0.45, variance: 1, period: 2 }, op: 'none', b: { kind: 'periodic', length: 1, variance: 1, period: 2 }, noise: 0.5 };
const START: XY[] = [[-4.3, 0.62], [-3.76, 1.53], [-3.08, 0.53], [-2.77, 0.41], [-2.06, -0.69], [-1.54, -1.47], [-0.71, -0.96], [-0.15, -0.13], [0.44, 0.9], [2.13, 0.42], [2.6, -0.56], [2.9, -0.99], [3.08, -1.01], [3.61, -0.85]].map(([x, y]) => ({ x, y }));
const COLS = 34;
const ROWS = 28;
const lengths = linspace(S.x0, S.x1, COLS).map((v) => 10 ** v);
const noises = linspace(S.y1, S.y0, ROWS).map((v) => 10 ** v);

export function Process() {
  const c = useColors();
  const [spec, setSpec] = useState(DEFAULT);
  const [pts, setPts] = useState(START);
  const [draws, setDraws] = useState(4);
  const [seed, setSeed] = useState(1);
  const [erase, setErase] = useState(false);
  const [showPrior, setShowPrior] = useState(false);
  const [path, setPath] = useState<{ spec: GpSpec; value: number }[] | null>(null);
  const drag = useRef<number | null>(null);
  const change = (s: GpSpec) => { setSpec(s); setPath(null); };
  const move = (p: XY[]) => { setPts(p); setPath(null); };
  const x = useMemo(() => pts.map((p) => p.x), [pts]);
  const y = useMemo(() => pts.map((p) => p.y), [pts]);
  const fit = useMemo(() => gpFit(spec, x, 1, y), [spec, x, y]);
  const shown = useMemo(() => (showPrior ? gpFit(spec, [], 1, []) : fit), [fit, showPrior, spec]);
  const post = useMemo(() => shown.posterior(grid), [shown]);
  const curves = useMemo<Curve[]>(() => {
    const v = grid.map((_, i) => Math.max(0, post.cov[i * G + i]));
    const r = new RNG(seed);
    return [
      { name: 'Mean', x: grid, y: post.mean, color: c.ink, width: 2.8, bands: [{ half: v.map((q) => 2 * Math.sqrt(q + spec.noise ** 2)), opacity: 0.2, color: c.cat[1] }, { half: v.map((q) => 2 * Math.sqrt(q)), opacity: 0.4, color: c.cat[2] }] },
      ...Array.from({ length: draws }, () => ({ name: 'Drawn functions', x: grid, y: sampleGaussian(post.mean, post.cov, normals(r, G)), color: c.cat[2], width: 1.4, alpha: 0.8 })),
    ];
  }, [post, draws, seed, spec.noise, c]);
  const surface = useMemo(() => evidenceSurface(spec, x, 1, y, lengths, noises), [spec.a.kind, spec.a.variance, spec.a.period, spec.op, spec.b, x, y]);
  const top = useMemo(() => Math.max(...surface), [surface]);
  const cov = useMemo(() => (showPrior ? gpMatrix(spec, coarse, coarse, 1) : fit.posterior(coarse).cov), [spec, fit, showPrior]);
  const lag = useMemo(() => { const r = linspace(0, 6, 160); return { r, k: r.map((v) => gpKernel(spec, [0], 0, [v], 0, 1)) }; }, [spec]);
  const at = (s: GpSpec) => [Math.log10(s.a.length), Math.log10(s.noise)] as const;
  const [px, py] = at(spec);
  const climb = () => { const r = gpOptimise(spec, x, 1, y); setPath(r.path); setSpec(r.path[r.path.length - 1].spec); };

  return (
    <Lab
      title="Gaussian processes" lead="A prior over functions, set by a covariance function. Observations rule out the functions that miss them."
      controls={<>
        <Group title="Covariance">
          <PartControls label="Kernel" p={spec.a} set={(a) => change({ ...spec, a })} />
          <Segmented label="Combine with a second kernel" showLabel fill value={spec.op} onChange={(op) => change({ ...spec, op })} options={[{ value: 'none', label: 'Alone' }, { value: 'add', label: 'Add' }, { value: 'mul', label: 'Multiply' }]} />
          {spec.op !== 'none' && <PartControls label="Second kernel" p={spec.b} set={(b) => change({ ...spec, b })} hideVariance={spec.op === 'mul'} />}
          <Slider label="Noise standard deviation" value={spec.noise} min={0.01} max={2} log onChange={(noise) => change({ ...spec, noise })} />
          <Button size="sm" variant="primary" disabled={pts.length < 2} onClick={climb}>Fit by gradient ascent</Button>
        </Group>
        <Group title="Display">
          <Segmented label="Show" fill value={showPrior ? 'prior' : 'post'} onChange={(v) => setShowPrior(v === 'prior')} options={[{ value: 'post', label: 'Posterior' }, { value: 'prior', label: 'Prior' }]} />
          <Slider label="Functions to draw" value={draws} min={0} max={12} int onChange={setDraws} />
          <div className="row tight"><Button size="sm" onClick={() => setSeed(seed + 1)}>Draw again</Button><Button size="sm" onClick={() => move([])}>Clear points</Button><Button size="sm" onClick={() => move(START)}>Example points</Button></div>
          <Check label="Click removes points" checked={erase} onChange={setErase} />
        </Group>
      </>}
    >
      <Panel w={8} title={showPrior ? 'Functions before seeing data' : 'Functions that agree with the data'} note="Click to add an observation, drag to move it. Alt-click removes it.">
        <CurvePlot domain={D} curves={curves} points={showPrior ? [] : pts.map((p) => ({ ...p, color: c.ink }))} height={370} xName="x" yName="y" label={`Gaussian process with ${pts.length} observations`} legend={false} onPointer={showPrior ? undefined : editPoints(pts, move, drag, D, (a, b) => ({ x: a, y: b }), erase)} />
        <div className="row" style={{ marginTop: 8 }}><Legend items={[{ name: 'Mean', color: c.ink }, ...(draws ? [{ name: 'Drawn functions', color: c.cat[2] }] : [])]} /><Legend shape="box" items={[{ name: 'Epistemic, ± 2 sd', color: c.cat[2] }, { name: 'With noise added, ± 2 sd', color: c.cat[1] }]} /></div>
      </Panel>
      <Panel w={4} title="Evidence surface" note="Log probability of the data for each length scale and noise level, with the other settings fixed. Length runs across and noise runs up, both as powers of ten. Click to move there.">
        <ScalarMap
          domain={S} aspect={0.95} label={`Log marginal likelihood, highest value on this grid ${fmt(top)}`} cursor="crosshair"
          layer={{ data: surface, cols: COLS, domain: S, lo: top - 14, hi: top, levels: [top - 1, top - 3, top - 6, top - 10] }} overlayKey={[surface, path, px, py]}
          overlay={(ctx, sx, sy) => {
            if (path) {
              ctx.beginPath();
              for (const q of path) { const [u, v] = at(q.spec); ctx.lineTo(sx(u), sy(v)); }
              ctx.strokeStyle = c.cat[1]; ctx.lineWidth = 2.4; ctx.stroke();
              for (const q of path) { const [u, v] = at(q.spec); ctx.beginPath(); ctx.arc(sx(u), sy(v), 2.6, 0, 7); ctx.fillStyle = c.cat[1]; ctx.fill(); }
            }
            ctx.beginPath(); ctx.arc(sx(px), sy(py), 6, 0, 7); ctx.fillStyle = c.cat[1]; ctx.fill(); ctx.strokeStyle = c.panel; ctx.lineWidth = 2.4; ctx.stroke();
          }}
          onPointer={(e) => { if (e.type === 'down') change({ ...spec, a: { ...spec.a, length: 10 ** e.x }, noise: 10 ** e.y }); }}
        />
        <div className="row between small" style={{ marginTop: 6 }}><ScaleKey kind="sequential" lo={fmt(top - 14, 1)} hi={fmt(top, 1)} /></div>
        {path && <p className="small muted" style={{ marginTop: 6 }}>{path.length - 1} steps raised the log evidence from {fmt(path[0].value)} to {fmt(path[path.length - 1].value)}. The fit also moves settings not on these axes, so the surface is drawn again at the end point.</p>}
      </Panel>
      <Panel w={5} title="This model">
        <Stats items={[{ label: 'Log evidence', value: fmt(fit.logMarginal) }, { label: 'Data fit', value: fmt(fit.fit) }, { label: 'Complexity', value: fmt(fit.complexity) }]} />
        <div style={{ margin: '10px 0' }}><Tex block>{`\\begin{aligned}\\log p(y) = &\\underbrace{-\\tfrac12 y^\\top K^{-1} y}_{\\text{data fit}} \\; \\underbrace{-\\,\\tfrac12\\log|K|}_{\\text{complexity}} \\\\ &- \\tfrac n2\\log 2\\pi\\end{aligned}`}</Tex></div>
        <p className="small muted">{farAway(spec)}</p>
        {pts.length > 0 && spec.noise < 0.03 && <div style={{ marginTop: 8 }}><Note kind="warn">With almost no noise the function must pass through every point, which can force violent wiggles between close points.</Note></div>}
      </Panel>
      <Panel w={3} title="Shape of the kernel"><LineChart height={190} series={[{ name: 'k(0, x)', x: lag.r, y: lag.k, color: c.cat[0] }]} xLabel="Distance" yLabel="Covariance" title={spec.a.kind === 'linear' || (spec.op !== 'none' && spec.b.kind === 'linear') ? 'k(0, x). A linear kernel depends on position too.' : 'k(0, x)'} /></Panel>
      <Panel w={4} title={showPrior ? 'Prior covariance matrix' : 'Posterior covariance matrix'} note={showPrior ? 'Between function values at 36 inputs, left to right.' : 'Data pins the function down, so variance on the diagonal drops near observations.'}>
        <Heatmap data={cov} rows={36} cols={36} maxCell={9} label="Covariance between function values" rowName={(i) => `x = ${coarse[i].toFixed(1)}`} colName={(i) => `x = ${coarse[i].toFixed(1)}`} />
        <div style={{ marginTop: 6 }}><ScaleKey lo="negative" hi="positive" /></div>
      </Panel>
    </Lab>
  );
}

function PartControls({ label, p, set, hideVariance }: { label: string; p: Part; set(p: Part): void; hideVariance?: boolean }) {
  return (
    <>
      <Select<GpKind> label={label} value={p.kind} options={GP_KERNELS} onChange={(kind) => set({ ...p, kind })} />
      <Slider label="Length scale" value={p.length} min={0.1} max={15} log onChange={(length) => set({ ...p, length })} />
      {!hideVariance && <Slider label="Variance" value={p.variance} min={0.05} max={10} log onChange={(variance) => set({ ...p, variance })} />}
      {p.kind === 'periodic' && <Slider label="Period" value={p.period} min={0.3} max={10} log onChange={(period) => set({ ...p, period })} />}
    </>
  );
}

/** What the model believes far from the data, which depends on whether its covariance fades with distance. */
function farAway(s: GpSpec): string {
  const kinds = s.op === 'none' ? [s.a.kind] : [s.a.kind, s.b.kind];
  const fades = (k: GpKind) => k !== 'linear' && k !== 'periodic';
  if (s.op === 'mul' && kinds.includes('linear') && kinds.some(fades)) return 'Far from the data the prediction returns to zero, but a linear factor makes the uncertainty grow with distance.';
  if (kinds.includes('linear')) return 'A linear kernel carries its trend on forever, so far from the data the prediction and its uncertainty keep growing.';
  if (s.op === 'mul' ? kinds.some(fades) : kinds.every(fades)) return 'The process has mean zero, so far from the data it returns to zero with the prior’s spread.';
  return 'A periodic kernel ties every point to those whole periods away, so the pattern repeats and the prediction never fully returns to the prior.';
}
