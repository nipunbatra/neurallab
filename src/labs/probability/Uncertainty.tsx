import { useMemo, useState } from 'react';
import './probability.css';
import { useLoop } from '../../lib/loop';
import { GAP_DOMAIN as D, blrPredict, gapData, gapNoise, gapTruth, gpPredict, type GapConfig, type Prediction } from '../../prob/uncertainty';
import type { UncertaintyConfig, UncertaintySnap } from '../../workers/probability.worker';
import { Legend, LineChart } from '../../ui/charts';
import { Check, Group, Lab, Panel, RunBar, Slider } from '../../ui/controls';
import { fmt, pct } from '../../ui/format';
import { Tex } from '../../ui/math';
import { CurvePlot, type Curve } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { linspace } from './plots';

const G = 121;
const grid = linspace(D.x0, D.x1, G);
const create = () => new Worker(new URL('../../workers/probability.worker.ts', import.meta.url), { type: 'module' });

export function Uncertainty() {
  const c = useColors();
  const [data, setData] = useState<GapConfig>({ n: 70, noise: 0.25, varying: false, gapLo: -1, gapHi: 1.4, seed: 3 });
  const [net, setNet] = useState({ members: 5, hidden: 32, rate: 0.1, epochs: 400, seed: 1 });
  const [passes, setPasses] = useState(40);
  const config: UncertaintyConfig = { data, net, passes, grid: G };
  const loop = useLoop<UncertaintySnap, UncertaintyConfig>(create, config);
  const d = useMemo(() => gapData(data), [data]);
  const gp = useMemo(() => gpPredict(d, grid), [d]);
  const blr = useMemo(() => blrPredict(d, grid), [d]);
  const s = loop.snap;
  const pts = Array.from(d.x, (x, i) => ({ x, y: d.y[i], color: c.ink }));
  const truth: Curve = { name: 'True function', x: grid, y: grid.map(gapTruth), color: c.cat[0], dash: true, width: 1.8 };
  const curves = (p: Prediction & { members?: Float64Array[] }): Curve[] => [
    truth,
    { name: 'Prediction', x: grid, y: p.mean, color: c.ink, width: 2.6, bands: [{ half: p.mean.map((_, i) => 2 * Math.sqrt(p.aleatoric[i] + p.epistemic[i])), opacity: 0.2, color: c.cat[1] }, { half: p.epistemic.map((v) => 2 * Math.sqrt(v)), opacity: 0.4, color: c.cat[2] }] },
  ];
  const trained = !!s && s.epoch > 0;
  const models: { name: string; how: string; p: (Prediction & { members?: Float64Array[] }) | null }[] = [
    { name: 'Gaussian process', how: `Noise and length scale chosen by the evidence. Fitted noise ${fmt(gp.spec.noise)}.`, p: gp },
    { name: 'Bayesian linear model', how: `Twelve bumps, prior and noise chosen by the evidence. Fitted noise ${fmt(blr.sigma)}.`, p: blr },
    { name: 'Deep ensemble', how: `${net.members} networks from different starts, each predicting a mean and a variance.`, p: trained ? s.ensemble : null },
    { name: 'Monte Carlo dropout', how: `One network, ${passes} passes with random units switched off.`, p: trained ? s.dropout : null },
  ];
  const zone = (f: (x: number) => boolean) => Array.from(grid, (x, i) => (f(x) ? i : -1)).filter((i) => i >= 0);
  const inGap = zone((x) => x > data.gapLo && x < data.gapHi);
  const near = zone((x) => Math.abs(x) < 4 && (x < data.gapLo || x > data.gapHi));
  const outside = zone((x) => Math.abs(x) > 4.4);
  const rms = (v: ArrayLike<number>, ix: number[]) => (ix.length ? Math.sqrt(ix.reduce((q, i) => q + v[i], 0) / ix.length) : NaN);
  /** Share of a fresh, noisy test sample inside the ± 1.96 sd band: exact, by integrating over the true noise. */
  const cover = (p: Prediction, ix: number[]) => ix.reduce((q, i) => { const w = 1.96 * Math.sqrt(p.aleatoric[i] + p.epistemic[i]); const e = p.mean[i] - gapTruth(grid[i]); const t = gapNoise(data, grid[i]); return q + Phi((e + w) / t) - Phi((e - w) / t); }, 0) / ix.length;

  return (
    <Lab
      title="Kinds of uncertainty" lead={<span className="probability-lead">Noise in the data and ignorance about the function are different things. Four models see the same points with a hole in the middle, and each splits its error bar in two.</span>}
      toolbar={<RunBar running={loop.running} onToggle={loop.toggle} onStep={() => loop.step()} onReset={loop.reset} busy={loop.busy ?? undefined} verb="Train networks" stats={[{ label: 'Epoch', value: `${s?.epoch ?? 0} of ${net.epochs}` }, { label: 'Ensemble loss', value: fmt(s?.loss.ensemble) }, { label: 'Dropout loss', value: fmt(s?.loss.dropout) }]} />}
      controls={<>
        <Group title="Data">
          <Slider label="Points" value={data.n} min={10} max={300} int onChange={(n) => setData({ ...data, n })} />
          <Slider label="True noise" value={data.noise} min={0.02} max={0.8} step={0.01} onChange={(noise) => setData({ ...data, noise })} />
          <Check label="Noise grows from left to right" checked={data.varying} onChange={(varying) => setData({ ...data, varying })} />
          <Slider label="Gap starts at" value={data.gapLo} min={-3.5} max={data.gapHi} step={0.1} onChange={(gapLo) => setData({ ...data, gapLo })} />
          <Slider label="Gap ends at" value={data.gapHi} min={data.gapLo} max={3.5} step={0.1} onChange={(gapHi) => setData({ ...data, gapHi })} />
          <Slider label="Data seed" value={data.seed} min={0} max={99} int onChange={(seed) => setData({ ...data, seed })} />
        </Group>
        <Group title="Networks">
          <Slider label="Networks in the ensemble" value={net.members} min={2} max={10} int onChange={(members) => setNet({ ...net, members })} />
          <Slider label="Units per layer" value={net.hidden} min={8} max={64} int onChange={(hidden) => setNet({ ...net, hidden })} />
          <Slider label="Dropout rate" value={net.rate} min={0.02} max={0.5} step={0.01} onChange={(rate) => setNet({ ...net, rate })} />
          <Slider label="Dropout passes" value={passes} min={5} max={200} int onChange={setPasses} />
          <Slider label="Epochs" value={net.epochs} min={20} max={1500} int onChange={(epochs) => setNet({ ...net, epochs })} />
        </Group>
        {loop.error && <p className="small">{loop.error}</p>}
      </>}
    >
      {models.map((m) => (
        <Panel key={m.name} w={6} title={m.name} note={m.how}>
          <CurvePlot domain={D} curves={m.p ? curves(m.p) : [truth]} points={pts} height={230} legend={false} label={`${m.name} predictions`} xName="x" yName="y" />
          {!m.p && <p className="small muted" style={{ marginTop: 6 }}>Train the networks to see this prediction.</p>}
        </Panel>
      ))}
      <Panel>
        <div className="row"><Legend items={[{ name: 'Prediction', color: c.ink }, { name: 'True function', color: c.cat[0], dash: true }]} /><Legend shape="box" items={[{ name: 'Epistemic, ± 2 sd', color: c.cat[2] }, { name: 'With aleatoric added, ± 2 sd', color: c.cat[1] }]} /></div>
      </Panel>
      <Panel w={6} title="Epistemic standard deviation" note="Ignorance should rise in the gap and beyond the data.">
        <LineChart height={210} xLabel="x" yLabel="Standard deviation" series={models.flatMap((m, i) => (m.p ? [{ name: m.name, x: grid, y: m.p.epistemic.map(Math.sqrt), color: c.cat[[0, 1, 2, 3][i]] }] : []))} />
      </Panel>
      <Panel w={6} title="Aleatoric standard deviation" note={data.varying ? 'The true noise varies with x. A single noise level cannot follow it, but the networks can.' : 'The estimate of the noise itself, which more data makes accurate and does not shrink.'}>
        <LineChart height={210} xLabel="x" yLabel="Standard deviation" series={[{ name: 'True noise', x: grid, y: grid.map((x) => gapNoise(data, x)), color: c.ink, dash: true }, ...models.flatMap((m, i) => (m.p ? [{ name: m.name, x: grid, y: m.p.aleatoric.map(Math.sqrt), color: c.cat[[0, 1, 2, 3][i]] }] : []))]} />
      </Panel>
      <Panel title="Which split can you trust?">
        <div className="scroll-x"><table className="data">
          <thead><tr><th>Model</th><th className="n">Epistemic, near data</th><th className="n">In the gap</th><th className="n">Beyond</th><th className="n">95% band covers, near data</th><th className="n">In the gap</th><th>Is the split supported?</th></tr></thead>
          <tbody>{models.map((m, i) => <tr key={m.name}><td>{m.name}</td>{m.p ? <><td className="n">{fmt(rms(m.p.epistemic, near))}</td><td className="n">{fmt(rms(m.p.epistemic, inGap))}</td><td className="n">{fmt(rms(m.p.epistemic, outside))}</td><td className="n">{pct(cover(m.p, near), 0)}</td><td className="n">{inGap.length ? pct(cover(m.p, inGap), 0) : '–'}</td></> : <td colSpan={5} className="muted">not trained yet</td>}<td>{SUPPORT[i]}</td></tr>)}</tbody>
        </table></div>
        <div style={{ marginTop: 12 }}><Tex block>{`\\operatorname{Var}[y_*] = \\underbrace{\\mathbb E_\\theta\\!\\left[\\sigma_\\theta^2(x_*)\\right]}_{\\text{aleatoric}} + \\underbrace{\\operatorname{Var}_\\theta\\!\\left[\\mu_\\theta(x_*)\\right]}_{\\text{epistemic}}`}</Tex></div>
      </Panel>
    </Lab>
  );
}

const SUPPORT = [
  'Yes, given its kernel and constant noise. The posterior is exact.',
  'Yes, given its features. Past the last bump, at ±5, the features fade to zero and it turns falsely sure.',
  'In part. Disagreement is a useful signal, but it is not a posterior, and members can agree and be wrong.',
  'Weakly. The spread is set by the dropout rate more than by the data, and it need not grow in a gap.',
];

/** Standard normal distribution function (Abramowitz and Stegun 7.1.26, error below 1.5e-7). */
function Phi(z: number): number {
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const e = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return z >= 0 ? (1 + e) / 2 : (1 - e) / 2;
}
