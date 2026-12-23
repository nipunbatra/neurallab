import { useMemo, useState } from 'react';
import { RNG } from '../../engine/rng';
import { betaBernoulli, betaLogPdf, gaussianMean, normalLogPdf } from '../../prob/conjugate';
import { LineChart } from '../../ui/charts';
import { Button, Lab, Level, Panel, Segmented, Slider } from '../../ui/controls';
import { fmt, pct } from '../../ui/format';
import { Tex } from '../../ui/math';
import { CurvePlot } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { linspace } from './plots';

const LEAD = 'Start from a belief, watch data arrive, and compare the estimate that ignores the prior with the ones that use it.';

export function Estimate() {
  const [kind, setKind] = useState<'coin' | 'mean'>('coin');
  const pick = <Segmented label="Model" fill value={kind} onChange={setKind} options={[{ value: 'coin', label: 'Coin' }, { value: 'mean', label: 'Gaussian mean' }]} />;
  return kind === 'coin' ? <Coin pick={pick} /> : <Mean pick={pick} />;
}

const peak = (v: number, cap: number) => Math.min(v, cap);

function Coin({ pick }: { pick: React.ReactNode }) {
  const c = useColors();
  const [a, setA] = useState(3);
  const [b, setB] = useState(3);
  const [bias, setBias] = useState(0.7);
  const [tosses, setTosses] = useState<number[]>([1, 1, 0, 1]);
  const heads = tosses.reduce((s, v) => s + v, 0);
  const post = betaBernoulli(a, b, heads, tosses.length - heads);
  const toss = (n: number) => setTosses((t) => { const r = new RNG(t.length * 7919 + 17); return [...t, ...Array.from({ length: n }, () => (r.next() < bias ? 1 : 0))]; });

  const curves = useMemo(() => {
    const x = linspace(0.002, 0.998, 400);
    const y = (f: (t: number) => number) => x.map((t) => peak(Math.exp(f(t)), 40));
    const t = tosses.length - heads;
    return [
      { name: 'Prior', x, y: y((q) => betaLogPdf(q, a, b)), color: c.cat[0], dash: true },
      ...(tosses.length ? [{ name: 'Likelihood, scaled to unit area', x, y: y((q) => betaLogPdf(q, heads + 1, t + 1)), color: c.cat[1] }] : []),
      { name: 'Posterior', x, y: y((q) => betaLogPdf(q, post.a, post.b)), color: c.cat[2], width: 2.6 },
    ];
  }, [a, b, heads, tosses.length, c]);

  const settle = useMemo(() => {
    const n = tosses.length;
    const x = Array.from({ length: n + 1 }, (_, i) => i);
    let h = 0;
    const rows = x.map((i) => { if (i) h += tosses[i - 1]; return betaBernoulli(a, b, h, i - h); });
    const sd = rows.map((r) => 1.96 * Math.sqrt((r.a * r.b) / ((r.a + r.b) ** 2 * (r.a + r.b + 1))));
    return [
      { name: 'Posterior mean, ± 1.96 posterior sd', x, y: rows.map((r) => r.mean), band: sd, color: c.cat[2] },
      { name: 'Maximum likelihood', x, y: rows.map((r) => r.mle), color: c.cat[1] },
    ];
  }, [tosses, a, b, c]);

  return (
    <Lab
      title="Prior to posterior" lead={LEAD}
      controls={<div className="stack">
        {pick}
        <Slider label="Prior heads, a" value={a} min={0.5} max={60} log onChange={setA} />
        <Slider label="Prior tails, b" value={b} min={0.5} max={60} log onChange={setB} hint="A Beta(a, b) prior acts like tosses you have already seen." />
        <Slider label="True chance of heads" value={bias} min={0} max={1} step={0.01} onChange={setBias} hint="Used only to simulate new tosses." />
        <div className="row tight"><Button size="sm" onClick={() => toss(1)}>Toss once</Button><Button size="sm" onClick={() => toss(10)}>Toss 10</Button><Button size="sm" onClick={() => toss(100)}>Toss 100</Button></div>
        <div className="row tight"><Button size="sm" onClick={() => setTosses((t) => [...t, 1])}>Add heads</Button><Button size="sm" onClick={() => setTosses((t) => [...t, 0])}>Add tails</Button><Button size="sm" variant="quiet" onClick={() => setTosses([])}>Clear</Button></div>
      </div>}
    >
      <Panel w={8} title="Belief about the chance of heads">
        <LineChart series={curves} xLabel="Chance of heads, θ" yLabel="Density" height={270} xDomain={[0, 1]} refs={tosses.length ? [{ axis: 'x', at: post.mle, label: 'maximum likelihood' }] : []} />
      </Panel>
      <Panel w={4} title={`${heads} heads in ${tosses.length} tosses`}>
        <table className="data"><tbody>
          <tr><td>Maximum likelihood</td><td className="n">{fmt(post.mle)}</td></tr>
          <tr><td>Maximum a posteriori</td><td className="n">{fmt(post.mode)}</td></tr>
          <tr><td>Posterior mean, and chance the next toss is heads</td><td className="n">{fmt(post.mean)}</td></tr>
          <tr><td>95% credible interval</td><td className="n">{fmt(post.lo)} to {fmt(post.hi)}</td></tr>
          <tr><td>Log evidence of this sequence</td><td className="n">{fmt(post.logEvidence)}</td></tr>
        </tbody></table>
        <p className="small muted" style={{ marginTop: 10 }}>{tosses.length === 0 ? 'With no data the posterior is the prior, and maximum likelihood has no answer.' : heads === 0 || heads === tosses.length ? `Every toss agrees, so maximum likelihood claims the other side never comes up. The prior keeps the posterior mean at ${pct(post.mean)}.` : `The prior counts as ${+(a + b).toFixed(1)} extra tosses. As real tosses outnumber them, the two estimates meet.`}</p>
        <Coins v={tosses} />
      </Panel>
      <Panel w={6} title="How the estimates settle"><LineChart series={settle} xLabel="Tosses" yLabel="Estimate of θ" height={200} yDomain={[-0.02, 1.02]} refs={[{ axis: 'y', at: bias, label: 'true chance' }]} /></Panel>
      <Panel w={6} title="The arithmetic">
        <Tex block>{`\\begin{aligned}p(\\theta \\mid h, t) &\\propto \\theta^{h}(1-\\theta)^{t}\\;\\theta^{a-1}(1-\\theta)^{b-1} \\\\ &\\propto \\mathrm{Beta}(\\theta;\\, a+h,\\, b+t)\\end{aligned}`}</Tex>
        <Tex block>{`\\hat\\theta_{\\mathrm{ML}} = \\frac{h}{h+t}, \\qquad \\hat\\theta_{\\mathrm{MAP}} = \\frac{a+h-1}{a+b+h+t-2}`}</Tex>
        <Level from="advanced"><Tex block>{`p(\\text{sequence}) = \\frac{B(a+h,\\, b+t)}{B(a, b)}`}</Tex></Level>
        <p className="small muted">The Beta prior is conjugate to coin tosses: the update only adds counts, so no integration is needed.</p>
      </Panel>
    </Lab>
  );
}

function Coins({ v }: { v: number[] }) {
  const c = useColors();
  const last = v.slice(-60);
  return (
    <div style={{ marginTop: 10 }}>
      <svg viewBox={`0 0 240 ${Math.max(1, Math.ceil(last.length / 20)) * 12}`} width="100%" role="img" aria-label={`Last ${last.length} tosses`}>
        {last.map((h, i) => { const x = (i % 20) * 12 + 6; const y = Math.floor(i / 20) * 12 + 6; return h ? <circle key={i} cx={x} cy={y} r={4} fill={c.cat[1]} /> : <circle key={i} cx={x} cy={y} r={3.4} fill="none" stroke={c.cat[0]} strokeWidth={1.8} />; })}
      </svg>
      <p className="small muted">{v.length > 60 ? 'The last 60 tosses. ' : ''}Filled is heads, hollow is tails.</p>
    </div>
  );
}

const D = { x0: -5, x1: 5, y0: 0, y1: 1 };
function Mean({ pick }: { pick: React.ReactNode }) {
  const c = useColors();
  const [m0, setM0] = useState(-1);
  const [s0, setS0] = useState(1);
  const [sigma, setSigma] = useState(1);
  const [obs, setObs] = useState([1.4, 2.6, 1.9]);
  const p = gaussianMean(m0, s0, sigma, obs);
  const n = obs.length;
  const { curves, top } = useMemo(() => {
    const x = linspace(D.x0, D.x1, 500);
    const f = (m: number, s: number) => x.map((v) => Math.exp(normalLogPdf(v, m, s)));
    const q = [
      { name: 'Prior', x, y: f(m0, s0), color: c.cat[0], dash: true },
      ...(n ? [{ name: 'Likelihood, scaled to unit area', x, y: f(p.mle, p.mleSd), color: c.cat[1] }] : []),
      { name: 'Posterior', x, y: f(p.mean, p.sd), color: c.cat[2], width: 2.8 },
    ];
    return { curves: q, top: Math.max(...q.flatMap((s) => Array.from(s.y))) * 1.12 };
  }, [m0, s0, p.mean, p.sd, p.mle, p.mleSd, n, c]);
  const w = (1 / s0 ** 2) / (1 / s0 ** 2 + n / sigma ** 2);
  return (
    <Lab
      title="Prior to posterior" lead={LEAD}
      controls={<div className="stack">
        {pick}
        <Slider label="Prior mean" value={m0} min={-4} max={4} step={0.1} onChange={setM0} />
        <Slider label="Prior standard deviation" value={s0} min={0.1} max={10} log onChange={setS0} />
        <Slider label="Noise standard deviation" value={sigma} min={0.1} max={4} step={0.05} onChange={setSigma} hint="Assumed known." />
        <Button size="sm" onClick={() => setObs([])}>Clear observations</Button>
      </div>}
    >
      <Panel w={8} title="Belief about the mean" note="Click the plot to add an observation at that value. Click an observation to remove it.">
        <CurvePlot
          domain={{ ...D, y1: top }} curves={curves} points={obs.map((x) => ({ x, y: top * 0.02, color: c.ink }))} height={320} xName="mean, μ" yName="density"
          label={`Posterior mean ${fmt(p.mean)} with standard deviation ${fmt(p.sd)}`} tooltip={(i) => <>observation {fmt(obs[i])}</>}
          onPointer={(e) => { if (e.type === 'down') setObs(e.hit >= 0 ? obs.filter((_, i) => i !== e.hit) : [...obs, +Math.max(D.x0, Math.min(D.x1, e.x)).toFixed(3)]); }}
        />
      </Panel>
      <Panel w={4} title={`${n} observation${n === 1 ? '' : 's'}`}>
        <table className="data"><tbody>
          <tr><td>Maximum likelihood, the sample mean</td><td className="n">{fmt(p.mle)}</td></tr>
          <tr><td>Maximum a posteriori, also the posterior mean</td><td className="n">{fmt(p.mean)}</td></tr>
          <tr><td>Posterior standard deviation</td><td className="n">{fmt(p.sd)}</td></tr>
          <tr><td>95% credible interval</td><td className="n">{fmt(p.mean - 1.96 * p.sd)} to {fmt(p.mean + 1.96 * p.sd)}</td></tr>
          <tr><td>Weight on the prior</td><td className="n">{pct(w)}</td></tr>
          <tr><td>Log evidence</td><td className="n">{fmt(p.logEvidence)}</td></tr>
        </tbody></table>
        <p className="small muted" style={{ marginTop: 10 }}>The posterior mean is an average of the prior mean and the sample mean, each weighted by its precision, one over variance.</p>
      </Panel>
      <Panel title="The arithmetic">
        <Tex block>{`\\frac{1}{s_n^2} = \\frac{1}{s_0^2} + \\frac{n}{\\sigma^2}, \\qquad m_n = s_n^2\\left(\\frac{m_0}{s_0^2} + \\frac{\\sum_i y_i}{\\sigma^2}\\right)`}</Tex>
      </Panel>
    </Lab>
  );
}
