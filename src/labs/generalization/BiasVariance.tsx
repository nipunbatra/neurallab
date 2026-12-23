import { useEffect, useMemo, useState } from 'react';
import type { DatasetKind } from '../../data/tabular';
import type { Family } from '../../generalize/jobs';
import { useBatch } from '../../lib/jobs';
import type { Job } from '../../nn/jobs';
import { LineChart } from '../../ui/charts';
import { Group, Lab, Level, Note, Panel, Segmented, Select, Slider } from '../../ui/controls';
import { fmt, plural } from '../../ui/format';
import { Tex } from '../../ui/math';
import { CurvePlot } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { Evidence } from './Evidence';

const FAMILY: Record<Family, { knob: string; x: string; start: number }> = {
  poly: { knob: 'Polynomial degree', x: 'Degree', start: 3 },
  tree: { knob: 'Tree depth', x: 'Tree depth', start: 3 },
  knn: { knob: 'Neighbours averaged', x: 'Points per neighbourhood count, n ÷ k', start: 5 },
};

export function BiasVariance({ tabs }: { tabs: React.ReactNode }) {
  const c = useColors();
  const [truth, setTruth] = useState<DatasetKind>('sinusoid');
  const [family, setFamily] = useState<Family>('poly');
  const [n, setN] = useState(30);
  const [noise, setNoise] = useState(0.5);
  const [repeats, setRepeats] = useState(100);
  const [lambda, setLambda] = useState(0);
  const [seed, setSeed] = useState(1);
  const [k, setK] = useState(3);
  const [one, setOne] = useState(0);
  const batch = useBatch<Extract<Job, { kind: 'biasVariance' }>>();
  const [ran, setRan] = useState<Family>('poly');
  useEffect(() => {
    const t = setTimeout(() => { void batch.run([{ kind: 'biasVariance', truth, family, n, noise, repeats, seed, lambda }]).then((r) => { if (r[0]) setRan(family); }); }, 180);
    return () => clearTimeout(t);
  }, [truth, family, n, noise, repeats, seed, lambda]);
  const [last, setLast] = useState(batch.results[0]);
  useEffect(() => { if (batch.results[0]) setLast(batch.results[0]); }, [batch.results]);
  const r = last;
  const i = r ? Math.min(k, r.complexity.length - 1) : 0;
  const X = r ? r.complexity.map((v) => (ran === 'knn' ? n / v : v)) : [];
  const top = r ? Math.max(...r.expected) : 0;
  const floor = r ? Math.max(1e-3, Math.min(...r.bias2, ...r.variance, ...r.train)) : 0;
  const best = r ? r.expected.indexOf(Math.min(...r.expected)) : 0;
  const mean = useMemo(() => r && r.grid.map((_, j) => r.fits[i].reduce((s, f) => s + f[j], 0) / r.fits[i].length), [r, i]);
  const show = (kk: number) => (r ? (ran === 'poly' ? `degree ${r.complexity[kk]}` : ran === 'tree' ? `depth ${r.complexity[kk]}` : plural(r.complexity[kk], 'neighbour')) : '');

  return (
    <Lab title="Generalization" lead="Draw many training sets from the same source and fit the same kind of model to each. If the fits agree but miss the truth, that is bias. If they disagree with each other, that is variance."
      controls={<>
        <Group title="Problem">
          <Select<DatasetKind> label="True function" value={truth} onChange={setTruth} options={[{ value: 'sinusoid', label: 'Sinusoid' }, { value: 'polynomial', label: 'Cubic polynomial' }, { value: 'piecewise', label: 'Piecewise linear' }, { value: 'step', label: 'Discontinuous' }, { value: 'line', label: 'Straight line' }]} />
          <Slider label="Points in each training set" value={n} min={8} max={120} int onChange={setN} />
          <Slider label="Noise" value={noise} min={0} max={1.5} step={0.05} onChange={setNoise} />
        </Group>
        <Group title="Model">
          <Segmented<Family> label="Family" fill value={family} onChange={(f) => { setFamily(f); setK(FAMILY[f].start); }} options={[{ value: 'poly', label: 'Polynomial' }, { value: 'tree', label: 'Tree' }, { value: 'knn', label: 'Neighbours' }]} />
          {family === 'poly' && <Slider label="Ridge penalty" value={lambda} min={0} max={5} step={0.05} onChange={setLambda} hint="Shrinks the coefficients. Trades a little bias for less variance." />}
        </Group>
        <Group title="Experiment">
          <Slider label="Training sets" value={repeats} min={10} max={300} int onChange={setRepeats} />
          <Level from="advanced"><Slider label="Seed" value={seed} min={1} max={99} int onChange={setSeed} /></Level>
        </Group>
      </>}>
      {tabs}
      {batch.error && <Note kind="bad">{batch.error}</Note>}
      {r && <>
        <Panel title={`${plural(r.fits[i].length, 'fit')}, ${show(i)}`} note="Each thin line is the same model trained on a different sample." w={7}>
          <CurvePlot domain={{ x0: -3, x1: 3, y0: -3.2, y1: 3.2 }} height={330} label={`Fits at ${show(i)}`}
            overlayKey={`${i}-${last === r}-${r.fits.length}`}
            overlay={(ctx, sx, sy) => {
              ctx.save(); ctx.beginPath(); ctx.rect(sx(-3), sy(3.2), sx(3) - sx(-3), sy(-3.2) - sy(3.2)); ctx.clip();
              ctx.strokeStyle = c.cat[2]; ctx.globalAlpha = 0.22; ctx.lineWidth = 1;
              for (const f of r.fits[i].slice(0, 60)) { ctx.beginPath(); r.grid.forEach((g, j) => (j ? ctx.lineTo(sx(g), sy(f[j])) : ctx.moveTo(sx(g), sy(f[j])))); ctx.stroke(); }
              ctx.restore();
            }}
            curves={[{ x: r.grid, y: r.truth, name: 'Truth', color: c.ink, dash: true }, { x: r.grid, y: mean!, name: 'Average fit', color: c.cat[1], width: 3 }, { x: r.grid, y: r.fits[i][Math.min(one, r.fits[i].length - 1)], name: 'One fit', color: c.cat[2] }]}
            points={Array.from(r.sample[Math.min(one, r.sample.length - 1)].x, (x, j) => ({ x, y: r.sample[Math.min(one, r.sample.length - 1)].y[j] }))} legend />
          <Slider label={FAMILY[ran].knob} name="Flexibility" value={i} min={0} max={r.complexity.length - 1} int onChange={setK} format={(v) => String(r.complexity[Math.round(v)])} />
          <Slider label="Training set shown" value={Math.min(one, r.sample.length - 1) + 1} min={1} max={r.sample.length} int onChange={(v) => setOne(v - 1)} />
        </Panel>
        <Panel title="Where the error comes from" w={5} note={`Averaged over the input range, at ${show(i)}.`}>
          <table className="data"><tbody>
            <tr><td>Bias²: average fit against truth</td><td className="n">{fmt(r.bias2[i])}</td></tr>
            <tr><td>Variance: fits against their average</td><td className="n">{fmt(r.variance[i])}</td></tr>
            <tr><td>Noise σ²: nobody can predict this</td><td className="n">{fmt(r.noise2)}</td></tr>
            <tr><td><b>Sum of the three</b></td><td className="n"><b>{fmt(r.bias2[i] + r.variance[i] + r.noise2)}</b></td></tr>
            <tr><td>Test error, measured directly</td><td className="n">{fmt(r.expected[i])}</td></tr>
            <tr><td>Training error</td><td className="n">{fmt(r.train[i])}</td></tr>
          </tbody></table>
          <Tex block>{'\\mathbb E\\big[(y-\\hat f(x))^2\\big] = \\underbrace{(\\mathbb E\\hat f - f)^2}_{\\text{bias}^2} + \\underbrace{\\mathbb V[\\hat f\\,]}_{\\text{variance}} + \\sigma^2'}</Tex>
          <p className="small muted">The expectation runs over training sets, so you could never compute these terms from a single dataset.</p>
        </Panel>
        <Panel title="Error against flexibility" note={top > 30 ? 'Click to choose a flexibility. Curves that leave the top of the chart have errors above 30.' : 'Click to choose a flexibility.'}>
          <LineChart height={280} logY yDomain={top > 30 ? [floor, 30] : undefined} logX={ran === 'knn'} xLabel={ran === 'knn' ? 'Flexibility, points ÷ neighbours' : FAMILY[ran].x} yLabel="Squared error" onPick={(x) => { let b = 0; X.forEach((v, j) => { if (Math.abs(v - x) < Math.abs(X[b] - x)) b = j; }); setK(b); }}
            refs={[{ axis: 'x', at: X[i], label: 'shown' }, ...(r.noise2 > 0 ? [{ axis: 'y' as const, at: r.noise2, label: 'noise floor' }] : [])]}
            series={[{ name: 'Test error', color: c.cat[4], x: X, y: r.expected, points: true }, { name: 'Bias²', color: c.cat[1], x: X, y: r.bias2.map((v) => Math.max(v, 1e-6)) }, { name: 'Variance', color: c.cat[2], x: X, y: r.variance.map((v) => Math.max(v, 1e-6)) }, { name: 'Training error', color: c.ink, x: X, y: r.train.map((v) => Math.max(v, 1e-6)) }]} />
        </Panel>
        <Evidence
          observed={<ul><li>The lowest test error, {fmt(r.expected[best])}, comes at {show(best)}.</li><li>Training error {r.train[r.train.length - 1] < r.train[0] * 0.999 ? 'falls all the way' : 'barely moves'} from {fmt(r.train[0])} to {fmt(r.train[r.train.length - 1])}, so it cannot tell you where to stop.</li></ul>}
          general={<ul><li>For squared error the three-part split is an identity. It holds for every model and every dataset size.</li><li>Bias² is itself an estimate here. With {plural(r.fits[i].length, 'training set')} it carries a sampling error of about variance ÷ {r.fits[i].length}, which is why it climbs at high flexibility.</li><li>The U-shaped test curve is common but not guaranteed. The double descent experiment shows a setup where error falls again beyond the interpolation point.</li></ul>} />
      </>}
    </Lab>
  );
}
