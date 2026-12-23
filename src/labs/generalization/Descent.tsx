import { useMemo, useState } from 'react';
import type { FeatureMap } from '../../generalize/jobs';
import { quantile } from '../../lib/bands';
import { useBatch } from '../../lib/jobs';
import type { Job } from '../../nn/jobs';
import { LineChart } from '../../ui/charts';
import { Button, Group, Lab, Note, Panel, Progress, Select, Slider } from '../../ui/controls';
import { fmt, plural } from '../../ui/format';
import { Tex } from '../../ui/math';
import { useColors } from '../../ui/theme';
import { Evidence } from './Evidence';

const KINDS: { value: FeatureMap; label: string; about: string }[] = [
  { value: 'relu', label: 'Random ReLU units', about: 'A one-hidden-layer network whose hidden weights stay random. Only the output weights are fitted.' },
  { value: 'fourier', label: 'Random cosine features', about: 'Cosines of random projections, an approximation to a Gaussian kernel.' },
  { value: 'subset', label: 'Growing subset of inputs', about: 'Plain linear regression that sees more and more of the true inputs.' },
];

export function Descent({ tabs }: { tabs: React.ReactNode }) {
  const c = useColors();
  const [features, setFeatures] = useState<FeatureMap>('relu');
  const [n, setN] = useState(60);
  const [d, setD] = useState(20);
  const [noise, setNoise] = useState(0.4);
  const [ridge, setRidge] = useState(0.3);
  const [seeds, setSeeds] = useState(12);
  const batch = useBatch<Extract<Job, { kind: 'descent' }>>();
  const [ran, setRan] = useState<{ n: number; seeds: number; counts: number[]; ridge: number; noise: number; features: FeatureMap } | null>(null);
  const counts = useMemo(() => {
    const top = features === 'subset' ? 5 * n : 12 * n;
    const s = new Set<number>([n - 2, n - 1, n, n + 1, n + 3].filter((v) => v > 0));
    for (let i = 0; i <= 26; i++) s.add(Math.round(3 * (top / 3) ** (i / 26)));
    for (const f of [0.6, 0.7, 0.8, 0.87, 0.93, 1.08, 1.15, 1.3, 1.5]) s.add(Math.round(n * f));
    return [...s].sort((a, b) => a - b);
  }, [n, features]);
  const start = () => {
    setRan({ n, seeds, counts, ridge, noise, features });
    void batch.run([0, ridge].flatMap((lambda) => Array.from({ length: seeds }, (_, s) => ({ kind: 'descent' as const, features, n, d, noise, lambda, counts, seed: s + 1 }))));
  };
  const R = ran;
  const stat = (from: number, key: 'train' | 'test' | 'norm') => {
    if (!R) return null;
    const runs = batch.results.slice(from, from + R.seeds).filter((v) => !!v);
    if (!runs.length) return null;
    return { med: R.counts.map((_, i) => quantile(runs.map((q) => q![key][i]), 0.5)), lo: R.counts.map((_, i) => quantile(runs.map((q) => q![key][i]), 0.25)), hi: R.counts.map((_, i) => quantile(runs.map((q) => q![key][i]), 0.75)), runs: runs.length };
  };
  const a = stat(0, 'test');
  const b = R ? stat(R.seeds, 'test') : null;
  const tr = stat(0, 'train');
  const nm = stat(0, 'norm');
  const nr = R ? stat(R.seeds, 'norm') : null;
  const peak = a && R ? a.med.indexOf(Math.max(...a.med)) : 0;
  const before = a && R ? Math.min(...a.med.filter((_, i) => R.counts[i] < R.n * 0.9)) : 0;
  const after = a && R ? Math.min(...a.med.filter((_, i) => R.counts[i] > R.n * 1.1)) : 0;
  const second = a && R ? a.med[a.med.length - 1] : 0;

  return (
    <Lab title="Generalization" lead="Keep adding features past the point where the model fits every training example exactly. In this controlled setup, test error rises to a sharp peak and then falls again."
      controls={<>
        <Group title="Model">
          <Select label="Features" value={features} onChange={setFeatures} options={KINDS} hint={KINDS.find((k) => k.value === features)!.about} />
          {features !== 'subset' && <Slider label="Input dimensions" value={d} min={2} max={60} int onChange={setD} />}
          <Slider label="Ridge penalty to compare" value={ridge} min={0.001} max={10} log onChange={setRidge} />
        </Group>
        <Group title="Data">
          <Slider label="Training examples" value={n} min={20} max={100} int onChange={setN} />
          <Slider label="Label noise" value={noise} min={0} max={1.5} step={0.05} onChange={setNoise} />
          <Slider label="Repeats" value={seeds} min={3} max={40} int onChange={setSeeds} />
          <Button variant="primary" onClick={start} disabled={batch.running}>Run {plural(2 * seeds, 'sweep')}</Button>
        </Group>
      </>}>
      {tabs}
      {batch.running && <Progress value={batch.progress} label={`${batch.results.filter(Boolean).length} of ${batch.jobs.length} sweeps`} onStop={batch.stop} />}
      {batch.error && <Note kind="bad">{batch.error}</Note>}
      {!R ? <Panel title="Ready to run"><p>Each sweep solves {counts.length} least-squares problems exactly, from 3 features up to {counts[counts.length - 1]}, on {n} training examples. When many solutions fit perfectly, it takes the one with the smallest weights.</p><p className="muted">Where do you expect test error to be worst?</p><div><Button variant="primary" onClick={start}>Run {plural(2 * seeds, 'sweep')}</Button></div></Panel> : a && <>
        <Panel title="Test error against number of features" note={`Lines are medians over ${plural(a.runs, 'repeat')}. Means would be dominated by a few enormous errors at the peak.`}>
          <LineChart height={320} logX logY xLabel="Number of features" yLabel="Mean squared error" refs={[{ axis: 'x', at: R.n, label: 'features = examples' }, { axis: 'y', at: 1 + R.noise ** 2, label: 'predicting zero' }]}
            series={[{ name: 'Test, no penalty', color: c.cat[4], x: R.counts, y: a.med, points: true }, { name: 'Upper quartile', color: c.cat[4], x: R.counts, y: a.hi, dash: true, width: 1 }, { name: 'Lower quartile', color: c.cat[4], x: R.counts, y: a.lo, dash: true, width: 1 }, ...(b ? [{ name: `Test, ridge ${fmt(R.ridge, 2)}`, color: c.cat[1], x: R.counts, y: b.med }] : []), { name: 'Training, no penalty', color: c.ink, x: R.counts, y: tr!.med.map((v) => (v > 1e-4 ? v : NaN)) }]} />
        </Panel>
        <Panel title="Size of the fitted weights" w={6} note="At the threshold a single solution fits the data, and it needs huge weights to chase the noise. With more features, gentler solutions exist.">
          <LineChart height={240} logX logY xLabel="Number of features" yLabel="Length of the weight vector" refs={[{ axis: 'x', at: R.n, label: 'features = examples' }]} series={[{ name: 'No penalty', color: c.cat[4], x: R.counts, y: nm!.med }, ...(nr ? [{ name: `Ridge ${fmt(R.ridge, 2)}`, color: c.cat[1], x: R.counts, y: nr.med }] : [])]} />
        </Panel>
        <Panel title="What is being solved" w={6}>
          <Tex block>{'\\hat w = \\Phi^{+} y = \\lim_{\\lambda \\to 0}\\, \\hat w_\\lambda'}</Tex>
          <Tex block>{'\\hat w_\\lambda = (\\Phi^\\top\\Phi + \\lambda I)^{-1}\\Phi^\\top y'}</Tex>
          <p className="small">Among all weights that fit equally well, the first formula picks the shortest vector.</p>
          <p className="small muted">Gradient descent started from zero converges to the first solution, which links this exact calculation to trained networks. The data come from a linear rule of unit strength plus noise.</p>
        </Panel>
        <Evidence
          observed={batch.running ? <p className="muted">Finish the sweeps to see a summary.</p> : <ul>
            <li>The unpenalized peak sits at {R.counts[peak]} features for {R.n} examples, with median test error {fmt(a.med[peak])}.</li>
            <li>With {R.counts[R.counts.length - 1]} features the error is {fmt(second)}, {second < a.med[peak] / 2 ? 'well below the peak' : 'not far below the peak'}.</li>
            <li>The best error before the threshold is {fmt(before)} and after it {fmt(after)}, so here the {after < before ? 'second descent wins' : 'classical side is still better'}.</li>
            {b && <li>Ridge {b.med[peak] < a.med[peak] / 2 ? `cuts the error at that point to ${fmt(b.med[peak])}` : 'leaves the peak mostly in place at this strength'}.</li>}
          </ul>}
          general={<ul>
            <li>For minimum-norm least squares with random features, a peak at features = examples is a proven result, sharpest when labels are noisy.</li>
            <li>That larger models beat the best small one is not guaranteed. It depends on the signal, the noise and the features.</li>
            <li>Deep networks sometimes show a similar curve. Early stopping, weight decay or clean labels can hide it.</li>
          </ul>} />
      </>}
    </Lab>
  );
}
