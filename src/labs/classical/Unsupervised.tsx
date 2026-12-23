import { useMemo, useState } from 'react';
import { fitGmm, kmeans, pca } from '../../classical';
import { covariance } from '../../engine/linalg';
import { DATASETS, defaultData, generate, type DataConfig, type DatasetKind } from '../../data/tabular';
import { Bars, LineChart } from '../../ui/charts';
import { Button, Group, Lab, Panel, Segmented, Slider, Stats } from '../../ui/controls';
import { DatasetThumb } from '../../ui/dataset';
import { fmt, pct } from '../../ui/format';
import { FieldPlot, type PlotPoint } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { ellipse } from './index';

const D = { x0: -4, x1: 4, y0: -4, y1: 4 };

/** k-means, EM for Gaussian mixtures and PCA on unlabelled points, replayed one iteration at a time. */
export function Unsupervised({ tabs }: { tabs: React.ReactNode }) {
  const c = useColors();
  const [data, setData] = useState<DataConfig>({ ...defaultData, kind: 'clusters', classes: 4, n: 300, noise: 0.25, valFrac: 0, testFrac: 0 });
  const [k, setK] = useState(4);
  const [seed, setSeed] = useState(1);
  const [step, setStep] = useState(0);
  const [how, setHow] = useState<'kmeans' | 'gmm'>('kmeans');
  const ds = useMemo(() => generate(data), [data]);
  const km = useMemo(() => kmeans(ds.X, ds.d, k, seed), [ds, k, seed]);
  const em = useMemo(() => fitGmm(ds.X, ds.d, k, seed, 150, 1e-6), [ds, k, seed]);
  const p = useMemo(() => pca(ds.X, ds.d), [ds]);
  const total = (how === 'kmeans' ? km : em).length;
  const at = Math.min(step, total - 1);
  const elbow = useMemo(() => Array.from({ length: 8 }, (_, i) => {
    const kk = i + 1;
    const free = kk * (ds.d + (ds.d * (ds.d + 1)) / 2) + kk - 1;
    const fits = [0, 1, 2].map((s) => fitGmm(ds.X, ds.d, kk, seed + s, 120, 1e-6).at(-1)!.logLik);
    return { k: kk, inertia: Math.min(...[0, 1, 2].map((s) => kmeans(ds.X, ds.d, kk, seed + s).at(-1)!.inertia)), bic: -2 * Math.max(...fits) * ds.n + free * Math.log(ds.n) };
  }), [ds, seed]);
  const bestK = elbow.reduce((a, b) => (b.bic < a.bic ? b : a)).k;

  const pts = useMemo<PlotPoint[]>(() => Array.from({ length: ds.n }, (_, i) => {
    let q = 0;
    if (how === 'kmeans') q = km[at].assign[i];
    else { const r = em[at].resp; for (let j = 1; j < k; j++) if (r[i * k + j] > r[i * k + q]) q = j; }
    return { x: ds.X[2 * i], y: ds.X[2 * i + 1], k: q };
  }), [ds, km, em, at, how, k]);
  const { mean, cov } = useMemo(() => covariance(ds.X, ds.n, ds.d), [ds]);

  const G = 64;
  const soft = useMemo(() => {
    if (how !== 'kmeans') return null;
    const f = new Float32Array(G * G * k);
    const m = km[at].centres;
    for (let r = 0; r < G; r++) for (let q = 0; q < G; q++) {
      const x = D.x0 + ((q + 0.5) / G) * 8;
      const y = D.y1 - ((r + 0.5) / G) * 8;
      let b = 0;
      let bd = Infinity;
      for (let j = 0; j < k; j++) { const d = (x - m[2 * j]) ** 2 + (y - m[2 * j + 1]) ** 2; if (d < bd) { bd = d; b = j; } }
      f[(r * G + q) * k + b] = 1;
    }
    return f;
  }, [km, at, how, k]);

  return (
    <Lab title="Classical methods" lead="No labels here. These methods look for structure in the points alone, and you can step through every iteration."
      controls={<>
        <Group title="Data">
          <div className="thumbs" role="radiogroup" aria-label="Dataset">{DATASETS.filter((q) => q.task === 'classification').map((q) => <DatasetThumb key={q.kind} kind={q.kind as DatasetKind} checked={q.kind === data.kind} onPick={() => { setData({ ...data, kind: q.kind }); setStep(0); }} />)}</div>
          <p className="small muted">Labels are hidden from the algorithms.</p>
          <Slider label="Points" value={data.n} min={40} max={800} int log onChange={(n) => setData({ ...data, n })} />
          <Slider label="Noise" value={data.noise} min={0} max={1} step={0.05} onChange={(noise) => setData({ ...data, noise })} />
          <Slider label="Data seed" value={data.seed} min={0} max={999} int onChange={(s) => setData({ ...data, seed: s })} />
        </Group>
        <Group title="Algorithm">
          <Slider label="Clusters k" value={k} min={1} max={6} int onChange={(v) => { setK(v); setStep(0); }} />
          <Slider label="Starting seed" value={seed} min={1} max={99} int onChange={(v) => { setSeed(v); setStep(0); }} hint="A poor start can settle in a poor answer. Try several." />
        </Group>
      </>}
    >
      <div>{tabs}</div>
      <Panel title="Clustering" w={7} actions={<Segmented label="Method" value={how} onChange={(v) => { setHow(v); setStep(0); }} options={[{ value: 'kmeans', label: 'k-means' }, { value: 'gmm', label: 'Gaussian mixture (EM)' }]} />}
        note={how === 'kmeans' ? 'Assign each point to its nearest centre, move each centre to the mean of its points, repeat. Every step lowers the total squared distance.' : 'The E-step shares each point between Gaussians. The M-step refits each Gaussian to its share. The likelihood never falls.'}>
        <FieldPlot domain={D} K={Math.max(2, k)} G={G} field={how === 'kmeans' && k > 1 ? soft : null} points={pts} hard boundary={k > 1} label={`${how} with ${k} clusters, iteration ${at}`} xName={ds.names[0]} yName={ds.names[1]} aspect={0.82}
          overlayKey={[how, at, k, seed, c, ds]} overlay={(ctx, sx, sy) => {
            if (how === 'gmm') for (let j = 0; j < k; j++) ellipse(ctx, sx, sy, { x: em[at].means[2 * j], y: em[at].means[2 * j + 1], cov: [em[at].covs[4 * j], em[at].covs[4 * j + 1], em[at].covs[4 * j + 3]] }, c.cat[j], c);
            else for (let j = 0; j < k; j++) {
              ctx.beginPath();
              for (let s = 0; s <= at; s++) ctx.lineTo(sx(km[s].centres[2 * j]), sy(km[s].centres[2 * j + 1]));
              ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.stroke();
              ctx.beginPath(); ctx.arc(sx(km[at].centres[2 * j]), sy(km[at].centres[2 * j + 1]), 8, 0, 7); ctx.fillStyle = c.cat[j]; ctx.fill(); ctx.strokeStyle = c.ink; ctx.lineWidth = 2.5; ctx.stroke();
            }
          }} />
        <div className="row" style={{ marginTop: 10 }}>
          <Button size="sm" onClick={() => setStep(0)} disabled={at === 0}>Start</Button>
          <Button size="sm" onClick={() => setStep(Math.max(0, at - 1))} disabled={at === 0}>Back</Button>
          <Button size="sm" variant="primary" onClick={() => setStep(Math.min(total - 1, at + 1))} disabled={at >= total - 1}>Next iteration</Button>
          <Button size="sm" onClick={() => setStep(total - 1)} disabled={at >= total - 1}>Converge</Button>
          <span className="small muted">Iteration {at} of {total - 1}</span>
        </div>
      </Panel>
      <Panel title={how === 'kmeans' ? 'Squared distance to centres' : 'Log-likelihood per point'} w={5}>
        <LineChart height={170} xLabel="Iteration" yLabel={how === 'kmeans' ? 'Inertia' : 'Log-likelihood'} table={false} refs={[{ axis: 'x', at, label: 'shown' }]}
          series={[{ name: how === 'kmeans' ? 'Inertia' : 'Log-likelihood', color: c.cat[2], x: Array.from({ length: total }, (_, i) => i), y: how === 'kmeans' ? km.map((s) => s.inertia) : em.map((s) => s.logLik) }]} onPick={(v) => setStep(Math.round(v))} />
        <h3 style={{ marginTop: 14 }}>How many clusters?</h3>
        <LineChart height={150} xLabel="k" yLabel="BIC" title="Bayesian information criterion, lower is better" series={[{ name: 'BIC of the mixture', color: c.cat[4], x: elbow.map((e) => e.k), y: elbow.map((e) => e.bic), points: true }]} refs={[{ axis: 'x', at: bestK, label: `lowest at ${bestK}` }]} onPick={(v) => { setK(Math.min(6, Math.round(v))); setStep(0); }} />
        <LineChart height={150} xLabel="k" yLabel="Inertia" title="k-means inertia always falls with k, so look for the bend" series={[{ name: 'Inertia', color: c.ink, x: elbow.map((e) => e.k), y: elbow.map((e) => e.inertia), points: true }]} onPick={(v) => { setK(Math.min(6, Math.round(v))); setStep(0); }} />
      </Panel>
      <Panel title="Principal components" w={7} note="PCA finds the perpendicular directions along which the points vary most. It never sees the labels, so the longest direction need not separate classes.">
        <FieldPlot domain={D} K={2} points={Array.from({ length: ds.n }, (_, i) => ({ x: ds.X[2 * i], y: ds.X[2 * i + 1], k: -1 }))} label="Principal axes" aspect={0.7} xName={ds.names[0]} yName={ds.names[1]} overlayKey={[p, c]} overlay={(ctx, sx, sy) => {
          for (const j of [0, 1]) {
            const s = 2 * Math.sqrt(p.variance[j]);
            const [dx, dy] = [p.components[j] * s, p.components[2 + j] * s];
            ctx.beginPath(); ctx.moveTo(sx(p.mean[0] - dx), sy(p.mean[1] - dy)); ctx.lineTo(sx(p.mean[0] + dx), sy(p.mean[1] + dy));
            ctx.strokeStyle = c.cat[j === 0 ? 1 : 0]; ctx.lineWidth = 4; ctx.lineCap = 'round'; ctx.stroke();
          }
        }} />
      </Panel>
      <Panel title="Variance along each axis" w={5}>
        <Bars items={[0, 1].map((j) => ({ key: String(j), label: `Component ${j + 1}`, value: p.ratio[j], color: c.cat[j === 0 ? 1 : 0] }))} format={(v) => pct(v)} max={1} />
        <div style={{ marginTop: 14 }}><Stats items={[{ label: 'Mean', value: `${fmt(mean[0], 2)}, ${fmt(mean[1], 2)}` }, { label: 'Covariance of inputs', value: fmt(cov[1]) }, { label: 'After rotation', value: '0', sub: 'uncorrelated' }]} /></div>
      </Panel>
    </Lab>
  );
}
