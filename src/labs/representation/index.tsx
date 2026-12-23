import { useMemo, useState } from 'react';
import { useLoop, type Loop } from '../../lib/loop';
import { REPR_DATA, defaultReprData, type ReprDataConfig, type ReprDataKind } from '../../repr/data';
import { BUDGET, defaultTsne, defaultUmap, encoderFor, maxPerplexity, type EncoderConfig, type EncoderKind, type Method } from '../../repr/config';
import type { LayerRun, LayerSnap, MapRun, MapSnap } from '../../repr/task';
import { Check, Group, Lab, Level, Segmented, Select, Slider } from '../../ui/controls';
import { METHODS, METHOD_ORDER } from './about';
import { Layers } from './Layers';
import { MapView, useSettledMap } from './MapView';
import { Repeat } from './Repeat';
import './representation.css';

export const makeWorker = () => new Worker(new URL('../../workers/representation.worker.ts', import.meta.url), { type: 'module' });
/** The data itself travels only with full snapshots. */
export const keepFixed = <S extends { fixed?: unknown }>(prev: S | null, next: S): S => ({ ...next, fixed: next.fixed ?? prev?.fixed });

type Tab = 'map' | 'repeat' | 'layers';

export default function Representation() {
  const [tab, setTab] = useState<Tab>('map');
  const [data, setData] = useState<ReprDataConfig>(defaultReprData);
  const [method, setMethod] = useState<Method>('tsne');
  const [tsne, setTsne] = useState(defaultTsne);
  const [umap, setUmap] = useState(defaultUmap);
  const [enc, setEnc] = useState<Record<EncoderKind, EncoderConfig>>({ autoencoder: encoderFor('autoencoder'), contrastive: encoderFor('contrastive'), classifier: encoderFor('classifier') });
  const [net, setNet] = useState<EncoderKind>('classifier');
  const [draw, setDraw] = useState<'pca' | 'tsne'>('tsne');
  const base = document.baseURI;

  const run = useMemo<MapRun>(() => {
    const learned = method === 'autoencoder' || method === 'contrastive';
    // Settings of the methods that are not running are left at their defaults, so changing them never restarts anything.
    return { mode: 'map', data, method, tsne: method === 'tsne' ? { ...tsne, perplexity: Math.min(tsne.perplexity, maxPerplexity(data.n)) } : defaultTsne, umap: method === 'umap' ? umap : defaultUmap, encoder: learned ? enc[method] : enc.contrastive, draw: learned ? draw : 'pca', budget: BUDGET[method], base };
  }, [data, method, tsne, umap, enc, draw]);
  const layers = useMemo<LayerRun>(() => ({ mode: 'layers', data: { ...data, n: Math.min(data.n, 400) }, encoder: enc[net], checkpoints: [0, 30, 150, 600], budget: 600, base }), [data, enc, net]);

  const kind: EncoderKind | null = tab === 'layers' ? net : tab === 'map' && (method === 'autoencoder' || method === 'contrastive') ? method : null;
  const setE = (p: Partial<EncoderConfig>) => kind && setEnc({ ...enc, [kind]: { ...enc[kind], ...p } });
  const about = REPR_DATA.find((q) => q.kind === data.kind)!;
  const gaussian = data.kind === 'clusters' || data.kind === 'noise';

  const controls = (
    <>
      <Group title="Data">
        <Select<ReprDataKind> label="Data" hideLabel value={data.kind} options={REPR_DATA.map((q) => ({ value: q.kind, label: q.label }))} onChange={(k) => setData({ ...data, kind: k })} />
        <p className="small muted">{about.about}{data.kind === 'clusters' && ' Each cluster is wider than the one before, and B was moved closer to A.'}</p>
        {data.kind === 'clusters' && <Slider label="Clusters" value={data.clusters} min={2} max={6} int onChange={(clusters) => setData({ ...data, clusters })} />}
        {gaussian && <Slider label="Dimensions" value={data.dims} min={3} max={100} int log onChange={(dims) => setData({ ...data, dims })} />}
        <Slider label="Points shown" value={data.n} min={100} max={1000} step={50} onChange={(n) => setData({ ...data, n })} hint={tab === 'layers' ? 'This view uses at most 400.' : undefined} />
        <Level from="advanced"><Slider label="Data seed" value={data.seed} min={0} max={99} int onChange={(seed) => setData({ ...data, seed })} /></Level>
      </Group>
      {tab === 'map' && (
        <Group title="Method">
          <Select<Method> label="Method" hideLabel value={method} options={METHOD_ORDER.map((m) => ({ value: m, label: METHODS[m].label }))} onChange={setMethod} />
          {method === 'tsne' && <>
            <Slider label="Perplexity" value={Math.min(tsne.perplexity, maxPerplexity(data.n))} min={2} max={Math.min(150, maxPerplexity(data.n))} int log onChange={(perplexity) => setTsne({ ...tsne, perplexity })} hint={`Roughly how many neighbours each point tries to keep.${maxPerplexity(data.n) < 150 ? ` ${data.n} points allow at most ${maxPerplexity(data.n)}.` : ''}`} />
            <Segmented showLabel label="Starting positions" value={tsne.init} onChange={(init) => setTsne({ ...tsne, init })} options={[{ value: 'pca', label: 'PCA' }, { value: 'random', label: 'Random' }]} />
            {tsne.init === 'random' ? <Slider label="Seed" value={tsne.seed} min={0} max={99} int onChange={(seed) => setTsne({ ...tsne, seed })} /> : <p className="small muted">With a PCA start there is no randomness left, so there is no seed.</p>}
            <Level from="advanced">
              <Slider label="Early exaggeration" value={tsne.exaggeration} min={1} max={30} int onChange={(exaggeration) => setTsne({ ...tsne, exaggeration })} />
              <Slider label="Exaggerated steps" value={tsne.early} min={0} max={500} step={10} onChange={(early) => setTsne({ ...tsne, early })} />
            </Level>
          </>}
          {method === 'umap' && <>
            <Slider label="Neighbours" value={umap.neighbours} min={2} max={100} int log onChange={(neighbours) => setUmap({ ...umap, neighbours })} />
            <Slider label="Minimum distance" value={umap.minDist} min={0} max={0.99} step={0.01} onChange={(minDist) => setUmap({ ...umap, minDist })} hint="How tightly points may be packed on the map." />
            <Slider label="Seed" value={umap.seed} min={0} max={99} int onChange={(seed) => setUmap({ ...umap, seed })} />
          </>}
          {kind && enc[kind].code > 2 && <Segmented showLabel label="Draw the code with" value={draw} onChange={setDraw} options={[{ value: 'tsne', label: 't-SNE' }, { value: 'pca', label: 'PCA' }]} />}
        </Group>
      )}
      {tab === 'layers' && (
        <Group title="Network">
          <Select<EncoderKind> label="Trained as" value={net} options={[{ value: 'classifier', label: 'Classifier, with labels' }, { value: 'contrastive', label: 'Contrastive encoder' }, { value: 'autoencoder', label: 'Autoencoder' }]} onChange={setNet} />
        </Group>
      )}
      {kind === 'contrastive' && (
        <Group title="Distortions">
          <Slider label="Strength" value={enc.contrastive.augment.strength} min={0} max={1} step={0.05} onChange={(strength) => setE({ augment: { ...enc.contrastive.augment, strength } })} />
          {data.kind === 'digits' && <Check label="Turn, scale and shift" checked={enc.contrastive.augment.move} onChange={(move) => setE({ augment: { ...enc.contrastive.augment, move } })} />}
          <Check label={data.kind === 'digits' ? 'Noise and brightness' : 'Noise'} checked={enc.contrastive.augment.noise} onChange={(noise) => setE({ augment: { ...enc.contrastive.augment, noise } })} />
          <Check label={data.kind === 'digits' ? 'Erase a patch' : 'Drop features'} checked={enc.contrastive.augment.erase} onChange={(erase) => setE({ augment: { ...enc.contrastive.augment, erase } })} />
          <Slider label="Temperature" value={enc.contrastive.temperature} min={0.05} max={1} log onChange={(temperature) => setE({ temperature })} hint="Lower values push hardest against the most similar other points." />
        </Group>
      )}
      {kind && (
        <Group title="Training" key={kind} open={kind === 'autoencoder'}>
          <Slider label={kind === 'classifier' ? 'Last hidden layer' : 'Numbers per code'} value={enc[kind].code} min={2} max={64} int log onChange={(code) => setE({ code })} />
          <Slider label="Learning rate" value={enc[kind].lr} min={0.0001} max={0.03} log onChange={(lr) => setE({ lr })} />
          <Slider label="Batch size" value={enc[kind].batch} min={8} max={256} int log onChange={(batch) => setE({ batch })} />
          <Slider label="Weight seed" value={enc[kind].seed} min={0} max={99} int onChange={(seed) => setE({ seed })} />
          <Level from="advanced"><Slider label="Hidden units per layer" value={enc[kind].hidden} min={8} max={192} int onChange={(hidden) => setE({ hidden })} /></Level>
        </Group>
      )}
    </>
  );
  return (
    <Lab
      title="Representations"
      lead="Turn many numbers per point into a few, look at the result, and measure what was kept and what was made up."
      toolbar={<Segmented label="View" value={tab} onChange={setTab} options={[{ value: 'map', label: 'One map' }, { value: 'repeat', label: 'Six maps' }, { value: 'layers', label: 'Inside a network' }]} />}
      controls={controls}
    >
      {tab === 'map' ? <OneMap run={run} /> : tab === 'repeat' ? <Repeat base={run} /> : <Inside run={layers} />}
    </Lab>
  );
}

function OneMap({ run }: { run: MapRun }) {
  const loop = useLoop<MapSnap, MapRun>(makeWorker, run, { merge: keepFixed }) as Loop<MapSnap>;
  useSettledMap(loop);
  return <MapView loop={loop} run={run} />;
}
function Inside({ run }: { run: LayerRun }) {
  const loop = useLoop<LayerSnap, LayerRun>(makeWorker, run, { merge: keepFixed }) as Loop<LayerSnap>;
  return <Layers loop={loop} run={run} />;
}
