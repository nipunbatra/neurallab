import { useEffect, useRef, type ComponentType } from 'react';
import { useLoop, type Loop } from '../../lib/loop';
import { go, useRoute } from '../../lib/router';
import { Tabs } from '../../ui/controls';
import type { TrainSnap, WeightsConfig } from '../../workers/weights.worker';
import { Adapt } from './Adapt';
import { Compress } from './Compress';
import { Inside } from './Inside';
import { Merge } from './Merge';
import { Models } from './Models';
import { useWeights } from './store';

const VIEWS: { value: string; label: string; page: ComponentType<{ loop: Loop<TrainSnap> }> }[] = [
  { value: 'models', label: 'Networks', page: Models },
  { value: 'merge', label: 'Paths and merging', page: Merge },
  { value: 'compress', label: 'Perturb and compress', page: Compress },
  { value: 'adapt', label: 'Freeze and adapt', page: Adapt },
  { value: 'inside', label: 'Inside the matrices', page: Inside },
];
const create = () => new Worker(new URL('../../workers/weights.worker.ts', import.meta.url), { type: 'module' });

export default function Page() {
  const sub = useRoute().path.split('/')[1];
  const view = VIEWS.find((v) => v.value === sub) ?? VIEWS[0];
  const View = view.page;
  const plan = useWeights((s) => s.plan);
  const trained = useWeights((s) => s.trained);
  const first = useRef(useWeights.getState().models.length === 0);
  const loop = useLoop<TrainSnap, WeightsConfig>(create, { kind: 'train', ...plan });
  // Train the default family once on the first visit, so every view has networks to work with.
  const waiting = !loop.busy && !!loop.snap;
  useEffect(() => { if (waiting && first.current) { first.current = false; loop.play(); } }, [waiting]);
  const ready = loop.snap?.models;
  useEffect(() => { if (ready?.length) trained(ready.map((m) => ({ name: m.name, note: m.note, config: m.config, state: m.state }))); }, [ready]);
  const bar = useRef<HTMLDivElement>(null);
  useEffect(() => { bar.current?.querySelector('[aria-selected=true]')?.scrollIntoView({ block: 'nearest', inline: 'center' }); }, [view.value]);
  return (
    <>
      <div className="page" style={{ paddingBottom: 0 }} ref={bar}><Tabs label="Topic" value={view.value} options={VIEWS} onChange={(v) => go(`weights/${v}`)} /></div>
      <View key={view.value} loop={loop} />
    </>
  );
}
