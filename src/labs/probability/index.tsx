import { useEffect, useRef, type ComponentType } from 'react';
import { go, useRoute } from '../../lib/router';
import { Tabs } from '../../ui/controls';
import { Estimate } from './Estimate';
import { Mixtures } from './Mixtures';
import { Process } from './Process';
import { Regression } from './Regression';
import { Sampling } from './Sampling';
import { Sensors } from './Sensors';
import { Uncertainty } from './Uncertainty';
import { Variational } from './Variational';

const VIEWS: { value: string; label: string; page: ComponentType }[] = [
  { value: 'estimate', label: 'Prior to posterior', page: Estimate },
  { value: 'regression', label: 'Bayesian regression', page: Regression },
  { value: 'gp', label: 'Gaussian processes', page: Process },
  { value: 'sensors', label: 'Sensor placement', page: Sensors },
  { value: 'mixtures', label: 'Mixtures and EM', page: Mixtures },
  { value: 'sampling', label: 'Monte Carlo', page: Sampling },
  { value: 'variational', label: 'Variational inference', page: Variational },
  { value: 'uncertainty', label: 'Kinds of uncertainty', page: Uncertainty },
];

export default function Page() {
  const sub = useRoute().path.split('/')[1];
  const view = VIEWS.find((v) => v.value === sub) ?? VIEWS[0];
  const View = view.page;
  const bar = useRef<HTMLDivElement>(null);
  useEffect(() => { bar.current?.querySelector('[aria-selected=true]')?.scrollIntoView({ block: 'nearest', inline: 'center' }); }, [view.value]);
  return (
    <>
      <div className="page" style={{ paddingBottom: 0 }} ref={bar}><Tabs label="Topic" value={view.value} options={VIEWS} onChange={(v) => go(`probability/${v}`)} /></div>
      <View key={view.value} />
    </>
  );
}
