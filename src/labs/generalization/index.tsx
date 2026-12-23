import { Tabs } from '../../ui/controls';
import { go, useRoute } from '../../lib/router';
import { BiasVariance } from './BiasVariance';
import { Descent } from './Descent';
import { Regularizers } from './Regularizers';
import { Shift } from './Shift';

type View = 'regularizers' | 'bias' | 'descent' | 'shift';
const VIEWS: { value: View; label: string }[] = [
  { value: 'regularizers', label: 'Regularizers' }, { value: 'bias', label: 'Bias and variance' }, { value: 'descent', label: 'Double descent' }, { value: 'shift', label: 'Distribution shift' },
];

export default function Generalization() {
  const q = useRoute().query.get('view') as View | null;
  const view = VIEWS.some((v) => v.value === q) ? q! : 'regularizers';
  const tabs = <div><Tabs<View> label="Experiment" value={view} onChange={(v) => go('generalization', `view=${v}`)} options={VIEWS} /></div>;
  return view === 'bias' ? <BiasVariance tabs={tabs} /> : view === 'descent' ? <Descent tabs={tabs} /> : view === 'shift' ? <Shift tabs={tabs} /> : <Regularizers tabs={tabs} />;
}
