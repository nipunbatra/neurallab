import { useEffect, useState } from 'react';
import { go, useRoute } from '../../lib/router';
import { useExperiments } from '../../store/experiments';
import { Tabs } from '../../ui/controls';
import { Runs } from './Runs';
import { Sweep } from './Sweep';

type View = 'runs' | 'sweep';
export default function Experiments() {
  const load = useExperiments((s) => s.load);
  const q = useRoute().query.get('view');
  const [group, setGroup] = useState<string | null>(null);
  useEffect(() => { void load(); }, []);
  const view: View = q === 'sweep' ? 'sweep' : 'runs';
  const tabs = <div><Tabs<View> label="View" value={view} onChange={(v) => go('experiments', `view=${v}`)} options={[{ value: 'runs', label: 'Saved runs' }, { value: 'sweep', label: 'Sweep' }]} /></div>;
  return view === 'sweep' ? <Sweep tabs={tabs} onSaved={(g) => { setGroup(g); go('experiments', 'view=runs'); }} /> : <Runs tabs={tabs} group={group} setGroup={setGroup} />;
}
