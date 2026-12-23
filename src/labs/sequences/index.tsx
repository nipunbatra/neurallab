import { useState } from 'react';
import { useRoute } from '../../lib/router';
import { Forecasting } from './Forecasting';
import { Graphs } from './Graphs';
import './style.css';

export type Part = 'forecast' | 'graph';

export default function SequencesPage() {
  const route = useRoute();
  const [part, setPart] = useState<Part>(route.query.get('part') === 'graph' ? 'graph' : 'forecast');
  return part === 'forecast' ? <Forecasting setPart={setPart} /> : <Graphs setPart={setPart} />;
}
