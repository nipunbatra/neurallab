import { Segmented } from '../../ui/controls';
import type { Part } from './index';

export const PartSwitch = ({ part, setPart }: { part: Part; setPart(p: Part): void }) => (
  <Segmented<Part> label="Kind of data" fill value={part} onChange={setPart} options={[{ value: 'forecast', label: 'Time series' }, { value: 'graph', label: 'Graphs' }]} />
);
