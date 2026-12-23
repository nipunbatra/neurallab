import type { ReactNode } from 'react';
import { Panel } from '../../ui/controls';

/** Keeps what this run showed apart from what is known in general. */
export function Evidence({ observed, general }: { observed: ReactNode; general: ReactNode }) {
  return (
    <Panel title="What to conclude">
      <div className="evidence">
        <div><h3>Observed in this experiment</h3>{observed}</div>
        <div><h3>Known more generally</h3>{general}</div>
      </div>
    </Panel>
  );
}
