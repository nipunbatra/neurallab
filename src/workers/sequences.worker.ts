import { ForecastLab, parsePower, type ForecastConfig } from '../seq/forecast-lab';
import { GraphLab, type GraphConfig } from '../seq/graph-lab';
import type { Series } from '../seq/series';
import { serve } from './loop';

let power: Series | null = null;

/** `base` is the address of the page, because a worker script lives in another folder. */
serve<(ForecastConfig & { base: string }) | GraphConfig>(async (cfg, busy) => {
  if (cfg.part === 'graph') return new GraphLab(cfg);
  if (cfg.series === 'power' && !power) {
    busy('Loading the power data');
    const r = await fetch(new URL('data/power.json', cfg.base));
    if (!r.ok) throw new Error(`The power data could not be loaded (status ${r.status})`);
    power = parsePower(await r.json());
  }
  return new ForecastLab(cfg, power ?? undefined);
});
