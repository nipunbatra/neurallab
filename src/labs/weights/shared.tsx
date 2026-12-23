import { useMemo, type ReactNode } from 'react';
import type { ModelState } from '../../nn/model';
import type { LabConfig } from '../../nn/session';
import { VAL } from '../../data/tabular';
import { Button, Panel, Select, toast } from '../../ui/controls';
import { fmt, pct } from '../../ui/format';
import { CurvePlot, FieldPlot, type PlotPoint } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { bench, fieldOf, openInPlayground, useWeights, type Entry } from './store';

export const metricName = (c: LabConfig) => (bench(c).info.task === 'classification' ? 'accuracy' : 'RMSE');
export const metric = (c: LabConfig, v: number) => (bench(c).info.task === 'classification' ? pct(v) : fmt(v));

/** What a set of weights computes, over the training points (filled) and validation points (hollow). Test points are never drawn here. */
export function Prediction({ config, state, label, height = 230 }: { config: LabConfig; state: ModelState; label: string; height?: number }) {
  const c = useColors();
  const s = bench(config);
  const { info, prep } = s;
  const field = useMemo(() => fieldOf(config, state), [config, state]);
  const reg = info.task === 'regression';
  const pts = useMemo(() => Array.from({ length: prep.ds.n }, (_, i) => i).filter((i) => prep.ds.split[i] <= VAL).map((i): PlotPoint => ({ x: prep.ds.X[i * prep.ds.d], y: reg ? prep.ds.y[i] : prep.ds.d > 1 ? prep.ds.X[i * prep.ds.d + 1] : 0, k: reg ? 0 : prep.ds.y[i], hollow: prep.ds.split[i] === VAL })), [prep, reg]);
  if (reg) {
    const n = 160;
    const D = info.domain;
    const x = Float64Array.from({ length: n }, (_, i) => D.x0 + ((i + 0.5) / n) * (D.x1 - D.x0));
    return <CurvePlot domain={D} height={height} points={pts.map((p) => ({ x: p.x, y: p.y, hollow: p.hollow, color: c.cat[0] }))} curves={[{ name: 'Prediction', x, y: Float64Array.from(field.subarray(0, n)), color: c.ink, width: 2.4 }]} label={label} legend={false} />;
  }
  return <FieldPlot domain={info.domain} field={field} G={60} K={info.classes} points={pts} aspect={0.8} label={label} />;
}

export function Pick({ which, label }: { which: 'a' | 'b'; label: string }) {
  const { models, pick } = useWeights();
  const v = useWeights((s) => s[which]);
  return <Select label={label} value={v ?? ''} onChange={(id) => pick(which, id)} options={models.map((m) => ({ value: m.id, label: m.name }))} />;
}
export const useEntry = (which: 'a' | 'b'): Entry | undefined => useWeights((s) => s.models.find((m) => m.id === s[which]));

export function Keep({ name, note, config, state }: { name: string; note: string; config: LabConfig; state: ModelState }) {
  const add = useWeights((s) => s.add);
  return (
    <>
      <Button size="sm" onClick={() => { add({ name, note, origin: 'made', config, state }); toast(`${name} added to the networks`); }}>Keep this network</Button>
      <Button size="sm" variant="quiet" onClick={() => openInPlayground({ config, state })}>Open in playground</Button>
    </>
  );
}

export const Empty = ({ need }: { need: string }): ReactNode => <Panel title="No networks yet"><p className="prose">{need} Train some on the Networks tab, or bring in checkpoints from the playground.</p></Panel>;
