/** Dataset thumbnails and the compact dataset controls shared by the comparison labs. */
import { useMemo } from 'react';
import { DATASETS, defaultData, generate, taskOf, type DataConfig, type DatasetKind, type Task } from '../data/tabular';
import { usePlayground } from '../store/playground';
import { Button, Segmented, Slider } from './controls';
import { marker, useCanvas } from './plots';
import { useColors } from './theme';

const thumbCache = new Map<string, ReturnType<typeof generate>>();
export function DatasetThumb({ kind, checked, onPick }: { kind: DatasetKind; checked: boolean; onPick(): void }) {
  const c = useColors();
  const info = DATASETS.find((d) => d.kind === kind)!;
  const ds = useMemo(() => {
    const hit = thumbCache.get(kind) ?? generate({ ...defaultData, kind, n: 130, noise: kind === 'overlap' ? 0.2 : 0.12, classes: kind === 'clusters' ? 5 : 2, valFrac: 0, testFrac: 0 });
    thumbCache.set(kind, hit);
    return hit;
  }, [kind]);
  const ref = useCanvas(54, 54, (ctx) => {
    for (let i = 0; i < ds.n; i++) {
      const x = ds.X[i * ds.d];
      const y = ds.task === 'classification' ? ds.X[i * ds.d + 1] : ds.y[i];
      marker(ctx, ds.task === 'classification' ? ds.y[i] : 0, 27 + (x / 3.7) * 26, 27 - (y / 3.7) * 26, 1.45);
      ctx.fillStyle = ds.task === 'classification' ? c.cat[ds.y[i] % 6] : c.ink2;
      ctx.fill();
    }
  }, [ds, c]);
  return (
    <button type="button" className="thumb" role="radio" aria-checked={checked} aria-label={info.label} title={`${info.label}. ${info.about}`} onClick={onPick}>
      <canvas ref={ref} />
    </button>
  );
}

export function DataControls({ value: d, onChange, tasks = ['classification', 'regression'], maxPoints = 800, extra }: {
  value: DataConfig; onChange(d: DataConfig): void; tasks?: Task[]; maxPoints?: number; extra?: React.ReactNode;
}) {
  const task = taskOf(d);
  const own = d.kind === 'custom' || d.kind === 'csv';
  const info = DATASETS.find((q) => q.kind === d.kind);
  const current = usePlayground((s) => s.config.data);
  const set = (p: Partial<DataConfig>) => onChange({ ...d, ...p });
  const pick = (kind: DatasetKind) => onChange({ ...d, kind, points: undefined, names: undefined, classNames: undefined, targetName: undefined, csvTask: undefined, balance: 0.5, classes: kind === 'clusters' ? 4 : kind === 'spirals' ? 2 : d.classes });
  return (
    <>
      {tasks.length > 1 && <Segmented<Task> label="Task" fill value={task} onChange={(v) => { if (v !== task) pick(v === 'classification' ? 'moons' : 'sinusoid'); }} options={[{ value: 'classification', label: 'Classification' }, { value: 'regression', label: 'Regression' }]} />}
      <div className="thumbs" role="radiogroup" aria-label="Dataset">
        {DATASETS.filter((q) => q.task === task).map((q) => <DatasetThumb key={q.kind} kind={q.kind} checked={q.kind === d.kind} onPick={() => pick(q.kind)} />)}
      </div>
      <p className="small muted">{own ? `Your data from the playground: ${d.points?.length} rows.` : <><b style={{ color: 'var(--ink)' }}>{info!.label}.</b> {info!.about}</>}</p>
      {JSON.stringify(current) !== JSON.stringify(d) && <div><Button size="sm" onClick={() => onChange(current)}>Use the playground’s data</Button></div>}
      {!own && <>
        <Slider label="Points" value={d.n} min={40} max={maxPoints} int log onChange={(n) => set({ n })} />
        <Slider label="Noise" value={d.noise} min={0} max={1} step={0.05} onChange={(noise) => set({ noise })} />
        {(d.kind === 'clusters' || d.kind === 'spirals') && <Slider label="Classes" value={d.classes} min={d.kind === 'spirals' ? 2 : 3} max={6} int onChange={(classes) => set({ classes })} />}
        {task === 'classification' && <Slider label="Flipped training labels" value={d.labelNoise} min={0} max={0.5} step={0.01} onChange={(labelNoise) => set({ labelNoise })} />}
      </>}
      {extra}
      <Slider label="Data seed" value={d.seed} min={0} max={999} int onChange={(seed) => set({ seed })} hint={own ? 'Divides the rows between training and validation. The test rows stay the same.' : undefined} />
    </>
  );
}
