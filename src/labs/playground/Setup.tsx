import { useMemo, useState } from 'react';
import {
  DATASETS, FEATURES, SHIFTS, defaultData, generate, taskOf, type DataConfig, type DatasetKind, type ScalerKind, type Task,
} from '../../data/tabular';
import { ACTIVATIONS, INITS } from '../../nn/layers';
import { OPTIMIZERS, SCHEDULES, scheduleFactor } from '../../nn/optim';
import type { LabConfig, LossChoice, NetConfig } from '../../nn/session';
import { usePlayground } from '../../store/playground';
import { Button, Check, Group, Level, Segmented, Select, Slider } from '../../ui/controls';
import { marker, useCanvas } from '../../ui/plots';
import { useColors, useLevel } from '../../ui/theme';
import { CsvDialog } from './CsvDialog';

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

export function Setup() {
  const { config, patch, setTrain, info } = usePlayground();
  const [csv, setCsv] = useState(false);
  const adv = useLevel('advanced');
  const task = taskOf(config.data);
  const d = config.data;
  const t = config.train;
  const o = t.optimizer;
  const data = (p: Partial<DataConfig>) => patch((c) => ({ ...c, data: { ...c.data, ...p } }));
  const net = (p: Partial<NetConfig>) => patch((c) => ({ ...c, net: { ...c.net, ...p } }));
  const opt = (p: Partial<typeof o>) => setTrain({ optimizer: { ...o, ...p } });
  const pick = (kind: DatasetKind) => data({ kind, points: undefined, names: undefined, classNames: undefined, targetName: undefined, csvTask: undefined, balance: 0.5, classes: kind === 'clusters' ? 4 : kind === 'spirals' ? 2 : d.classes });
  const setTask = (v: Task) => { if (v !== task) pick(v === 'classification' ? 'moons' : 'sinusoid'); };
  const own = d.kind === 'custom' || d.kind === 'csv';
  const infoRow = DATASETS.find((q) => q.kind === d.kind);
  const dims = info?.dataset.d ?? 2;
  const draw = () => {
    if (!info) return;
    const ds = info.dataset;
    if (task === 'regression' || ds.d !== 2) {
      data({ ...defaultData, kind: 'custom', csvTask: 'classification', points: defaultPoints() });
      return;
    }
    data({ kind: 'custom', csvTask: 'classification', points: Array.from({ length: Math.min(ds.n, 400) }, (_, i) => ({ x: [ds.X[2 * i], ds.X[2 * i + 1]], y: ds.y[i] })), dims: 2, shift: 'none' });
  };

  return (
    <aside className="setup panel" aria-label="Set up the experiment">
      <Group title="Data">
        <Segmented<Task> label="Task" fill value={task} onChange={setTask} options={[{ value: 'classification', label: 'Classification' }, { value: 'regression', label: 'Regression' }]} />
        <div className="thumbs" role="radiogroup" aria-label="Dataset">
          {DATASETS.filter((q) => q.task === task).map((q) => <DatasetThumb key={q.kind} kind={q.kind} checked={q.kind === d.kind} onPick={() => pick(q.kind)} />)}
        </div>
        <p className="small muted">{own ? (d.kind === 'csv' ? `Imported table: ${d.points?.length} rows, predicting ${d.targetName}. It never leaves this browser.` : 'Your own points. Click the prediction plot to add more, drag to move them.') : <><b style={{ color: 'var(--ink)' }}>{infoRow!.label}.</b> {infoRow!.about}</>}</p>
        <div className="row tight">
          <Button size="sm" icon="pencil" onClick={draw} pressed={d.kind === 'custom' || undefined}>Draw points</Button>
          <Button size="sm" icon="up" onClick={() => setCsv(true)}>Import CSV</Button>
        </div>
        {!own && <>
          <Slider label="Points" value={d.n} min={40} max={2000} int log onChange={(n) => data({ n })} />
          <Slider label="Noise" value={d.noise} min={0} max={1} step={0.05} onChange={(noise) => data({ noise })} />
          {(d.kind === 'clusters' || d.kind === 'spirals') && <Slider label="Classes" value={d.classes} min={d.kind === 'spirals' ? 2 : 3} max={6} int onChange={(classes) => data({ classes })} />}
        </>}
        <Level from="advanced">
          {!own && task === 'classification' && <>
            {infoRow?.classes === 2 && !(d.kind === 'spirals' && d.classes > 2) && <Slider label="Share in class A" value={d.kind === 'imbalance' && d.balance === 0.5 ? 0.92 : d.balance} min={0.05} max={0.95} step={0.01} onChange={(balance) => data({ balance })} />}
            <Slider label="Flipped training labels" value={d.labelNoise} min={0} max={0.5} step={0.01} onChange={(labelNoise) => data({ labelNoise })} />
          </>}
          {!own && <>
            <Slider label="Outliers" value={d.outliers} min={0} max={0.3} step={0.01} onChange={(outliers) => data({ outliers })} />
            <Slider label="Input dimensions" value={task === 'regression' ? Math.max(1, d.dims - 1) : d.dims} min={task === 'regression' ? 1 : 2} max={12} int onChange={(v) => data({ dims: task === 'regression' ? v + 1 : v })} hint={dims > (task === 'regression' ? 1 : 2) ? 'Extra dimensions are pure noise. Plots hold them at their training mean.' : undefined} />
          </>}
          <Slider label="Validation share" value={d.valFrac} min={0} max={0.5} step={0.05} onChange={(valFrac) => data({ valFrac })} />
          <Slider label="Test share" value={d.testFrac} min={0} max={0.5} step={0.05} onChange={(testFrac) => data({ testFrac })} />
          <Select label="Shift applied to the test set" value={d.shift} options={SHIFTS.filter((s) => s.value !== 'prior' || task === 'classification')} onChange={(shift) => data({ shift })} />
          {d.shift !== 'none' && <Slider label="Shift strength" value={d.shiftAmount} min={0} max={1} step={0.05} onChange={(shiftAmount) => data({ shiftAmount })} />}
          <Slider label="Data seed" value={d.seed} min={0} max={999} int onChange={(seed) => data({ seed })} />
        </Level>
      </Group>

      <Group title="Model" open={adv}>
        {!config.graph && <Select label="Activation" value={config.net.activation} options={ACTIVATIONS} onChange={(activation) => net({ activation })} />}
        {dims <= 2 && (
          <div className="field">
            <span className="label">Inputs the network sees</span>
            <div className="chips">
              {FEATURES.filter((f) => dims > 1 || !f.needs2).map((f) => {
                const on = config.features.includes(f.id);
                return <button key={f.id} type="button" className="chip" aria-pressed={on} onClick={() => patch((c) => { const next = on ? c.features.filter((q) => q !== f.id) : [...c.features, f.id]; return next.length ? { ...c, features: next } : c; })}>{dims === 1 ? f.label.replace('₁', '') : f.label}</button>;
              })}
            </div>
          </div>
        )}
        <Level from="advanced">
          <Select<ScalerKind> label="Input scaling" value={config.scaler} options={[{ value: 'standard', label: 'Standardize' }, { value: 'minmax', label: 'Min–max to [−1, 1]' }, { value: 'none', label: 'None' }]} onChange={(scaler) => patch((c) => ({ ...c, scaler }))} hint="Fitted on training rows only." />
          {!config.graph && <>
            <Select label="Initialization" value={config.net.init} options={INITS} onChange={(init) => net({ init })} />
            <Slider label="Initialization scale" value={config.net.initScale} min={0.01} max={10} log onChange={(initScale) => net({ initScale })} />
            <Select label="Normalization" value={config.net.norm} options={[{ value: 'none', label: 'None' }, { value: 'batch', label: 'Batch norm' }, { value: 'layer', label: 'Layer norm' }]} onChange={(norm) => net({ norm })} />
            <Slider label="Dropout" value={config.net.dropout} min={0} max={0.8} step={0.05} onChange={(dropout) => net({ dropout })} />
            <Check label="Residual connections between equal-width layers" checked={config.net.residual} onChange={(residual) => net({ residual })} />
          </>}
          <Slider label="Weight seed" value={config.seed} min={0} max={999} int onChange={(seed) => patch((c) => ({ ...c, seed }))} />
        </Level>
      </Group>

      <Group title="Training">
        <Slider label="Learning rate" value={o.lr} min={0.0001} max={10} log onChange={(lr) => opt({ lr })} />
        <Select label="Optimizer" value={o.kind} options={OPTIMIZERS} onChange={(kind) => opt({ kind })} />
        <Slider label="Batch size" value={t.batchSize} min={1} max={512} int log onChange={(batchSize) => setTrain({ batchSize })} />
        <Level from="advanced">
          {task === 'regression' && <Select<LossChoice> label="Loss" value={config.loss === 'auto' ? 'mse' : config.loss} options={[{ value: 'mse', label: 'Mean squared error' }, { value: 'huber', label: 'Huber' }, { value: 'gaussianNLL', label: 'Gaussian likelihood (learns noise)' }]} onChange={(loss) => patch((c): LabConfig => ({ ...c, loss }))} />}
          <Slider label="Epochs" value={t.epochs} min={10} max={5000} int log onChange={(epochs) => setTrain({ epochs })} />
          <div className="row" style={{ flexWrap: 'nowrap', alignItems: 'end' }}>
            <div className="grow"><Select label="Learning-rate schedule" value={t.schedule} options={SCHEDULES} onChange={(schedule) => setTrain({ schedule })} /></div>
            <ScheduleSpark kind={t.schedule} />
          </div>
          {(o.kind === 'momentum' || o.kind === 'nesterov') && <Slider label="Momentum" value={o.momentum} min={0} max={0.99} step={0.01} onChange={(momentum) => opt({ momentum })} />}
          <Slider label="Weight decay (L2)" value={o.weightDecay} min={0} max={0.3} step={0.001} onChange={(weightDecay) => opt({ weightDecay })} hint={o.kind === 'adamw' ? 'Decoupled: shrinks weights directly.' : undefined} />
          <Slider label="L1 penalty" value={t.l1} min={0} max={0.05} step={0.0005} onChange={(l1) => setTrain({ l1 })} />
          <Select label="Gradient clipping" value={t.clip} options={[{ value: 'none', label: 'Off' }, { value: 'norm', label: 'By global norm' }, { value: 'value', label: 'By value' }]} onChange={(clip) => setTrain({ clip })} />
          {t.clip !== 'none' && <Slider label="Clip at" value={t.clipLimit} min={0.01} max={10} log onChange={(clipLimit) => setTrain({ clipLimit })} />}
          <Check label="Stop early when validation loss stalls" checked={t.earlyStopping} onChange={(earlyStopping) => setTrain({ earlyStopping })} />
          {t.earlyStopping && <Slider label="Patience, in epochs" value={t.patience} min={5} max={300} int log onChange={(patience) => setTrain({ patience })} />}
        </Level>
        <Level from="research">
          {(o.kind === 'adam' || o.kind === 'adamw') && <Slider label="β₁" value={o.beta1} min={0} max={0.999} step={0.001} onChange={(beta1) => opt({ beta1 })} />}
          {['adam', 'adamw', 'rmsprop'].includes(o.kind) && <>
            <Slider label={o.kind === 'rmsprop' ? 'Smoothing α' : 'β₂'} value={o.beta2} min={0.5} max={0.9999} step={0.0001} onChange={(beta2) => opt({ beta2 })} />
            <Slider label="ε" value={o.eps} min={1e-10} max={1e-1} log onChange={(eps) => opt({ eps })} />
          </>}
          <Slider label="Shuffling seed" value={t.seed} min={0} max={999} int onChange={(seed) => patch((c) => ({ ...c, train: { ...c.train, seed } }))} />
        </Level>
      </Group>
      <CsvDialog open={csv} onClose={() => setCsv(false)} />
    </aside>
  );
}

const defaultPoints = () => [
  [-1.6, 1.2, 0], [-1.1, 0.4, 0], [-2.1, 0.3, 0], [-0.6, 1.6, 0], [-1.4, -0.6, 0], [-0.4, 0.5, 0], [-2.4, 1.4, 0], [-1.8, -1.2, 0],
  [1.4, -0.9, 1], [0.9, 0.2, 1], [2.0, 0.1, 1], [1.7, 1.0, 1], [0.6, -1.5, 1], [2.3, -1.4, 1], [1.2, -2.0, 1], [0.7, 1.4, 1],
].map(([a, b, y]) => ({ x: [a, b], y }));

function ScheduleSpark({ kind }: { kind: Parameters<typeof scheduleFactor>[0] }) {
  const c = useColors();
  const pts = Array.from({ length: 40 }, (_, i) => `${(i / 39) * 54 + 3},${28 - scheduleFactor(kind, i, 39.001) * 24}`).join(' ');
  return <svg width="60" height="32" aria-hidden="true"><polyline points={pts} fill="none" stroke={c.ink2} strokeWidth="2" strokeLinejoin="round" /></svg>;
}
