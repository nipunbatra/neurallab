import { useEffect, useMemo, useState } from 'react';
import { useBatch } from '../../lib/jobs';
import type { Job } from '../../nn/jobs';
import { OPTIMIZERS, defaultOptimizer, type OptimizerKind } from '../../nn/optim';
import { defaultConfig, type LabConfig } from '../../nn/session';
import type { Directions } from '../../optim/landscape';
import { usePlayground } from '../../store/playground';
import { LineChart } from '../../ui/charts';
import { Button, Check, Group, Lab, Level, Note, Panel, Progress, Select, Slider, Stats } from '../../ui/controls';
import { fmt, int, pct } from '../../ui/format';
import { MarkerKey } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { SurfaceMap } from './SurfaceMap';

const DIRS: { value: Directions; label: string }[] = [
  { value: 'trajectory', label: 'Plane closest to the paths' },
  { value: 'endpoints', label: 'Start to finish, plus random' },
  { value: 'randomFilter', label: 'Random, scaled per unit' },
  { value: 'random', label: 'Random, unit length' },
];
const RATE: Record<OptimizerKind, number> = { sgd: 0.3, momentum: 0.05, nesterov: 0.05, rmsprop: 0.01, adam: 0.02, adamw: 0.02 };

export function NetworkSlice({ tabs }: { tabs: React.ReactNode }) {
  const c = useColors();
  const mine = usePlayground((s) => s.config);
  const [source, setSource] = useState<'moons' | 'spirals' | 'circles' | 'mine'>('moons');
  const [width, setWidth] = useState(8);
  const [depth, setDepth] = useState(2);
  const [on, setOn] = useState<Record<OptimizerKind, boolean>>({ sgd: true, momentum: false, nesterov: false, rmsprop: false, adam: true, adamw: false });
  const [epochs, setEpochs] = useState(80);
  const [directions, setDirections] = useState<Directions>('trajectory');
  const [grid, setGrid] = useState(41);
  const [seed, setSeed] = useState(1);
  const [radius, setRadius] = useState(1);
  const batch = useBatch<Extract<Job, { kind: 'slice' }>>();
  const kinds = OPTIMIZERS.filter((o) => on[o.value]);
  const [ran, setRan] = useState<OptimizerKind[]>([]);

  const config: LabConfig = useMemo(() => source === 'mine' ? mine : {
    ...defaultConfig, data: { ...defaultConfig.data, kind: source, n: 300 },
    net: { ...defaultConfig.net, hidden: new Array<number>(depth).fill(width) },
  }, [source, mine, width, depth]);
  const run = () => {
    if (!kinds.length) return;
    setRan(kinds.map((k) => k.value));
    void batch.run([{ kind: 'slice', config, epochs, directions, grid, seed, radius, optimizers: kinds.map((k) => ({ ...defaultOptimizer, kind: k.value, lr: RATE[k.value] })) }]);
  };
  useEffect(run, []);
  const s = batch.results[0];
  const color = (o: OptimizerKind) => c.cat[OPTIMIZERS.findIndex((q) => q.value === o)];
  const name = (o: OptimizerKind) => OPTIMIZERS.find((q) => q.value === o)!.label;

  return (
    <Lab title="Optimization" lead="A network’s loss lives in a space with one dimension per parameter. You can only ever look at a slice, so this view says exactly which slice you are seeing."
      controls={<>
        <Group title="Network">
          <Select label="Problem" value={source} onChange={setSource} options={[{ value: 'moons', label: 'Moons' }, { value: 'circles', label: 'Circles' }, { value: 'spirals', label: 'Spirals' }, { value: 'mine', label: 'Setup from the playground' }]} />
          {source !== 'mine' && <><Slider label="Hidden layers" value={depth} min={1} max={5} int onChange={setDepth} /><Slider label="Units per layer" value={width} min={2} max={24} int onChange={setWidth} /></>}
          <Slider label="Epochs" value={epochs} min={10} max={300} int onChange={setEpochs} />
        </Group>
        <Group title="Optimizers">
          {OPTIMIZERS.map((o) => <Check key={o.value} label={<span className="row tight"><MarkerKey k={OPTIMIZERS.indexOf(o)} color={color(o.value)} />{o.label}</span>} checked={on[o.value]} onChange={(v) => setOn({ ...on, [o.value]: v })} />)}
        </Group>
        <Group title="Slice">
          <Select label="Directions" value={directions} onChange={setDirections} options={DIRS} />
          {directions.startsWith('random') && <Slider label="Half-width" value={radius} min={0.1} max={5} step={0.1} onChange={setRadius} />}
          <Level from="advanced"><Slider label="Grid points per side" value={grid} min={15} max={81} int onChange={setGrid} /><Slider label="Seed for random directions" value={seed} min={1} max={50} int onChange={setSeed} /></Level>
          <Button variant="primary" onClick={run} disabled={batch.running || !kinds.length}>Train and map</Button>
        </Group>
      </>}>
      <div>{tabs}</div>
      {batch.running && <Progress value={batch.progress} label={batch.progress < 0.5 ? 'Training the networks' : 'Measuring the loss across the slice'} onStop={batch.stop} />}
      {batch.error && <Note kind="bad">{batch.error}</Note>}
      {s ? <>
        <Panel title={`A plane through ${int(s.parameters)}-dimensional weight space`} note={s.description}>
          <SurfaceMap values={s.loss} rows={s.G} cols={s.G} domain={{ x0: s.a0, x1: s.a1, y0: s.b0, y1: s.b1 }} aspect={0.62} xLabel="Direction 1" yLabel="Direction 2" zLabel="Training loss" label="Training loss over a plane in weight space"
            paths={s.paths.map((p, i) => ({ key: ran[i], name: name(ran[i]), color: color(ran[i]), k: OPTIMIZERS.findIndex((o) => o.value === ran[i]), x: p.a, y: p.b }))} start={[s.paths[0].a[0], s.paths[0].b[0]]} />
          <div className="row small">{ran.map((o) => <span key={o} className="row tight"><MarkerKey k={OPTIMIZERS.findIndex((q) => q.value === o)} color={color(o)} />{name(o)} finishes here</span>)}<span className="muted">Open circle: shared starting weights{s.paths[0].inPlane < 0.9 ? ', projected onto the plane' : ''}.</span></div>
        </Panel>
        <Panel title="How much of the journey this plane shows" w={5} note="Paths are projected onto the plane. When the share is low, the colour under a path is not the loss that optimizer had.">
          <div className="scroll-x"><table className="data"><thead><tr><th>Optimizer</th><th className="n">Movement inside the plane</th><th className="n">Final loss</th></tr></thead>
            <tbody>{s.paths.map((p, i) => <tr key={ran[i]}><td>{name(ran[i])}</td><td className="n">{pct(p.inPlane, 0)}</td><td className="n">{fmt(p.loss[p.loss.length - 1])}</td></tr>)}</tbody></table></div>
          <div style={{ marginTop: 12 }}><Stats items={[...(s.explained ? [{ label: 'Direction 1 holds', value: pct(s.explained[0], 0) }, { label: 'Direction 2 holds', value: pct(s.explained[1], 0) }] : []), { label: 'Cosine between directions', value: (Math.abs(s.cosine) < 0.005 ? 0 : s.cosine).toFixed(2).replace('-', '−') }]} /></div>
          <p className="small muted" style={{ marginTop: 10 }}>Principal directions of a path tend to look smooth and curved even for random walks, so do not read a valley’s shape as a property of the whole landscape.</p>
        </Panel>
        <Panel title="True training loss along each path" w={7} note="Measured at the actual weights, not on the slice.">
          <LineChart height={260} logY xLabel="Epoch" yLabel="Training loss" series={s.paths.map((p, i) => ({ name: name(ran[i]), color: color(ran[i]), x: p.epoch, y: p.loss }))} />
        </Panel>
      </> : !batch.running && <Panel><Note>Press Train and map to begin.</Note></Panel>}
    </Lab>
  );
}
