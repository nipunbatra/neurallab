import { useCallback, useEffect, useMemo, useState } from 'react';
import { defaultGen, type GenConfig, type ModelKind, type SamplerConfig } from '../../gen/models';
import { defaultView, type GenRun, type GenSnap, type GenView } from '../../gen/task';
import { TARGETS, type TargetKind } from '../../gen/targets';
import { useLoop, type Loop } from '../../lib/loop';
import { LineChart } from '../../ui/charts';
import { Button, Check, Group, Lab, Level, Note, Panel, RunBar, Segmented, Select, Slider, Stats } from '../../ui/controls';
import { duration, fmt, int, pct } from '../../ui/format';
import { Tex } from '../../ui/math';
import { useColors, useLevel } from '../../ui/theme';
import { MODELS, MODEL_ORDER, PRESET } from './about';
import { Compare } from './Compare';
import { CloudKey, PlanePlot, TargetThumb, cloud } from './plane';
import './generative.css';
import { AeViews, GanViews, ModeCoverage, NvpDensity, NvpLayers, TimeView, VaeViews } from './Views';

export const makeWorker = () => new Worker(new URL('../../workers/generative.worker.ts', import.meta.url), { type: 'module' });
/** Held-out points travel only with full snapshots. */
export const keepHeldout = (prev: GenSnap | null, next: GenSnap): GenSnap => ({ ...next, heldout: next.heldout ?? prev?.heldout });

/** Training from a snapshot that lags behind: ask for a fresh sample once training pauses. */
export function useSettled(loop: Loop<GenSnap>): void {
  const stale = !!loop.snap && !loop.running && loop.snap.sampleStep !== loop.snap.step;
  useEffect(() => { if (stale) void loop.call('settle', [], true); }, [stale]);
}

const initial: GenRun = { gen: { ...defaultGen, ...PRESET.flow }, target: 'moons', drawn: [], n: 2000, dataSeed: 1, budget: 4000 };

export default function Generative() {
  const [run, setRun] = useState<GenRun>(initial);
  const [tab, setTab] = useState<'one' | 'all'>('one');
  const [sampler, setSampler] = useState<SamplerConfig>(defaultView.sampler);
  const gen = (p: Partial<GenConfig>) => setRun((r) => ({ ...r, gen: { ...r.gen, ...p } }));
  return (
    <Lab
      title="Generative models"
      lead="Six ways to learn a distribution from samples and draw new points from it. In two dimensions you can see everything they do."
      toolbar={<Segmented label="View" value={tab} onChange={setTab} options={[{ value: 'one', label: 'One model' }, { value: 'all', label: 'Side by side' }]} />}
      controls={<Controls run={run} setRun={setRun} gen={gen} sampler={sampler} setSampler={setSampler} one={tab === 'one'} />}
    >
      {tab === 'one' ? <One run={run} sampler={sampler} /> : <Compare run={run} sampler={sampler} />}
    </Lab>
  );
}

function Controls({ run, setRun, gen, sampler, setSampler, one }: { run: GenRun; setRun: React.Dispatch<React.SetStateAction<GenRun>>; gen(p: Partial<GenConfig>): void; sampler: SamplerConfig; setSampler(s: SamplerConfig): void; one: boolean }) {
  const g = run.gen;
  const info = TARGETS.find((t) => t.kind === run.target)!;
  const adv = useLevel('advanced');
  const show = (...k: ModelKind[]) => !one || k.includes(g.model);
  return (
    <>
      <Group title="Target distribution">
        <div className="thumbs" role="radiogroup" aria-label="Target distribution">
          {TARGETS.map((t) => <TargetThumb key={t.kind} kind={t.kind} drawn={run.drawn} checked={run.target === t.kind} onPick={() => setRun((r) => ({ ...r, target: t.kind as TargetKind }))} />)}
        </div>
        <p className="small muted"><b style={{ color: 'var(--ink)' }}>{info.label}.</b> {info.about}</p>
        {run.target === 'drawn' && <DrawPad drawn={run.drawn} onChange={(drawn) => setRun((r) => ({ ...r, drawn }))} />}
        <Level from="advanced">
          <Slider label="Training points" value={run.n} min={50} max={5000} int log onChange={(n) => setRun((r) => ({ ...r, n }))} />
          <Slider label="Data seed" value={run.dataSeed} min={0} max={99} int onChange={(dataSeed) => setRun((r) => ({ ...r, dataSeed }))} />
        </Level>
      </Group>
      <Group title="Model">
        {one && <Select<ModelKind> label="Model" value={g.model} options={MODEL_ORDER.map((m) => ({ value: m, label: MODELS[m].label }))} onChange={(model) => gen({ model, ...PRESET[model] })} />}
        {show('ae') && one && <Segmented showLabel label="Numbers per code" value={g.latent} onChange={(latent) => gen({ latent })} options={[{ value: 1, label: 'One' }, { value: 2, label: 'Two' }]} />}
        {show('vae') && <Slider label="β, weight of the KL term" value={g.beta} min={0.01} max={20} log onChange={(beta) => gen({ beta })} />}
        {show('nvp') && <Slider label="Coupling layers" value={g.couplings} min={2} max={14} int onChange={(couplings) => gen({ couplings })} />}
        {show('gan') && <Slider label="Gradient penalty γ" value={g.r1} min={0} max={5} step={0.05} onChange={(r1) => gen({ r1 })} hint={one ? 'Zero gives the original game, whose losses drift further from the tie.' : undefined} />}
        {show('diffusion') && <>
          <Slider label="Noise levels" value={g.T} min={10} max={400} int log onChange={(T) => gen({ T })} />
          <Segmented showLabel label="Noise schedule" value={g.schedule} onChange={(schedule) => gen({ schedule })} options={[{ value: 'cosine', label: 'Cosine' }, { value: 'linear', label: 'Linear' }]} />
        </>}
        <Level from="advanced">
          {show('vae') && <Slider label="Decoder noise σ" value={g.sigmaX} min={0.02} max={1} log onChange={(sigmaX) => gen({ sigmaX })} />}
          {one && <Slider label="Hidden units per layer" value={g.width} min={8} max={128} int onChange={(width) => gen({ width })} />}
          {one && !['nvp', 'ae', 'vae'].includes(g.model) && <Slider label="Hidden layers" value={g.depth} min={1} max={5} int onChange={(depth) => gen({ depth })} />}
        </Level>
      </Group>
      {(show('diffusion') || show('flow')) && (
        <Group title="Sampling">
          {show('diffusion') && <Segmented showLabel label="Diffusion sampler" value={sampler.diffusion} onChange={(diffusion) => setSampler({ ...sampler, diffusion })} options={[{ value: 'ddpm', label: 'DDPM' }, { value: 'ddim', label: 'DDIM' }]} />}
          {show('flow') && <Segmented showLabel label="Flow solver" value={sampler.ode} onChange={(ode) => setSampler({ ...sampler, ode })} options={[{ value: 'heun', label: 'Heun' }, { value: 'euler', label: 'Euler' }]} />}
          {(!one || g.model === 'flow' || sampler.diffusion === 'ddim') && <Slider label={one ? 'Steps' : 'Steps for DDIM and the flow solver'} value={sampler.steps} min={1} max={60} int onChange={(steps) => setSampler({ ...sampler, steps })} hint="Changing the sampler does not retrain the model." />}
          {one && g.model === 'diffusion' && sampler.diffusion === 'ddpm' && <p className="small muted">DDPM visits every noise level and adds fresh noise at each one.</p>}
        </Group>
      )}
      <Group title="Training" open={adv || !one}>
        <Slider label="Learning rate" value={g.lr} min={0.0001} max={0.05} log onChange={(lr) => gen({ lr })} />
        <Slider label="Batch size" value={g.batch} min={16} max={512} int log onChange={(batch) => gen({ batch })} />
        <Slider label="Stop after" value={run.budget} min={200} max={20000} int log onChange={(budget) => setRun((r) => ({ ...r, budget }))} hint="Steps. Press Train again to continue." />
        <Level from="advanced"><Slider label="Weight seed" value={g.seed} min={0} max={99} int onChange={(seed) => gen({ seed })} /></Level>
      </Group>
    </>
  );
}

function DrawPad({ drawn, onChange }: { drawn: number[]; onChange(d: number[]): void }) {
  const [local, setLocal] = useState(drawn);
  const points = useMemo(() => cloud(local, 0), [local]);
  return (
    <div className="stack tight">
      <PlanePlot
        points={points} radius={2.4} axes={false} label="Drawing area for your own distribution"
        onPointer={(e) => {
          if (e.type === 'up') { if (local !== drawn) onChange(local); return; }
          const [x, y] = local.slice(-2);
          if (e.type === 'down' || (down && Math.hypot(e.x - x, e.y - y) > 0.12)) { down = true; if (local.length < 1200) setLocal([...local, +e.x.toFixed(3), +e.y.toFixed(3)]); }
        }}
      />
      <div className="row between"><span className="small muted">{local.length ? `${int(local.length / 2)} points. Drag to draw more.` : 'Drag to draw a shape.'}</span><Button size="sm" onClick={() => { setLocal([]); onChange([]); }}>Clear</Button></div>
    </div>
  );
}
let down = false;
if (typeof addEventListener !== 'undefined') { addEventListener('pointerup', () => { down = false; }); addEventListener('pointercancel', () => { down = false; }); }

function One({ run, sampler }: { run: GenRun; sampler: SamplerConfig }) {
  const loop = useLoop<GenSnap, GenRun>(makeWorker, run, { merge: keepHeldout });
  const { snap } = loop;
  const c = useColors();
  const [view, setLocal] = useState<GenView>({ ...defaultView, layer: run.gen.couplings });
  const [log, setLog] = useState(true);
  const [show, setShow] = useState({ real: true, made: true });
  const [q, setQ] = useState<'energy' | 'cover'>('energy');
  const setView = useCallback((p: Partial<GenView>) => setLocal((v) => ({ ...v, ...p })), []);
  useSettled(loop);
  useEffect(() => { void loop.call('view', [{ ...view, sampler }], true); }, [view, sampler]);
  const about = MODELS[run.gen.model];
  const points = useMemo(() => [...(show.real ? cloud(snap?.heldout, 0) : []), ...(show.made ? cloud(snap?.sample, 1) : [])], [snap?.heldout, snap?.sample, show]);

  const bar = (
    <RunBar
      running={loop.running} onToggle={loop.toggle} onStep={() => loop.step(1)} onReset={loop.reset} busy={loop.busy} engine="JavaScript reference engine"
      stats={snap ? [
        { label: 'Step', value: int(snap.step) },
        { label: 'Distance to data', value: fmt(snap.quality.energy.at(-1), 4) },
        { label: 'A fresh real sample', value: fmt(snap.floor.energy, 4) },
        { label: 'Training time', value: duration(snap.trainMs) },
      ] : undefined}
    />
  );
  // A new model needs a new snapshot before its own view can be drawn.
  const kind = { ae: 'ae', vae: 'vae', gan: 'gan', diffusion: 'time', flow: 'time', nvp: 'nvp' }[run.gen.model];
  const ready = snap && snap.view.kind === kind;
  const props = ready ? { snap, cfg: run.gen, view, setView } : null;
  const names = snap ? Object.keys(snap.curve.terms) : [];
  const lossColors = [c.ink, c.cat[2], c.cat[4]];
  const samples = (
    <Panel title="Samples against held-out data">
      {snap ? <PlanePlot points={points} label={`Generated points and held-out data at step ${snap.sampleStep}`} /> : <div style={{ aspectRatio: '1' }} />}
      <div className="row between" style={{ marginTop: 8 }}>
        <CloudKey items={[{ k: 0, name: 'Held-out data' }, { k: 1, name: 'Generated' }]} />
        <span className="row tight"><Check label="Data" checked={show.real} onChange={(real) => setShow({ ...show, real })} /><Check label="Generated" checked={show.made} onChange={(made) => setShow({ ...show, made })} /></span>
      </div>
      {snap && <div style={{ marginTop: 10 }}><Stats items={[
        { label: 'Precision', value: pct(snap.quality.precision.at(-1)!, 0), sub: `real ${pct(snap.floor.precision, 0)}` },
        { label: 'Coverage', value: pct(snap.quality.coverage.at(-1)!, 0), sub: `real ${pct(snap.floor.coverage, 0)}` },
        { label: 'Passes per sample', value: int(snap.evaluations) },
      ]} /></div>}
      <p className="small muted" style={{ marginTop: 8 }}>{about.idea}</p>
    </Panel>
  );
  const loss = ready && (
    <Panel title="Training loss">
      <LineChart series={names.map((n, i) => ({ name: n, x: snap.curve.step, y: snap.curve.terms[n], color: lossColors[i] }))} xLabel="Step" yLabel={run.gen.model === 'gan' ? 'Cross-entropy' : names.length > 1 ? 'Nats per point' : names[0] ?? ''} title={about.loss} height={200} yDomain={lossDomain(snap, names)} refs={run.gen.model === 'gan' ? [{ axis: 'y', at: 2 * Math.LN2, label: 'tie 1.386' }, { axis: 'y', at: Math.LN2, label: 'tie 0.693' }] : undefined} />
      <p className="small" style={{ marginTop: 8 }}><b>What it means.</b> {about.means}</p>
      <p className="small" style={{ marginTop: 4 }}><b>What it does not.</b> {about.warns}</p>
    </Panel>
  );
  const quality = ready && (
    <Panel title="Sample quality" actions={q === 'energy' ? <Check label="Log scale" checked={log} onChange={setLog} /> : undefined}>
      <Segmented label="Measure" value={q} onChange={setQ} options={[{ value: 'energy', label: 'Energy distance' }, { value: 'cover', label: 'Precision and coverage' }]} />
      <div style={{ marginTop: 8 }}>
        {q === 'energy'
          ? <LineChart series={[{ name: 'Energy distance to held-out data', x: snap.quality.step, y: snap.quality.energy, color: c.cat[1], points: snap.quality.step.length < 3 }]} xLabel="Step" yLabel="Energy distance" title="Generated sample against held-out data" logY={log} height={186} yDomain={energyDomain(snap, log)} refs={[{ axis: 'y', at: snap.floor.energy, label: 'fresh real sample' }]} />
          : <LineChart series={[{ name: 'Precision', x: snap.quality.step, y: snap.quality.precision, color: c.cat[2] }, { name: 'Coverage', x: snap.quality.step, y: snap.quality.coverage, color: c.cat[4] }]} xLabel="Step" yLabel="Share of points" format={(v) => pct(v)} yDomain={[0, 1.02]} height={186} />}
      </div>
      <p className="small muted" style={{ marginTop: 8 }}>{q === 'energy' ? 'Measured the same way for every model, from 800 generated and 800 held-out points. Zero is out of reach for finite samples. Around the dashed line, this measure cannot tell the model from the real thing.' : 'Precision is the share of generated points that land close to real ones. Coverage is the share of real points with a generated point nearby.'}</p>
    </Panel>
  );
  const main = props && { time: () => <TimeView {...props} />, nvp: () => <NvpDensity {...props} />, gan: () => <GanViews {...props} />, vae: () => <VaeViews {...props} part="main" />, ae: () => <AeViews {...props} part="main" /> }[kind]!();
  const extra = props && (kind === 'nvp' ? <NvpLayers {...props} /> : kind === 'vae' ? <VaeViews {...props} part="extra" /> : kind === 'ae' ? <AeViews {...props} part="extra" /> : null);
  const equations = (
      <Panel title={`${about.label}: the equations`}>
        <div className="stack tight">{about.math.map((m) => <div key={m.tex}><Tex block>{m.tex}</Tex><p className="small muted">{m.note}</p></div>)}</div>
      </Panel>
  );
  const limits = (
      <Panel title="What this version simplifies">
        <ul className="small" style={{ paddingLeft: '1.1rem', display: 'grid', gap: '0.45rem' }}>
          {about.simplifications.map((s) => <li key={s}>{s}</li>)}
          <li>Two-dimensional data. Published models face thousands of dimensions, where distances and densities behave differently.</li>
        </ul>
      </Panel>
  );
  const modes = ready && snap.modes && <ModeCoverage snap={snap} />;
  return (
    <>
      {bar}
      {loop.error && <Note kind="bad">{loop.error}</Note>}
      {snap?.diverged && <Note kind="bad">Training diverged: a loss or a sample is no longer a finite number. Lower the learning rate and reset.</Note>}
      {/* Two independent columns, so panels of different heights leave no holes. */}
      <div className="w6 gen-col">{at(1, samples)}{at(3, extra)}{at(3, modes)}{!extra && !modes && at(5, quality)}{at(6, equations)}</div>
      <div className="w6 gen-col">{at(2, main)}{at(4, loss)}{(extra || modes) && at(5, quality)}{at(7, limits)}</div>
    </>
  );
}

/** On a phone the two columns merge, and `order` decides what comes first. */
const at = (order: number, panel: React.ReactNode) => panel && <div style={{ order }}>{panel}</div>;

/** Keeps the reference line for a real sample inside the plot. */
export function energyDomain(snap: { quality: GenSnap['quality']; floor: GenSnap['floor'] }, log: boolean): [number, number] {
  const v = snap.quality.energy.filter((q) => q > 0);
  const hi = Math.max(snap.floor.energy, ...v) * (log ? 1.3 : 1.06);
  return [log ? Math.min(snap.floor.energy, ...v) / 1.6 : 0, hi];
}

/** The first steps are often far off the scale; after a while, zoom in on the rest and let them leave the top. */
function lossDomain(snap: GenSnap, names: string[]): [number, number] | undefined {
  const n = snap.curve.step.length;
  if (n < 24) return undefined;
  const v = names.flatMap((k) => snap.curve.terms[k].slice(Math.floor(n * 0.08))).filter(Number.isFinite);
  const [lo, hi] = [Math.min(...v), Math.max(...v)];
  const m = (hi - lo || 1) * 0.08;
  return [lo > 0 && lo < hi * 0.6 ? 0 : lo - m, hi + m];
}
