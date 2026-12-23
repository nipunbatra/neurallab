/** Trains several models on the same data for the same number of steps, each in its own worker. */
import { useEffect, useMemo, useRef, useState } from 'react';
import type { ModelKind, SamplerConfig } from '../../gen/models';
import { defaultView, type GenRun, type GenSnap } from '../../gen/task';
import { useLoop } from '../../lib/loop';
import { poolSize } from '../../lib/jobs';
import { LineChart } from '../../ui/charts';
import { Button, Panel } from '../../ui/controls';
import { compact, duration, fmt, int, pct } from '../../ui/format';
import { useColors } from '../../ui/theme';
import { MODELS, MODEL_ORDER, PRESET } from './about';
import { energyDomain, keepHeldout, makeWorker, useSettled } from './index';
import { CloudKey, PlanePlot, cloud } from './plane';

/** Fixed colours per model, so unticking one never recolours the others. */
const COLOR: Record<ModelKind, number> = { flow: 0, diffusion: 1, nvp: 2, vae: 3, gan: 4, ae: 5 };

export function Compare({ run, sampler }: { run: GenRun; sampler: SamplerConfig }) {
  const c = useColors();
  const [on, setOn] = useState<ModelKind[]>([...MODEL_ORDER]);
  const [go, setGo] = useState(0);
  const [snaps, setSnaps] = useState<Partial<Record<ModelKind, { snap: GenSnap; done: boolean }>>>({});
  const started = go > 0;
  const finished = on.filter((m) => snaps[m]?.done);
  // Start only as many as the machine has spare cores for; the next begins when one finishes.
  const slots = poolSize();
  const active = started ? on.filter((m) => !snaps[m]?.done).slice(0, slots) : [];
  const key = JSON.stringify(run);
  useEffect(() => { setGo(0); setSnaps({}); }, [key]);
  const report = (m: ModelKind) => (snap: GenSnap, done: boolean) => setSnaps((s) => ({ ...s, [m]: { snap, done } }));
  const floor = Object.values(snaps)[0]?.snap.floor;
  const domain = floor && energyDomain({ quality: { step: [], precision: [], coverage: [], energy: on.flatMap((m) => snaps[m]?.snap.quality.energy ?? []) }, floor }, true);
  return (
    <>
      <Panel title="Same data, same number of steps" w={12}>
        <div className="row">
          <Button variant="primary" icon="play" disabled={on.length === 0 || (started && finished.length < on.length)} onClick={() => { setSnaps({}); setGo(go + 1); }}>{finished.length === on.length && started ? 'Train again' : started ? 'Training' : `Train ${on.length} models`}</Button>
          <span className="chips" role="group" aria-label="Models to compare">
            {MODEL_ORDER.map((m) => <button key={m} type="button" className="chip" aria-pressed={on.includes(m)} disabled={started && finished.length < on.length} onClick={() => setOn(on.includes(m) ? on.filter((q) => q !== m) : MODEL_ORDER.filter((q) => q === m || on.includes(q)))}>{MODELS[m].label}</button>)}
          </span>
        </div>
        <div style={{ marginTop: 10 }}><CloudKey items={[{ k: 0, name: 'Held-out data, faint' }, { k: 1, name: 'Generated' }]} /></div>
        <p className="panel-note" style={{ margin: '0.5rem 0 0' }}>Every model gets {int(run.budget)} steps of {run.gen.batch} points and has roughly nine thousand parameters. Equal steps are not equal work: compare the training times too. Each run uses its own worker, so times also depend on how busy this device is.</p>
      </Panel>
      {on.map((m) => <Card key={`${m}${go}`} model={m} run={run} sampler={sampler} play={active.includes(m)} onSnap={report(m)} />)}
      {Object.keys(snaps).length > 0 && (
        <>
          <Panel w={12} title="Distance to held-out data">
            <LineChart
              series={on.filter((m) => snaps[m]).map((m) => ({ name: MODELS[m].label, x: snaps[m]!.snap.quality.step, y: snaps[m]!.snap.quality.energy, color: c.cat[COLOR[m]] }))}
              xLabel="Step" yLabel="Energy distance" logY height={260} yDomain={domain} refs={floor ? [{ axis: 'y', at: floor.energy, label: 'fresh real sample' }] : undefined}
            />
          </Panel>
          <Panel w={12} title="Results">
            <div className="scroll-x">
              <table className="data">
                <thead><tr><th>Model</th><th className="n">Distance</th><th className="n">Precision</th><th className="n">Coverage</th><th className="n">Parameters</th><th className="n">Training</th><th className="n">Passes per sample</th></tr></thead>
                <tbody>
                  {on.filter((m) => snaps[m]).map((m) => { const s = snaps[m]!.snap; return (
                    <tr key={m}><td>{MODELS[m].label}</td><td className="n">{fmt(s.quality.energy.at(-1), 4)}</td><td className="n">{pct(s.quality.precision.at(-1)!, 0)}</td><td className="n">{pct(s.quality.coverage.at(-1)!, 0)}</td><td className="n">{compact(s.params)}</td><td className="n">{duration(s.trainMs)}</td><td className="n">{s.evaluations}</td></tr>
                  ); })}
                  {floor && <tr><td className="muted">Fresh real sample</td><td className="n">{fmt(floor.energy, 4)}</td><td className="n">{pct(floor.precision, 0)}</td><td className="n">{pct(floor.coverage, 0)}</td><td /><td /><td /></tr>}
                </tbody>
              </table>
            </div>
            <p className="small muted" style={{ marginTop: 8 }}>One seed on one dataset. Differences of a few thousandths in distance are within the spread of repeated real samples (up to {floor ? fmt(floor.hi, 4) : '–'} here), so do not rank models by them.</p>
          </Panel>
        </>
      )}
    </>
  );
}

function Card({ model, run, sampler, play, onSnap }: { model: ModelKind; run: GenRun; sampler: SamplerConfig; play: boolean; onSnap(s: GenSnap, done: boolean): void }) {
  const cfg = useMemo<GenRun>(() => ({ ...run, gen: { ...run.gen, model, ...PRESET[model] } }), [run, model]);
  const loop = useLoop<GenSnap, GenRun>(makeWorker, cfg, { merge: keepHeldout });
  const { snap } = loop;
  useSettled(loop);
  useEffect(() => { void loop.call('view', [{ ...defaultView, sampler }], true); }, [sampler]);
  const begun = useRef(false);
  useEffect(() => { if (play && snap && !begun.current) { begun.current = true; loop.play(); } }, [play, !!snap]);
  const done = begun.current && loop.done && snap?.sampleStep === snap?.step;
  useEffect(() => { if (snap && begun.current) onSnap(snap, done); }, [snap, done]);
  const points = useMemo(() => [...cloud(snap?.heldout, 0, 300, { faded: true }), ...cloud(snap?.sample, 1, 500)], [snap?.heldout, snap?.sample]);
  return (
    <Panel w={4} title={MODELS[model].label} actions={<span className="small muted">{done ? 'finished' : loop.running ? `step ${int(snap?.step ?? 0)}` : snap ? 'waiting' : 'preparing'}</span>}>
      <PlanePlot points={points} axes={false} radius={1.8} label={`${MODELS[model].label} samples at step ${snap?.sampleStep ?? 0}`} />
      <div className="row between small" style={{ marginTop: 6 }}><span>Distance <b>{fmt(snap?.quality.energy.at(-1), 4)}</b></span><span className="muted">coverage {pct(snap?.quality.coverage.at(-1) ?? NaN, 0)}</span></div>
    </Panel>
  );
}
