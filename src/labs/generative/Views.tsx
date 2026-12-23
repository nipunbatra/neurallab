/** The model-specific panels. Everything drawn here arrives in the snapshot from the training worker. */
import { useEffect, useMemo, useRef, useState } from 'react';
import type { GenConfig } from '../../gen/models';
import type { GenSnap, GenView, ViewData } from '../../gen/task';
import { Bars, Histogram } from '../../ui/charts';
import { histogram } from '../../engine/metrics';
import { Button, Check, Note, Panel, Slider, Stats } from '../../ui/controls';
import { fmt, pct } from '../../ui/format';
import { ScaleKey } from '../../ui/plots';
import { sequentialCss, useColors } from '../../ui/theme';
import { CloudKey, PlanePlot, cloud, drawArrows, drawLines, heat, type Overlay } from './plane';

interface ViewProps { snap: GenSnap; cfg: GenConfig; view: GenView; setView(v: Partial<GenView>): void; part?: 'main' | 'extra' }
type Of<K extends ViewData['kind']> = Extract<ViewData, { kind: K }>;

/** Advances a value from 0 to 1 over a few seconds while playing. */
function usePlay(value: number, set: (v: number) => void, seconds = 4): [boolean, (on: boolean) => void] {
  const [on, setOn] = useState(false);
  const now = useRef(value);
  now.current = value;
  useEffect(() => {
    if (!on) return;
    let u = now.current >= 0.999 ? 0 : now.current;
    let last = performance.now();
    // Twenty frames a second is smooth enough and leaves the worker time to answer.
    const id = setInterval(() => {
      const t = performance.now();
      u = Math.min(1, u + (t - last) / (seconds * 1000));
      last = t;
      set(u);
      if (u >= 1) setOn(false);
    }, 50);
    return () => clearInterval(id);
  }, [on]);
  return [on, setOn];
}

/** Diffusion and flow matching: the same time axis carries data to noise and noise to data. */
export function TimeView({ snap, cfg, view, setView }: ViewProps) {
  const c = useColors();
  const v = snap.view as Of<'time'>;
  const [show, setShow] = useState({ field: true, noised: true, model: true });
  const [playing, play] = usePlay(view.u, (u) => setView({ u }));
  const diff = cfg.model === 'diffusion';
  const ddpm = view.sampler.diffusion === 'ddpm';
  const frame = useMemo(() => {
    if (!snap.path) return null;
    const want = diff ? (1 - view.u) * cfg.T : view.u;
    let b = 0;
    snap.path.at.forEach((t, i) => { if (Math.abs(t - want) < Math.abs(snap.path!.at[b] - want)) b = i; });
    return b;
  }, [snap.path, view.u, diff, cfg.T]);
  const points = useMemo(() => [
    ...(show.noised ? cloud(v.noised, 0, 500, { hollow: true }) : []),
    ...(show.model && snap.path && frame !== null ? cloud(snap.path.frames[frame], 1) : []),
  ], [v.noised, snap.path, frame, show.noised, show.model]);
  const overlay: Overlay = (ctx, sx, sy, k) => {
    if (show.field) drawArrows(ctx, sx, sy, v.arrows, k.ink2);
    if (show.model && snap.path && frame) {
      // Trails of a few points. DDPM paths are random walks, so only their recent part stays readable.
      const from = diff && ddpm ? Math.max(0, frame - 6) : 0;
      ctx.strokeStyle = k.cat[1];
      ctx.lineWidth = 1.4;
      for (let i = 0; i < 14; i++) {
        ctx.beginPath();
        for (let f = from; f <= frame; f++) ctx.lineTo(sx(snap.path.frames[f][2 * i]), sy(snap.path.frames[f][2 * i + 1]));
        ctx.stroke();
      }
    }
  };
  return (
    <Panel title="Between noise and data">
      <PlanePlot points={points} overlay={overlay} overlayKey={[v, frame, show, ddpm, c]} label={`Learned field with noised data and generated points at position ${fmt(view.u, 2)}`} />
      <div className="stack tight" style={{ marginTop: 10 }}>
        <div className="row" style={{ flexWrap: 'nowrap', alignItems: 'end' }}>
          <Button icon={playing ? 'pause' : 'play'} aria-label={playing ? 'Pause the animation' : 'Play from noise to data'} onClick={() => play(!playing)} />
          <div className="grow"><Slider label="From noise to data" value={view.u} min={0} max={1} step={0.01} onChange={(u) => { play(false); setView({ u }); }} format={() => (diff ? `noise level ${v.level} of ${cfg.T}` : `time ${fmt(v.level, 2)}`)} /></div>
        </div>
        <div className="row">
          <Check label={diff ? 'Learned score' : 'Learned velocity'} checked={show.field} onChange={(field) => setShow({ ...show, field })} />
          <Check label="Data with noise added" checked={show.noised} onChange={(noised) => setShow({ ...show, noised })} />
          <Check label="Points being generated" checked={show.model} onChange={(model) => setShow({ ...show, model })} />
        </div>
        <CloudKey items={[{ k: 0, name: `Held-out data × ${fmt(v.signal, 2)} + noise × ${fmt(v.noise, 2)}`, hollow: true }, { k: 1, name: 'Generated, same moment' }]} />
        <p className="small muted">At every moment the two clouds should have the same shape. {diff ? 'Arrows point towards higher density at this noise level.' : 'Arrows show the direction and relative speed the points move in.'} The longest tenth of the arrows are drawn at equal length.</p>
      </div>
    </Panel>
  );
}

export function NvpDensity({ snap }: ViewProps) {
  const c = useColors();
  const v = snap.view as Of<'nvp'>;
  const peak = useMemo(() => v.logp.reduce((a, b) => Math.max(a, b), -Infinity), [v.logp]);
  const held = useMemo(() => cloud(snap.heldout, 0, 250, { hollow: true }), [snap.heldout]);
  // Densities span many orders of magnitude, so the scale is logarithmic over the top seven nats.
  const density: Overlay = (ctx, sx, sy, k) => heat(ctx, sx, sy, k, (i) => 1 + (v.logp[i] - peak) / 7, v.G);
  return (
      <Panel title="Exact density">
        <PlanePlot points={held} overlay={density} overlayKey={[v, c]} label="Log density of the flow with held-out points" />
        <div className="row between" style={{ marginTop: 8 }}><CloudKey items={[{ k: 0, name: 'Held-out data', hollow: true }]} /><ScaleKey kind="sequential" lo="at most e⁻⁷ of the peak" hi="peak" /></div>
        <div style={{ marginTop: 10 }}><Stats items={[{ label: 'Training points', value: fmt(v.train), sub: 'nats per point' }, { label: 'Held-out points', value: fmt(v.heldout), sub: 'nats per point' }]} /></div>
      </Panel>
  );
}

export function NvpLayers({ snap, cfg, view, setView }: ViewProps) {
  const c = useColors();
  const v = snap.view as Of<'nvp'>;
  const K = cfg.couplings;
  const layer = Math.min(view.layer, K);
  const [playing, play] = usePlay(layer / K, (u) => setView({ layer: Math.round(u * K) }), 3.5);
  const moving = useMemo(() => cloud(snap.path?.frames[layer], 1), [snap.path, layer]);
  const grid: Overlay = (ctx, sx, sy, k) => drawLines(ctx, sx, sy, v.grid, k.ink3);
  return (
      <Panel title="Layer by layer">
        <PlanePlot points={moving} overlay={grid} overlayKey={[v, c]} label={`Grid and samples after undoing ${layer} of ${K} layers`} />
        <div className="stack tight" style={{ marginTop: 10 }}>
          <div className="row" style={{ flexWrap: 'nowrap', alignItems: 'end' }}>
            <Button icon={playing ? 'pause' : 'play'} aria-label={playing ? 'Pause the animation' : 'Play from noise to data'} onClick={() => play(!playing)} />
            <div className="grow"><Slider label="Layers undone" value={layer} min={0} max={K} int onChange={(l) => { play(false); setView({ layer: l }); }} format={(l) => `${l} of ${K}`} /></div>
          </div>
          <p className="small muted">A square grid and 260 noise points pass through the inverse layers. Each layer moves only one coordinate, and lines bend but never cross.</p>
        </div>
      </Panel>
  );
}

export function GanViews({ snap }: ViewProps) {
  const v = snap.view as Of<'gan'>;
  // Near a tie every verdict is close to 50%, so the colours are stretched to the range that occurs.
  const { field, reach } = useMemo(() => {
    const reach = Math.max(0.03, v.judge.reduce((a, p) => Math.max(a, Math.abs(p - 0.5)), 0));
    const f = new Float32Array(v.judge.length * 2);
    v.judge.forEach((p, i) => { f[2 * i] = 0.5 + (0.5 * (p - 0.5)) / reach; f[2 * i + 1] = 1 - f[2 * i]; });
    return { field: f, reach };
  }, [v.judge]);
  const points = useMemo(() => [...cloud(snap.heldout, 0, 250), ...cloud(snap.sample, 1, 250)], [snap.heldout, snap.sample]);
  return (
    <Panel title="What the discriminator believes">
      <PlanePlot field={field} G={v.G} points={points} label="Discriminator verdict over the plane" />
      <div className="row between" style={{ marginTop: 8 }}><CloudKey items={[{ k: 0, name: 'Held-out data' }, { k: 1, name: 'Generated' }]} /><ScaleKey lo={`${pct(0.5 + reach, 0)} real`} hi={`${pct(0.5 + reach, 0)} fake`} /></div>
      <div className="stack tight" style={{ marginTop: 10 }}>
        <Stats items={[{ label: 'Mean verdict on real', value: pct(v.onReal, 0), sub: 'judged real' }, { label: 'Mean verdict on generated', value: pct(v.onFake, 0), sub: 'judged real' }]} />
        <p className="small muted">The generator follows the slope of this surface. When both verdicts approach 50% the discriminator has nothing left to teach, whether or not every part of the data is covered.</p>
      </div>
    </Panel>
  );
}

export function ModeCoverage({ snap }: { snap: GenSnap }) {
  const m = snap.modes;
  if (!m) return null;
  const found = m.shares.filter((s) => s > 0.02).length;
  return (
    <Panel title={`${found} of ${m.shares.length} modes covered`}>
      <Bars items={m.shares.map((s, k) => ({ key: String(k), label: `Mode ${k + 1}`, value: s }))} format={(v) => pct(v)} max={Math.max(0.25, ...m.shares)} />
      <p className="small muted" style={{ marginTop: 8 }}>Each mode holds 12.5% of the real data. {pct(m.stray)} of generated points fall outside every mode. A mode counts as covered above 2%.</p>
    </Panel>
  );
}

const LATENT = { x0: -3.4, x1: 3.4, y0: -3.4, y1: 3.4 };

export function VaeViews({ snap, cfg, part }: ViewProps) {
  const c = useColors();
  const v = snap.view as Of<'vae'>;
  const held = useMemo(() => cloud(snap.heldout, 0, 300, { faded: false }), [snap.heldout]);
  const tint = (i: number) => sequentialCss(c, 0.2 + (0.8 * ((snap.heldout?.[2 * i] ?? 0) + 2)) / 4);
  const clouds: Overlay = (ctx, sx, sy, k) => {
    for (const r of [1, 2]) {
      ctx.beginPath();
      ctx.ellipse(sx(0), sy(0), sx(r) - sx(0), sy(0) - sy(r), 0, 0, 2 * Math.PI);
      ctx.strokeStyle = k.ink2;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (let i = 0; i < Math.min(260, v.mean.length / 2); i++) {
      ctx.beginPath();
      ctx.ellipse(sx(v.mean[2 * i]), sy(v.mean[2 * i + 1]), Math.max(1, sx(v.sd[2 * i]) - sx(0)), Math.max(1, sy(0) - sy(v.sd[2 * i + 1])), 0, 0, 2 * Math.PI);
      ctx.fillStyle = tint(i);
      ctx.globalAlpha = 0.28;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.beginPath();
      ctx.arc(sx(v.mean[2 * i]), sy(v.mean[2 * i + 1]), 2, 0, 2 * Math.PI);
      ctx.fill();
    }
  };
  const lines: Overlay = (ctx, sx, sy, k) => drawLines(ctx, sx, sy, v.manifold, k.cat[1], cfg.latent === 1 ? 3 : 1.4);
  const used = v.active.filter((a) => a > 0.05).length;
  if (part === 'extra') return (
      <Panel title="What the decoder can reach">
        <PlanePlot points={held} overlay={lines} overlayKey={[v, c]} label="Decoded latent grid over held-out data" />
        <p className="small muted" style={{ marginTop: 8 }}>{cfg.latent === 2 ? 'A square grid of latent codes, decoded.' : 'The line of all codes, decoded.'} Because the decoder is continuous, the sheet stretches across gaps in the data, and codes that fall there become stray samples.</p>
      </Panel>
  );
  return (
      <Panel title="Latent space">
        {cfg.latent === 2 ? (
          <PlanePlot domain={LATENT} xName="z₁" yName="z₂" points={[]} overlay={clouds} overlayKey={[v, c, snap.heldout]} label="Posterior of every held-out point in the latent space" />
        ) : <Histogram {...histogram(v.mean, 40, -3.4, 3.4)} label="Posterior means of held-out points" height={200} />}
        <div className="stack tight" style={{ marginTop: 10 }}>
          <Stats items={[
            { label: 'Reconstruction term', value: fmt(v.recon) }, { label: 'KL term', value: fmt(v.kl) }, { label: 'Dimensions in use', value: `${used} of ${v.active.length}` },
          ]} />
          <p className="small muted">{cfg.latent === 2 ? 'Each cloud is one held-out point, one standard deviation wide, shaded by its x₁. Dashed circles mark one and two standard deviations of the prior. ' : ''}Raising β pulls the clouds together and blurs the output. If KL falls to zero the code is ignored.</p>
        </div>
      </Panel>
  );
}

export function AeViews({ snap, cfg, part }: ViewProps) {
  const c = useColors();
  const v = snap.view as Of<'ae'>;
  const held = useMemo(() => cloud(snap.heldout, 0, 300), [snap.heldout]);
  const pull: Overlay = (ctx, sx, sy, k) => {
    ctx.strokeStyle = k.ink3;
    ctx.lineWidth = 1;
    for (let i = 0; i < v.arrows.length / 4; i++) {
      const [x, y, dx, dy] = v.arrows.subarray(4 * i, 4 * i + 4);
      ctx.beginPath();
      ctx.moveTo(sx(x), sy(y));
      ctx.lineTo(sx(x + dx), sy(y + dy));
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(sx(x + dx), sy(y + dy), 2, 0, 2 * Math.PI);
      ctx.fillStyle = k.cat[1];
      ctx.fill();
    }
    drawLines(ctx, sx, sy, v.manifold, k.cat[1], cfg.latent === 1 ? 3 : 1.2);
  };
  const h = useMemo(() => histogram(Array.from(v.codes).filter((_, i) => cfg.latent === 1 || i % 2 === 0), 44), [v.codes, cfg.latent]);
  const { mean: [m], sd: [s] } = v.prior;
  if (part === 'extra') return (
      <Panel title={cfg.latent === 1 ? 'Codes of held-out points' : 'First code of held-out points'}>
        <Histogram {...h} label="Share of points per code value" height={190} markers={[{ at: m, label: 'mean' }, { at: m + s, label: '+1 sd' }]} />
        <div className="stack tight" style={{ marginTop: 10 }}>
          <Stats items={[{ label: 'Held-out reconstruction error', value: fmt(v.error, 4) }]} />
          <Note>The codes are not Gaussian. Sampling pretends they are, and every code drawn from an empty stretch of this histogram decodes to a point the model never learned.</Note>
        </div>
      </Panel>
  );
  return (
      <Panel title="Everything is pulled onto what was learned">
        <PlanePlot points={held} overlay={pull} overlayKey={[v, c]} label="Reconstruction of a grid of points and the decoded codes" />
        <p className="small muted" style={{ marginTop: 8 }}>Lines join points of a regular grid to their reconstructions. {cfg.latent === 1 ? 'A one-number code can only describe a curve, so every point lands on it.' : 'With two numbers per code nothing has to be thrown away, so near the data reconstruction is almost perfect and teaches little.'}</p>
      </Panel>
  );
}
