import { useEffect, useMemo, useState } from 'react';
import { gmmE, gmmM, type GmmState } from '../../classical';
import { bestMixture, mixtureData, mixtureStart, type InitKind } from '../../prob/mixture';
import { LineChart } from '../../ui/charts';
import { Button, Lab, Note, Panel, Select, Slider } from '../../ui/controls';
import { fmt, pct } from '../../ui/format';
import { Tex } from '../../ui/math';
import { useColors, mixRgb, type RGB } from '../../ui/theme';
import { ScalarMap, ellipse } from './plots';

const D = { x0: -4.6, x1: 4.6, y0: -4, y1: 4 };

/** Parameters now, plus what each half-step did. `fresh` is false until the responsibilities match the parameters. */
interface Em { s: GmmState; fresh: boolean; steps: number; trace: number[] }
const begin = (X: Float64Array, k: number, seed: number, kind: InitKind): Em => { const s = mixtureStart(X, k, seed, kind); return { s, fresh: false, steps: 0, trace: [] }; };
const eStep = (X: Float64Array, e: Em): Em => { const s = gmmE(X, 2, e.s); return { s, fresh: true, steps: e.steps, trace: [...e.trace, s.logLik] }; };
const mStep = (X: Float64Array, e: Em): Em => ({ s: gmmM(X, 2, e.s), fresh: false, steps: e.steps + 1, trace: e.trace });
/** Ordinary E and M steps until the likelihood stops rising, all recorded. */
function finish(X: Float64Array, e: Em): Em {
  let s = e.fresh ? e : eStep(X, e);
  for (let i = 0; i < 1000; i++) {
    const t = eStep(X, mStep(X, s));
    const gain = t.trace[t.trace.length - 1] - s.trace[s.trace.length - 1];
    s = t;
    if (gain < 1e-8 && s.trace.length > 2) break;
  }
  return s;
}

export function Mixtures() {
  const c = useColors();
  const [n, setN] = useState(260);
  const [spread, setSpread] = useState(1);
  const [dataSeed, setDataSeed] = useState(4);
  const [k, setK] = useState(3);
  const [kind, setKind] = useState<InitKind>('points');
  const [seed, setSeed] = useState(1);
  const { X } = useMemo(() => mixtureData(n, spread, dataSeed), [n, spread, dataSeed]);
  const [em, setEm] = useState<Em>(() => begin(X, k, seed, kind));
  const [auto, setAuto] = useState(false);
  useEffect(() => { setAuto(false); setEm(begin(X, k, seed, kind)); }, [X, k, seed, kind]);
  const next = (e: Em) => (e.fresh ? mStep(X, e) : eStep(X, e));
  const settled = em.trace.length > 2 && Math.abs(em.trace[em.trace.length - 1] - em.trace[em.trace.length - 2]) < 1e-7;
  useEffect(() => {
    if (!auto) return;
    if (settled && em.fresh) { setAuto(false); return; }
    const t = setTimeout(() => setEm(next), 90);
    return () => clearTimeout(t);
  }, [auto, em]);

  // Model selection runs one size at a time, so the page stays responsive.
  const [bics, setBics] = useState<{ k: number; bic: number; ll: number }[]>([]);
  useEffect(() => {
    setBics([]);
    let q = 1;
    let live = true;
    const go = () => {
      if (!live || q > 7) return;
      const b = bestMixture(X, q, 4, 1);
      const row = { k: q, bic: b.bic, ll: b.state.logLik };
      setBics((v) => [...v, row]);
      q++;
      setTimeout(go, 0);
    };
    const t = setTimeout(go, 250);
    return () => { live = false; clearTimeout(t); };
  }, [X]);
  const pick = bics.length === 7 ? bics.reduce((a, b) => (b.bic < a.bic ? b : a)).k : null;
  const best = bics.find((b) => b.k === k);
  const s = em.s;

  return (
    <Lab
      title="Mixtures and expectation maximization" lead="Each point was made by one of several Gaussians, and which one is hidden. EM alternates between guessing the source of every point and refitting the Gaussians."
      controls={<div className="stack">
        <div className="row tight">
          <Button variant="primary" onClick={() => setEm(next(em))} disabled={auto}>{em.fresh ? 'M step: refit' : 'E step: assign'}</Button>
          <Button onClick={() => setAuto(!auto)} disabled={!auto && settled}>{auto ? 'Pause' : 'Run'}</Button>
          <Button icon="reset" aria-label="Start again" onClick={() => { setAuto(false); setEm(begin(X, k, seed, kind)); }} />
        </div>
        <Button size="sm" onClick={() => { setAuto(false); setEm((e) => finish(X, e)); }}>Jump to the end</Button>
        <Slider label="Components" value={k} min={1} max={6} int onChange={setK} />
        <Select<InitKind> label="Starting positions" value={kind} onChange={setKind} options={[{ value: 'points', label: 'Random data points' }, { value: 'crowded', label: 'All in one corner' }, { value: 'identical', label: 'All in the same place' }]} hint={kind === 'identical' ? 'Identical components get identical updates, so EM can never separate them.' : kind === 'crowded' ? 'A poor start. EM only climbs, so it can stop at a worse solution.' : undefined} />
        <Slider label="Start seed" value={seed} min={0} max={50} int onChange={setSeed} />
        <Slider label="Points" value={n} min={40} max={800} int onChange={setN} />
        <Slider label="Spread of each group" value={spread} min={0.4} max={2} step={0.05} onChange={setSpread} />
        <Slider label="Data seed" value={dataSeed} min={0} max={50} int onChange={setDataSeed} />
      </div>}
    >
      <Panel w={7} title={em.fresh ? 'After an E step' : em.steps ? 'After an M step' : 'Before the first step'} note={em.fresh ? 'Each point is coloured by its responsibilities. Mixed colours are shared points.' : em.steps ? 'The Gaussians moved to fit their weighted points. The colours are from the E step before.' : 'Rings are one and two standard deviations of each starting Gaussian. Points have no assignment yet.'}>
        <ScalarMap
          domain={D} aspect={0.82} label={`Mixture of ${k} Gaussians, mean log-likelihood ${fmt(s.logLik)}`} overlayKey={[em, X]}
          overlay={(ctx, sx, sy) => {
            ctx.fillStyle = c.sunk; ctx.fillRect(sx(D.x0), 0, sx(D.x1) - sx(D.x0), sy(D.y0));
            const grey = !em.fresh && em.steps === 0;
            for (let i = 0; i < n; i++) {
              let col: RGB | null = null;
              let w = 0;
              if (!grey) for (let j = 0; j < k; j++) { const r = s.resp[i * k + j]; if (r > 1e-3) { w += r; col = col ? mixRgb(col, c.catRgb[j], r / w) : c.catRgb[j]; } }
              ctx.beginPath(); ctx.arc(sx(X[2 * i]), sy(X[2 * i + 1]), 3.4, 0, 7);
              ctx.fillStyle = col ? `rgb(${col.map(Math.round).join(' ')})` : c.ink3; ctx.fill(); ctx.strokeStyle = c.panel; ctx.lineWidth = 0.8; ctx.stroke();
            }
            for (let j = 0; j < k; j++) {
              const m = s.means.subarray(2 * j, 2 * j + 2);
              const v = [s.covs[4 * j], s.covs[4 * j + 1], s.covs[4 * j + 3]];
              ellipse(ctx, sx, sy, m, v, 2, { stroke: c.cat[j], fill: c.cat[j], width: 1.6 });
              ellipse(ctx, sx, sy, m, v, 1, { stroke: c.cat[j], width: 2.6 });
              ctx.fillStyle = c.ink; ctx.font = `600 13px ${getComputedStyle(document.body).fontFamily}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('ABCDEF'[j], sx(m[0]), sy(m[1]));
            }
          }}
        />
      </Panel>
      <Panel w={5} title="Log-likelihood" note="Mean per point, measured at each E step. It can never fall.">
        <LineChart height={190} xLabel="E step" yLabel="Mean log-likelihood" series={[{ name: 'This run', x: em.trace.map((_, i) => i + 1), y: em.trace, color: c.ink }]} title={em.trace.length ? `Now ${fmt(em.trace[em.trace.length - 1], 4)}` : 'Take an E step to start'} refs={best ? [{ axis: 'y', at: best.ll, label: `best of 4 restarts, ${fmt(best.ll)}` }] : []} yDomain={em.trace.length && best ? [Math.min(...em.trace, best.ll) - 0.05, Math.max(...em.trace, best.ll) + 0.05] : undefined} />
        {settled && best && em.trace[em.trace.length - 1] < best.ll - 0.01 && <div style={{ marginTop: 8 }}><Note kind="warn">This run settled {fmt(best.ll - em.trace[em.trace.length - 1])} below the best restart. {kind === 'identical' ? 'Components that start equal stay equal, so EM cannot use them.' : 'EM found a local optimum. Try another start seed.'}</Note></div>}
        {settled && best && em.trace[em.trace.length - 1] >= best.ll - 0.01 && <div style={{ marginTop: 8 }}><Note kind="good">{em.trace[em.trace.length - 1] >= best.ll - 1e-4 ? 'Settled, and no restart did better.' : `Settled within ${fmt(best.ll - em.trace[em.trace.length - 1])} per point of the best restart.`}</Note></div>}
        <div className="scroll-x"><table className="data" style={{ marginTop: 10 }}>
          <thead><tr><th>Group</th><th className="n">Weight</th><th className="n">Mean</th><th className="n">sd</th></tr></thead>
          <tbody>{Array.from({ length: k }, (_, j) => <tr key={j}><td><span style={{ display: 'inline-block', width: 10, height: 10, borderRadius: 2, background: c.cat[j], marginRight: 6 }} />{'ABCDEF'[j]}</td><td className="n">{pct(s.weights[j])}</td><td className="n">{fmt(s.means[2 * j])}, {fmt(s.means[2 * j + 1])}</td><td className="n">{fmt(Math.sqrt(s.covs[4 * j]))}, {fmt(Math.sqrt(s.covs[4 * j + 3]))}</td></tr>)}</tbody>
        </table></div>
      </Panel>
      <Panel w={7} title="How many components?" note={pick ? `BIC is lowest at ${pick}. The data came from three groups, and BIC can miss that when they overlap or points are few.` : 'Fitting one to seven components, four restarts each.'}>
        <LineChart height={200} xLabel="Components" yLabel="BIC (lower is better)" series={[{ name: 'BIC', x: bics.map((b) => b.k), y: bics.map((b) => b.bic), color: c.cat[2], points: true }]} onPick={(v) => { if (v <= 6) setK(v); }} title="Click a point to use that many" yDomain={bics.length ? [Math.min(...bics.map((b) => b.bic)) - 20, Math.max(...bics.map((b) => b.bic)) + 20] : undefined} />
      </Panel>
      <Panel w={5} title="The arithmetic">
        <Tex block>{`\\text{E:}\\quad r_{ic} = \\frac{\\pi_c\\,\\mathcal N(x_i \\mid \\mu_c, \\Sigma_c)}{\\sum_{c'} \\pi_{c'}\\,\\mathcal N(x_i \\mid \\mu_{c'}, \\Sigma_{c'})}`}</Tex>
        <Tex block>{`\\text{M:}\\quad \\mu_c = \\frac{\\sum_i r_{ic} x_i}{\\sum_i r_{ic}}, \\quad \\pi_c = \\tfrac1n \\textstyle\\sum_i r_{ic}`}</Tex>
        <Tex block>{`\\mathrm{BIC} = (6k-1)\\log n - 2\\log L`}</Tex>
      </Panel>
    </Lab>
  );
}
