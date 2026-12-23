import { useMemo, useState } from 'react';
import { RNG } from '../../engine/rng';
import { Bars, LineChart } from '../../ui/charts';
import { Group, Lab, Note, Panel, Segmented, Slider, Stats } from '../../ui/controls';
import { fmt, int, pct } from '../../ui/format';
import { Tex } from '../../ui/math';
import { useColors } from '../../ui/theme';
import { compress, perturb, prune, quantize, randomDirection, spectrum, weightKeys } from '../../weights/ops';
import { Empty, Keep, Pick, Prediction, metric, metricName, useEntry } from './shared';
import { score, type Entry } from './store';

type Op = 'perturb' | 'prune' | 'quantize' | 'rank';
const OPS: { value: Op; label: string }[] = [{ value: 'perturb', label: 'Nudge' }, { value: 'prune', label: 'Prune' }, { value: 'quantize', label: 'Round' }, { value: 'rank', label: 'Rank' }];
const bytes = (v: number) => (v < 1024 ? `${int(v)} bytes` : `${fmt(v / 1024)} KB`);
const LEAD = 'How much can you change a trained network before it notices? Push it in random directions, delete its smallest weights, store them in fewer bits, or keep only the strongest directions of each matrix.';

export function Compress() {
  const e = useEntry('a');
  return e ? <Tools key={e.id} e={e} /> : <Lab title="Perturb and compress" lead={LEAD}><Empty need="This page needs a trained network." /></Lab>;
}

function Tools({ e }: { e: Entry }) {
  const c = useColors();
  const [op, setOp] = useState<Op>('perturb');
  const [filter, setFilter] = useState(true);
  const [radius, setRadius] = useState(0.2);
  const [dirs, setDirs] = useState(5);
  const [seed, setSeed] = useState(1);
  const [share, setShare] = useState(0.5);
  const [scope, setScope] = useState<'global' | 'layer'>('global');
  const [bits, setBits] = useState(4);
  const [per, setPer] = useState<'tensor' | 'channel'>('tensor');
  const maxRank = useMemo(() => Math.max(...weightKeys(e.state).map((k) => Math.min(e.state.params[k].shape[0], e.state.params[k].data.length / e.state.params[k].shape[0]))), [e]);
  const [rank, setRank] = useState(Math.min(4, maxRank));
  const base = useMemo(() => score(e.config, e.state), [e]);
  const val = (s: Entry['state']) => score(e.config, s).val;

  const directions = useMemo(() => { const r = new RNG(seed); return Array.from({ length: dirs }, () => randomDirection(e.state, r, filter)); }, [e, dirs, seed, filter]);
  const radii = useMemo(() => Array.from({ length: 41 }, (_, i) => -1 + i / 20), []);
  const walk = useMemo(() => (op === 'perturb' ? directions.map((d) => radii.map((r) => val(perturb(e.state, d, r)))) : []), [op, directions]);
  const shares = useMemo(() => Array.from({ length: 41 }, (_, i) => i / 40), []);
  const pruned = useMemo(() => (op === 'prune' ? (['global', 'layer'] as const).map((s) => shares.map((q) => val(prune(e.state, q, s).state))) : []), [op, e]);
  const allBits = [2, 3, 4, 5, 6, 7, 8];
  const rounded = useMemo(() => (op === 'quantize' ? (['tensor', 'channel'] as const).map((s) => allBits.map((b) => quantize(e.state, b, s)).map((q) => ({ ...q, val: val(q.state) }))) : []), [op, e]);
  const ranks = useMemo(() => Array.from({ length: maxRank + 1 }, (_, i) => i), [maxRank]);
  const cut = useMemo(() => (op === 'rank' ? ranks.map((r) => { const q = compress(e.state, r); return { ...q, val: val(q.state) }; }) : []), [op, e]);

  const P = useMemo(() => prune(e.state, share, scope), [e, share, scope]);
  const Q = useMemo(() => quantize(e.state, bits, per), [e, bits, per]);
  const R = useMemo(() => compress(e.state, rank), [e, rank]);
  const state = useMemo(() => (op === 'perturb' ? perturb(e.state, directions[0], radius) : op === 'prune' ? P.state : op === 'quantize' ? Q.state : R.state), [op, e, directions, radius, P, Q, R]);
  const now = useMemo(() => score(e.config, state), [state]);
  const name = op === 'perturb' ? `${e.name}, nudged` : op === 'prune' ? `${e.name}, ${pct(share, 0)} pruned` : op === 'quantize' ? `${e.name}, ${bits} bits` : `${e.name}, rank ${rank}`;
  const here = [{ axis: 'y' as const, at: base.val, label: 'original' }];
  const top = Math.max(base.val * 8, 3);
  const cap = (v: number[]) => v.map((q) => Math.min(q, top));
  const curves = op === 'perturb' ? walk : op === 'prune' ? pruned : op === 'quantize' ? rounded.map((w) => w.map((q) => q.val)) : [cut.map((q) => q.val)];
  const clipped = curves.some((v) => v.some((q) => q > top));
  const spectra = useMemo(() => (op === 'rank' ? weightKeys(e.state).map((k) => spectrum(k, e.state.params[k])) : []), [op, e]);

  return (
    <Lab
      title="Perturb and compress" lead={LEAD}
      controls={<>
        <Group title="Network"><Pick which="a" label="Change this one" /></Group>
        <Group title="Change">
          <Segmented<Op> label="Operation" fill value={op} onChange={setOp} options={OPS} />
          {op === 'perturb' && <>
            <Segmented label="Direction scaling" showLabel fill value={filter ? 'filter' : 'plain'} onChange={(v) => setFilter(v === 'filter')} options={[{ value: 'filter', label: 'Per unit' }, { value: 'plain', label: 'Whole net' }]} />
            <p className="small muted">{filter ? "Each unit's random weights are scaled to the size of its trained ones, so networks with different weight scales can be compared." : 'One random direction, scaled to the size of the whole weight vector.'}</p>
            <Slider label="Distance along direction 1" value={radius} min={-1} max={1} step={0.01} onChange={setRadius} hint="1 is as far as the network is from zero." />
            <Slider label="Directions" value={dirs} min={1} max={6} int onChange={setDirs} />
            <Slider label="Seed" value={seed} min={1} max={99} int onChange={setSeed} />
          </>}
          {op === 'prune' && <>
            <Slider label="Weights to delete" value={share} min={0} max={1} step={0.01} onChange={setShare} format={(v) => pct(v, 0)} />
            <Segmented label="Rank weights" showLabel fill value={scope} onChange={setScope} options={[{ value: 'global', label: 'All together' }, { value: 'layer', label: 'Per layer' }]} />
          </>}
          {op === 'quantize' && <>
            <Slider label="Bits per weight" value={bits} min={2} max={8} int onChange={setBits} />
            <Segmented label="One step size for each" showLabel fill value={per} onChange={setPer} options={[{ value: 'tensor', label: 'Matrix' }, { value: 'channel', label: 'Unit' }]} />
          </>}
          {op === 'rank' && <Slider label="Rank to keep" value={rank} min={0} max={maxRank} int onChange={setRank} />}
        </Group>
      </>}
    >
      <Panel w={7} title={op === 'perturb' ? 'Loss around the trained network' : op === 'prune' ? 'Loss as weights are deleted' : op === 'quantize' ? 'Loss by precision' : 'Loss by rank'} note={op === 'perturb' ? 'Validation loss along straight lines through the network. A wide valley means the exact weights matter less.' : op === 'prune' ? 'Validation loss after setting the smallest weights to zero, with no retraining.' : op === 'quantize' ? 'Validation loss after rounding every weight to an even grid, with no retraining.' : 'Validation loss after replacing every weight matrix with its best approximation of that rank.'}>
        {op === 'perturb' && <LineChart height={250} xLabel="Relative distance" yLabel="Validation loss" onPick={(v) => setRadius(+v.toFixed(2))} refs={[{ axis: 'x', at: radius, label: 'shown' }, ...here]} series={walk.map((w, i) => ({ name: `Direction ${i + 1}`, x: radii, y: cap(w), color: c.cat[i] }))} />}
        {op === 'prune' && <LineChart height={250} xLabel="Share of weights deleted" yLabel="Validation loss" onPick={(v) => { setShare(v); }} refs={[{ axis: 'x', at: share, label: 'shown' }, ...here]} series={pruned.map((w, i) => ({ name: i === 0 ? 'All together' : 'Per layer', x: shares, y: cap(w), color: c.cat[i] }))} />}
        {op === 'quantize' && <LineChart height={250} xLabel="Bits per weight" yLabel="Validation loss" onPick={(v) => setBits(Math.round(v))} refs={[{ axis: 'x', at: bits, label: 'shown' }, ...here]} series={rounded.map((w, i) => ({ name: i === 0 ? 'One step size per matrix' : 'One step size per unit', x: allBits, y: cap(w.map((q) => q.val)), color: c.cat[i], points: true }))} />}
        {op === 'rank' && <LineChart height={250} xLabel="Rank kept" yLabel="Validation loss" onPick={(v) => setRank(Math.round(v))} refs={[{ axis: 'x', at: rank, label: 'shown' }, ...here]} title="Click a point to use that rank" series={[{ name: 'Validation loss', x: ranks, y: cap(cut.map((q) => q.val)), color: c.cat[2], points: ranks.length < 24 }]} />}
        {clipped && <p className="small muted" style={{ marginTop: 4 }}>Curves are cut off at {fmt(top)} so the region near the original stays readable.</p>}
      </Panel>
      <Panel w={5} title="The changed network" actions={<Keep name={name} note={`Made from ${e.name}`} config={e.config} state={state} />}>
        <table className="data">
          <thead><tr><th><span className="sr">Measure</span></th><th className="n">Original</th><th className="n">Changed</th></tr></thead>
          <tbody>
            <tr><td>Training loss</td><td className="n">{fmt(base.train)}</td><td className="n">{fmt(now.train)}</td></tr>
            <tr><td>Validation loss</td><td className="n">{fmt(base.val)}</td><td className="n">{fmt(now.val)}</td></tr>
            <tr><td>Validation {metricName(e.config)}</td><td className="n">{metric(e.config, base.valMetric)}</td><td className="n">{metric(e.config, now.valMetric)}</td></tr>
            {op === 'prune' && <tr><td>Weights that are not zero</td><td className="n">{int(P.total)}</td><td className="n">{int(P.total - P.zeros)}</td></tr>}
            {op === 'quantize' && <><tr><td>Size, estimated</td><td className="n">{bytes(Q.floatBytes)}</td><td className="n">{bytes(Q.bytes)}</td></tr><tr><td>Distinct values per weight</td><td className="n">32-bit float</td><td className="n">{Q.levels}</td></tr></>}
            {op === 'rank' && <tr><td>Numbers to store</td><td className="n">{int(R.full)}</td><td className="n">{int(R.params)}</td></tr>}
          </tbody>
        </table>
        {op === 'prune' && <div style={{ marginTop: 12 }}><p className="small muted">Share deleted in each layer</p><Bars max={1} format={(v) => pct(v, 0)} items={P.perLayer.map((l) => ({ key: l.key, label: l.key, value: l.zeros / l.total, color: c.cat[0] }))} /></div>}
        {op === 'quantize' && <><Stats items={[{ label: 'Largest rounding error', value: fmt(Q.maxError) }, { label: 'Half a step, the limit', value: fmt(Q.maxStep / 2) }]} /><p className="small muted" style={{ marginTop: 8 }}>The size counts packed weights, one 32-bit step size per {per === 'tensor' ? 'matrix' : 'unit'} and 32-bit biases. The browser still computes in 64-bit floats, so this shows the effect of rounding and not a speedup.</p></>}
        {op === 'rank' && R.params > R.full && <div style={{ marginTop: 10 }}><Note kind="warn">At this rank the two factors hold more numbers than the original matrices.</Note></div>}
        {op === 'prune' && <p className="small muted" style={{ marginTop: 8 }}>Zeros only save memory or time with sparse storage or by removing whole units.</p>}
      </Panel>
      <Panel w={6} title="Before"><Prediction config={e.config} state={e.state} label="Original prediction" /></Panel>
      <Panel w={6} title="After"><Prediction config={e.config} state={state} label="Prediction after the change" /></Panel>
      {op === 'rank' && (
        <Panel title="What the discarded directions held" note="Singular values of each matrix, largest first. The squared error of the best rank-r approximation is the sum of the squares beyond r.">
          <LineChart height={210} xLabel="Position" yLabel="Singular value" series={spectra.map((s, i) => ({ name: s.key, x: Array.from(s.S, (_, j) => j + 1), y: s.S, color: c.cat[i % 6], points: s.S.length < 24 }))} refs={rank > 0 ? [{ axis: 'x', at: rank + 0.5, label: 'kept to the left' }] : []} />
          <Tex block>{`\\min_{\\operatorname{rank}(\\hat W)\\le r} \\lVert W - \\hat W\\rVert_F^2 = \\sum_{k>r}\\sigma_k^2`}</Tex>
        </Panel>
      )}
    </Lab>
  );
}
