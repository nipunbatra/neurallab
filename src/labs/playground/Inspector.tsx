import { useMemo, useState } from 'react';
import type { ParamView, Snapshot } from '../../nn/session';
import { usePlayground } from '../../store/playground';
import { Bars, Histogram } from '../../ui/charts';
import { Button, Check, NumberInput, Note, Panel, Stats, Tabs } from '../../ui/controls';
import { fmt, pct } from '../../ui/format';
import { Heatmap, UnitMap } from '../../ui/plots';
import { Tex } from '../../ui/math';
import { useColors } from '../../ui/theme';
import { nameUnits, strataOf, type Stratum } from './Network';

const get = (snap: Snapshot, key: string): ParamView | undefined => snap.params.find((p) => p.key === key);

export function Inspector() {
  const { snap, info, selection, select } = usePlayground();
  const strata = useMemo(() => (info ? strataOf(info.graph) : []), [info]);
  if (!snap || !info) return null;
  const names = nameUnits(strata, info.inputNames);
  const st = selection ? strata.find((q) => q.id === selection.id || q.show === selection.id || `${q.id}/W` === selection.id) : undefined;
  if (!selection || !st) {
    return (
      <Panel title="Inspector">
        <p className="muted small">Select a unit or a layer above to see its weights, activations and gradients. Everything here is read from the network that is training.</p>
        <Diagnosis snap={snap} strata={strata} />
      </Panel>
    );
  }
  const unit = selection.kind === 'unit' ? selection.unit : null;
  return (
    <Panel
      title={unit !== null ? (st.kind === 'input' ? `Input ${names(st.show, unit)}` : cap(names(st.show, unit))) : st.name}
      actions={<>
        {unit !== null && st.kind !== 'input' && <Button size="sm" onClick={() => select({ kind: 'layer', id: st.id })}>Whole layer</Button>}
        <Button size="sm" variant="quiet" icon="close" aria-label="Close inspector" onClick={() => select(null)} />
      </>}
    >
      {unit !== null ? <UnitView st={st} unit={unit} snap={snap} names={names} /> : <LayerView st={st} snap={snap} names={names} />}
    </Panel>
  );
}

const cap = (s: string) => s[0].toUpperCase() + s.slice(1);

/** Plain-language findings about gradient flow and unit health, each backed by the numbers it cites. */
export function Diagnosis({ snap, strata }: { snap: Snapshot; strata: Stratum[] }) {
  const items: { kind: 'warn' | 'bad'; text: string }[] = [];
  const layers = strata.filter((s) => s.kind === 'hidden').map((s) => ({ s, q: snap.stats.find((t) => t.id === s.id)! })).filter((l) => l.q);
  for (const { s, q } of layers) {
    const dead = q.dead.filter((d) => d > 0.99).length;
    if (dead) items.push({ kind: dead === q.units ? 'bad' : 'warn', text: `${s.name}: ${dead} of ${q.units} ReLU units output zero for every training point. They receive no gradient, so they cannot recover by themselves.` });
    const sat = q.saturated.filter((d) => d > 0.5).length;
    if (sat) items.push({ kind: 'warn', text: `${s.name}: ${sat} of ${q.units} units are saturated on more than half the training points, where the activation is almost flat.` });
  }
  if (layers.length >= 2 && snap.step > 0) {
    const a = layers[0].q.signal;
    const b = layers[layers.length - 1].q.signal;
    if (b > 0 && a / b < 1e-3) items.push({ kind: 'warn', text: `Vanishing gradient: the signal reaching ${layers[0].s.name} is ${fmt(b / a, 0)} times smaller than at ${layers.at(-1)!.s.name}.` });
    if (b > 0 && a / b > 1e3) items.push({ kind: 'bad', text: `Exploding gradient: the signal grows ${fmt(a / b, 0)} times on its way back to ${layers[0].s.name}.` });
  }
  if (snap.gradNorm > 1e3) items.push({ kind: 'bad', text: `The gradient norm is ${fmt(snap.gradNorm)}. Clip gradients or lower the learning rate.` });
  if (!items.length) return null;
  return <div className="stack tight" style={{ marginTop: 10 }}>{items.slice(0, 4).map((i) => <Note key={i.text} kind={i.kind}>{i.text}</Note>)}</div>;
}

function UnitView({ st, unit, snap, names }: { st: Stratum; unit: number; snap: Snapshot; names: ReturnType<typeof nameUnits> }) {
  const { send, ablated, setAblated, info } = usePlayground();
  const c = useColors();
  const f = snap.fields.find((q) => q.id === st.show)!;
  const W = get(snap, `${st.id}/W`);
  const b = get(snap, `${st.id}/b`);
  const G2 = snap.unitSize ** 2;
  if (!f || unit >= f.units) return <p className="muted">This unit no longer exists.</p>;
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = unit * G2; i < (unit + 1) * G2; i++) { lo = Math.min(lo, f.data[i]); hi = Math.max(hi, f.data[i]); }
  const off = ablated[st.show] ?? [];
  const silent = off.includes(unit);
  const cols = W?.shape[1] ?? 0;
  const incoming = W && unit < cols ? Array.from({ length: W.shape[0] }, (_, i) => ({ i, k: i * cols + unit })) : [];
  const health = snap.stats.find((q) => q.id === st.id);
  const terms = incoming.slice(0, 4).map(({ i, k }, n) => `${n && W!.data[k] >= 0 ? '+' : W!.data[k] < 0 ? '-' : ''}${Math.abs(W!.data[k]).toFixed(2)}\\,${st.from[0] === strataInput(info!.graph) ? `x_{${i + 1}}` : `h_{${i + 1}}`}`).join(' ');
  const act = st.detail.split(',')[0];
  return (
    <div className="unit-view">
      {incoming.length > 0 && <div style={{ gridColumn: '1 / -1', minWidth: 0 }}><Tex block>{`z = ${terms}${incoming.length > 4 ? '+ \\cdots' : ''} ${b ? `${b.data[unit] >= 0 ? '+' : '-'} ${Math.abs(b.data[unit]).toFixed(2)}` : ''}${act !== 'linear' ? `, \\quad a = \\mathrm{${act}}(z)` : ''}`}</Tex></div>}
      <div className="stack tight">
        <UnitMap data={f.data} offset={unit * G2} G={snap.unitSize} size={190} max={Math.max(Math.abs(lo), Math.abs(hi), 1e-9)} />
        <p className="small muted">Output across the input plane, from {fmt(lo)} to {fmt(hi)}.</p>
        {st.kind === 'hidden' && <Check label="Silence this unit" checked={silent} onChange={(v) => setAblated(st.show, v ? [...off, unit] : off.filter((u) => u !== unit))} />}
        {silent && <p className="small muted">Its output is forced to zero in every prediction and training step.</p>}
      </div>
      {incoming.length > 0 && (
        <div className="stack tight">
          <div className="scroll-x" style={{ maxHeight: 260, overflowY: 'auto' }}>
            <table className="data">
              <thead><tr><th>From</th><th className="n">Weight</th><th className="n">Gradient</th><th className="n">Last update</th></tr></thead>
              <tbody>
                {incoming.map(({ i, k }) => (
                  <tr key={i}>
                    <td>{names(st.from[0], i)}</td>
                    <td className="n"><NumberInput label={`Weight from ${names(st.from[0], i)}`} value={W!.data[k]} onChange={(value) => send({ type: 'param', key: W!.key, index: k, value })} /></td>
                    <td className="n">{fmt(W!.grad?.[k])}</td><td className="n">{fmt(W!.update?.[k])}</td>
                  </tr>
                ))}
                {b && <tr><td>Bias</td><td className="n"><NumberInput label="Bias" value={b.data[unit]} onChange={(value) => send({ type: 'param', key: b.key, index: unit, value })} /></td><td className="n">{fmt(b.grad?.[unit])}</td><td className="n">{fmt(b.update?.[unit])}</td></tr>}
              </tbody>
            </table>
          </div>
          {health && (health.dead[unit] > 0 || health.saturated[unit] > 0) && (
            <p className="small muted"><span style={{ color: c.ink }}>{health.dead[unit] > 0 ? `Inactive on ${pct(health.dead[unit], 0)} of training points.` : `Saturated on ${pct(health.saturated[unit], 0)} of training points.`}</span></p>
          )}
        </div>
      )}
    </div>
  );
}
const strataInput = (g: { nodes: { id: string; type: string }[] }) => g.nodes.find((n) => n.type === 'input')!.id;

function LayerView({ st, snap, names }: { st: Stratum; snap: Snapshot; names: ReturnType<typeof nameUnits> }) {
  const { frozen, setFrozen, send, info } = usePlayground();
  const c = useColors();
  const [tab, setTab] = useState<'dist' | 'W' | 'grad' | 'update'>('dist');
  const [cell, setCell] = useState<[number, number] | null>(null);
  const q = snap.stats.find((s) => s.id === st.id);
  const out = snap.stats.find((s) => s.id === st.show) ?? q;
  const W = get(snap, `${st.id}/W`);
  if (!q || !out) return <p className="muted">This layer has no parameters.</p>;
  const params = snap.params.filter((p) => p.key.startsWith(`${st.id}/`));
  const M = tab === 'W' ? W?.data : tab === 'grad' ? W?.grad : W?.update;
  const dead = q.dead.filter((d) => d > 0.99).length;
  const sat = q.saturated.filter((d) => d > 0.5).length;
  return (
    <div className="stack">
      <Stats items={[
        { label: 'Weight norm', value: fmt(q.weightNorm) }, { label: 'Gradient norm', value: fmt(q.gradNorm) },
        { label: 'Update size ÷ weight size', value: fmt(q.updateRatio) }, { label: 'Mean activation', value: fmt(out.outMean), sub: `± ${fmt(out.outStd)}` },
        ...(dead ? [{ label: 'Dead units', value: `${dead} of ${q.units}` }] : []), ...(sat ? [{ label: 'Saturated units', value: `${sat} of ${q.units}` }] : []),
      ]} />
      <div className="row between">
        <Check label={`Freeze this layer (${params.reduce((t, p) => t + p.data.length, 0)} parameters stop training)`} checked={frozen.includes(st.id)} onChange={(v) => setFrozen(st.id, v)} />
      </div>
      <div>
        <Tabs label="Layer details" value={tab} onChange={setTab} options={[{ value: 'dist', label: 'Distributions' }, { value: 'W', label: 'Weights' }, { value: 'grad', label: 'Gradients' }, { value: 'update', label: 'Last update' }]} />
        {tab === 'dist' ? (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: '0.6rem 1.2rem' }}>
            <Histogram {...q.pre} label="Before activation" color={c.ink3} />
            <Histogram {...out.out} label="After activation" color={c.cat[0]} />
            <Histogram {...q.grad} label="Weight gradients" color={c.cat[2]} />
          </div>
        ) : W && M ? (
          <div className="stack tight">
            <Heatmap
              data={M} rows={W.shape[0]} cols={W.shape[1]} label={`${tab} matrix of ${st.name}`} maxCell={34} minCell={8} rowLabels rowName={(i) => shortName(names(st.from[0], i))} colName={(j) => names(st.show, j)}
              showValues={W.shape[1] <= 12} format={(v) => fmt(v, 2)} selected={cell} onPick={(r, k) => setCell([r, k])}
            />
            {cell && cell[0] < W.shape[0] && cell[1] < W.shape[1] && (
              <div className="row small">
                <span>{names(st.from[0], cell[0])} to {names(st.show, cell[1])}:</span>
                <NumberInput label="Selected weight" value={W.data[cell[0] * W.shape[1] + cell[1]]} onChange={(value) => send({ type: 'param', key: W.key, index: cell[0] * W.shape[1] + cell[1], value })} />
                <span className="muted">gradient {fmt(W.grad?.[cell[0] * W.shape[1] + cell[1]])}</span>
              </div>
            )}
            <p className="small muted">Rows are inputs, columns are units. Click a cell to change that weight.</p>
          </div>
        ) : <p className="small muted">Nothing here until the first training step.</p>}
      </div>
      {st.kind === 'hidden' && <SignalBars info={info!} snap={snap} />}
    </div>
  );
}
const shortName = (s: string) => s.replace(/^Hidden (\d+) unit (\d+)$/, 'h$1.$2');

function SignalBars({ info, snap }: { info: { graph: Parameters<typeof strataOf>[0] }; snap: Snapshot }) {
  const c = useColors();
  const rows = strataOf(info.graph).filter((s) => s.kind !== 'input').map((s) => ({ s, v: snap.stats.find((q) => q.id === s.show)?.signal ?? 0 }));
  return (
    <div className="stack tight">
      <h3>Gradient reaching each layer</h3>
      <Bars items={rows.map(({ s, v }) => ({ key: s.id, label: s.name, value: v, color: c.cat[2] }))} />
      <p className="small muted">Root-mean-square of ∂loss/∂output per example. Bars that shrink toward the input show a vanishing gradient.</p>
    </div>
  );
}
