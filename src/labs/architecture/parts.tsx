import { useState } from 'react';
import { text } from '../../architecture/tasks';
import { branch, canConnect, connect, disconnect, insertAfter, remove, update } from '../../architecture/edit';
import { ACTIVATIONS, INITS, LAYERS, type GraphInfo, type GraphSpec, type NodeSpec, type NodeType } from '../../nn/layers';
import { Button, Check, Modal, NumberInput, Select, Slider } from '../../ui/controls';
import { compact, int, plural } from '../../ui/format';

const labelOf = (o: { value: string; label: string }[], v: string | undefined) => o.find((q) => q.value === v)?.label ?? v ?? '';

/** The settings of a layer in one short line. */
export function summary(n: NodeSpec): string {
  const act = n.activation && n.activation !== 'linear' ? `, ${labelOf(ACTIVATIONS, n.activation)}` : '';
  switch (n.type) {
    case 'dense': return `${plural(n.units!, 'unit')}${act}`;
    case 'activation': return labelOf(ACTIVATIONS, n.activation);
    case 'dropout': return `drops ${Math.round(n.rate! * 100)}%`;
    case 'conv2d': return `${n.filters} filters, ${n.kernel} × ${n.kernel}${n.stride! > 1 ? `, stride ${n.stride}` : ''}${act}`;
    case 'maxpool': case 'avgpool': return `${n.size} × ${n.size}, stride ${n.stride ?? n.size}`;
    case 'embedding': return `${n.vocab} tokens, ${n.dim} dimensions`;
    case 'posenc': return n.posKind === 'learned' ? 'learned' : 'sinusoidal';
    case 'rnn': return `${n.units} units${n.returnSequences ? ', every step' : ''}`;
    case 'attention': return `${plural(n.heads!, 'head')}${n.causal ? ', causal' : ''}`;
    case 'transformer': return `${plural(n.heads!, 'head')}, width ${n.ff}`;
    case 'seqpool': return n.pool === 'last' ? 'last step' : 'mean over time';
    default: return '';
  }
}
export const title = (n: NodeSpec): string => (n.type === 'rnn' ? { rnn: 'Recurrent (tanh)', gru: 'GRU', lstm: 'LSTM' }[n.cell!] : n.type === 'add' ? 'Add' : LAYERS[n.type].label);

const u = (v: number, max: number, lo: number, hi: number) => lo + (hi - lo) * Math.min(1, Math.log2(v + 1) / Math.log2(max + 1));

/** A sketch of the data that leaves a layer: a column for a vector, a sheet stack for an image, a strip for a sequence. */
export function Glyph({ shape, sequence, x = 0, y = 0 }: { shape: number[] | null; sequence?: boolean; x?: number; y?: number }) {
  if (!shape) return <g transform={`translate(${x},${y})`} className="glyph bad"><path d="M12 12 24 24M24 12 12 24" /></g>;
  if (shape.length === 3) {
    const s = u(shape[0], 64, 7, 22);
    const k = Math.min(6, Math.max(1, Math.round(Math.log2(shape[2]) + 1)));
    const w = s + (k - 1) * 2.4;
    return <g transform={`translate(${x + 18 - w / 2},${y + 18 - w / 2})`} className="glyph">{Array.from({ length: k }, (_, i) => <rect key={i} x={i * 2.4} y={(k - 1 - i) * 2.4} width={s} height={s} rx={1.5} />)}</g>;
  }
  if (shape.length === 2 || sequence) {
    const h = shape.length === 2 ? u(shape[1], 256, 5, 26) : 5;
    const n = Math.min(8, shape[0]);
    return <g transform={`translate(${x + 18 - (n * 4) / 2},${y + 18 - h / 2})`} className="glyph">{Array.from({ length: n }, (_, i) => <rect key={i} x={i * 4} y={0} width={3} height={h} rx={1} />)}</g>;
  }
  const h = u(shape[0], 512, 4, 32);
  return <g transform={`translate(${x + 14},${y + 18 - h / 2})`} className="glyph"><rect width={8} height={h} rx={2} /></g>;
}

export function LayerForm({ graph, info, node: n, commit, wiring }: { graph: GraphSpec; info: GraphInfo; node: NodeSpec; commit(g: GraphSpec): void; wiring?: boolean }) {
  const def = LAYERS[n.type];
  const ni = info.nodes[n.id];
  const set = (d: Partial<NodeSpec>) => commit(update(graph, n.id, d));
  const params = ni?.params ?? [];
  return (
    <div className="stack tight">
      <p className="small muted">{def.about}</p>
      <div className="arch-fields">
        {def.fields.map((f) => {
          const v = n[f.key];
          if (f.kind === 'select') return <Select key={f.key} label={f.label} value={String(v ?? (f.key === 'init' ? 'glorotUniform' : f.key === 'activation' ? 'linear' : f.options![0].value))} options={f.key === 'init' ? INITS : f.options!} onChange={(q) => set({ [f.key]: q })} />;
          if (f.kind === 'bool') return <Check key={f.key} label={f.label} checked={f.key === 'useBias' ? v !== false : !!v} onChange={(q) => set({ [f.key]: q })} />;
          if (f.kind === 'float') return <Slider key={f.key} label={f.label} value={Number(v ?? 0)} min={f.min!} max={f.max!} step={f.step} onChange={(q) => set({ [f.key]: q })} />;
          return <div key={f.key} className="field"><label htmlFor={`${n.id}-${f.key}`}>{f.label}</label><NumberInput id={`${n.id}-${f.key}`} wide label={f.label} int value={Number(v ?? (f.key === 'stride' ? n.size : f.min))} min={f.min} max={f.max} onChange={(q) => set({ [f.key]: q })} /></div>;
        })}
      </div>
      {params.length > 0 && <>
        <Check label="Frozen: keep these parameters as they are" checked={!!n.frozen} onChange={(frozen) => set({ frozen: frozen || undefined })} />
        <p className="small muted">{params.map((p) => `${p.name} is ${text(p.shape)}`).join(', ')}. {plural(ni.paramCount, 'parameter')} in total.</p>
      </>}
      {ni?.shape && n.type !== 'input' && <p className="small muted">Takes {ni.inShapes.map(text).join(' and ')}, gives {text(ni.shape)}. {ni.macs > 0 ? `About ${compact(ni.macs)} multiply-adds for one example.` : 'No multiplications.'}</p>}
      {wiring && n.type !== 'input' && (
        <fieldset className="arch-wires"><legend>{def.arity === 'many' ? 'Reads from' : 'Reads from one layer'}</legend>
          {graph.nodes.filter((q) => n.inputs.includes(q.id) || canConnect(graph, q.id, n.id)).map((q) => (
            <Check key={q.id} label={<>{q.id} <span className="muted">{info.nodes[q.id]?.shape ? text(info.nodes[q.id].shape!) : ''}</span></>} checked={n.inputs.includes(q.id)} onChange={(on) => commit(on ? connect(graph, q.id, n.id) : disconnect(graph, q.id, n.id))} />
          ))}
        </fieldset>
      )}
    </div>
  );
}

const GROUPS = ['Core', 'Image', 'Sequence', 'Normalization', 'Merge'] as const;

/** Offers every layer type, and says why some cannot go here. */
export function Palette({ graph, info, after, beside, onClose, commit }: { graph: GraphSpec; info: GraphInfo; after: string | null; beside?: boolean; onClose(): void; commit(g: GraphSpec, id: string): void }) {
  const from = after ? info.nodes[after]?.shape : null;
  const why = (t: NodeType): string | null => {
    if (!from) return null;
    const n = { id: '', type: t, inputs: [], ...LAYERS[t].defaults } as NodeSpec;
    try {
      const s = LAYERS[t].shape([from], n);
      return s.every((d) => d > 0) ? null : 'The result would be empty';
    } catch (e) { return (e as Error).message; }
  };
  return (
    <Modal open={!!after} title={beside ? `Start a branch from ${after}` : `Add a layer after ${after ?? ''}`} onClose={onClose}>
      {from && <p className="small muted">It will receive {text(from)}.</p>}
      {GROUPS.map((g) => {
        const types = (Object.keys(LAYERS) as NodeType[]).filter((t) => LAYERS[t].group === g && t !== 'input' && (beside || LAYERS[t].arity !== 'many'));
        if (!types.length) return null;
        return <section key={g} className="arch-group"><h3>{g}</h3><div className="arch-choices">{types.map((t) => {
          const no = why(t);
          return <button key={t} type="button" className="arch-choice" disabled={!!no} onClick={() => {
            const extra: Partial<NodeSpec> = t === 'transformer' && from ? { heads: from[1] % 2 === 0 ? 2 : 1, causal: false } : t === 'attention' && from ? { heads: from[1] % 2 === 0 ? 2 : 1 } : {};
            const r = (beside ? branch : insertAfter)(graph, after!, t, extra);
            commit(r.graph, r.id);
          }}><b>{LAYERS[t].label}</b><span>{no ? `${no}.`.replace('..', '.') : LAYERS[t].about}</span></button>;
        })}</div></section>;
      })}
    </Modal>
  );
}

export function RemoveButton({ graph, node, commit }: { graph: GraphSpec; node: NodeSpec; commit(g: GraphSpec): void }) {
  return <Button size="sm" icon="trash" disabled={node.type === 'input'} onClick={() => commit(remove(graph, node.id))}>Remove</Button>;
}

export function LayerTable({ graph, info, grads }: { graph: GraphSpec; info: GraphInfo; grads: Record<string, { grad: number; weight: number }> | null }) {
  void grads;
  return (
    <div className="scroll-x"><table className="data">
      <thead><tr><th>Layer</th><th>Kind</th><th>Reads from</th><th className="n">Output shape</th><th className="n">Trainable</th><th className="n">Frozen</th><th className="n">Multiply-adds</th><th className="n">Values kept</th></tr></thead>
      <tbody>{info.order.map((n) => {
        const q = info.nodes[n.id];
        return <tr key={n.id}><td>{n.id}{n.id === graph.output && <span className="muted"> (output)</span>}</td><td>{title(n)}{summary(n) && <span className="muted">, {summary(n)}</span>}</td><td>{n.inputs.join(', ') || '–'}</td><td className="n">{q.shape ? text(q.shape) : <span className="bad-text">does not fit</span>}</td><td className="n">{n.frozen ? '–' : q.paramCount ? int(q.paramCount) : '–'}</td><td className="n">{n.frozen && q.paramCount ? int(q.paramCount) : '–'}</td><td className="n">{q.macs ? int(q.macs) : '–'}</td><td className="n">{q.shape ? int(q.shape.reduce((a, b) => a * b, 1)) : '–'}</td></tr>;
      })}</tbody>
      <tfoot><tr><td><b>Total</b></td><td /><td /><td /><td className="n"><b>{int(info.trainableParams)}</b></td><td className="n"><b>{int(info.frozenParams)}</b></td><td className="n"><b>{int(info.totalMacs)}</b></td><td className="n"><b>{int(info.order.reduce((s, n) => s + (info.nodes[n.id].shape?.reduce((a, b) => a * b, 1) ?? 0), 0))}</b></td></tr></tfoot>
    </table></div>
  );
}

export function useAdder() {
  const [at, setAt] = useState<{ id: string; beside?: boolean } | null>(null);
  return { at, open: (id: string, beside = false) => setAt({ id, beside }), close: () => setAt(null) };
}
