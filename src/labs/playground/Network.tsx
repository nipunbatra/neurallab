/** The network as a section through depth, with editable structure, live unit maps and clickable weights. */
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { LAYERS, analyzeGraph, type GraphSpec } from '../../nn/layers';
import type { Snapshot } from '../../nn/session';
import { usePlayground } from '../../store/playground';
import { Icon, Button, Level, Panel, Slider, Stepper } from '../../ui/controls';
import { fmt, int, pct } from '../../ui/format';
import { MiniScatter, ScaleKey, UnitMap, useCanvas } from '../../ui/plots';
import { sequentialCss, useColors, useLevel } from '../../ui/theme';
import { go } from '../../lib/router';

export interface Stratum {
  /** Node that owns the weights. */
  id: string;
  /** Node whose output is drawn, after any normalization and activation. */
  show: string;
  from: string[];
  skips: string[];
  name: string;
  detail: string;
  kind: 'input' | 'hidden' | 'output';
}

const UNARY = new Set(['batchnorm', 'layernorm', 'activation', 'dropout']);

/** Folds normalization, activation, dropout and residual sums into the dense layer they belong to. */
export function strataOf(g: GraphSpec): Stratum[] {
  const { order } = analyzeGraph(g);
  const out: Stratum[] = [];
  const owner = new Map<string, Stratum>();
  let k = 0;
  for (const n of order) {
    const prev = owner.get(n.inputs[0]);
    if (prev && prev.kind !== 'input' && UNARY.has(n.type)) {
      if (n.type !== 'dropout') prev.show = n.id;
      const word = n.type === 'activation' ? n.activation! : n.type === 'dropout' ? `${Math.round((n.rate ?? 0) * 100)}% dropout` : LAYERS[n.type].label.toLowerCase();
      prev.detail = prev.detail === 'linear' ? word : `${prev.detail}, ${word}`;
      owner.set(n.id, prev);
      continue;
    }
    if (n.type === 'add' && prev && prev.kind !== 'input') {
      prev.show = n.id;
      prev.skips = n.inputs.slice(1).map((i) => owner.get(i)!.show);
      prev.detail += ', plus skip';
      owner.set(n.id, prev);
      continue;
    }
    const last = n.id === g.output;
    const s: Stratum = {
      id: n.id, show: n.id, from: n.inputs.map((i) => owner.get(i)?.show ?? i), skips: [],
      kind: n.type === 'input' ? 'input' : last ? 'output' : 'hidden',
      name: n.type === 'input' ? 'Input' : last ? 'Output' : n.type === 'dense' ? `Hidden ${++k}` : LAYERS[n.type].label,
      detail: n.type === 'dense' ? n.activation ?? 'linear' : '',
    };
    out.push(s);
    owner.set(n.id, s);
  }
  return out;
}

const MAX_SHOWN = 48;
const tileSize = (u: number, w: number) => {
  const per = Math.min(u, MAX_SHOWN);
  const fit = Math.floor((w + 8) / per - 8);
  return Math.max(24, Math.min(per <= 6 ? 54 : 46, fit));
};

interface Link { key: string; from: string; to: string; i: number; j: number; w: number; p: [number, number, number, number] }

export function NetworkSection() {
  const s = usePlayground();
  const { info, snap, config, selection } = s;
  const c = useColors();
  const adv = useLevel('advanced');
  const strata = useMemo(() => (info ? strataOf(info.graph) : []), [info]);
  const root = useRef<HTMLDivElement>(null);
  const tiles = useRef(new Map<string, HTMLElement>());
  const [box, setBox] = useState({ w: 0, h: 0, unitsW: 300 });
  const [hover, setHover] = useState<{ link: Link; x: number; y: number } | null>(null);
  const [edit, setEdit] = useState<{ link: Link; x: number; y: number } | null>(null);
  const [tick, setTick] = useState(0);

  useLayoutEffect(() => {
    const el = root.current;
    if (!el) return;
    const read = () => {
      const u = el.querySelector('.units');
      setBox((b) => {
        const n = { w: el.clientWidth, h: el.clientHeight, unitsW: u?.clientWidth ?? 300 };
        return n.w === b.w && n.h === b.h && n.unitsW === b.unitsW ? b : n;
      });
      setTick((t) => t + 1);
    };
    const o = new ResizeObserver(read);
    o.observe(el);
    read();
    return () => o.disconnect();
  }, [strata.length, !!snap]);
  useEffect(() => setEdit(null), [info]);

  const links = useMemo(() => {
    const el = root.current;
    if (!el || !snap || !info) return [] as Link[];
    const o = el.getBoundingClientRect();
    const pos = (id: string, u: number, side: 'top' | 'bottom') => {
      const t = tiles.current.get(`${id}:${u}`);
      if (!t) return null;
      const r = t.getBoundingClientRect();
      return [r.left + r.width / 2 - o.left, (side === 'top' ? r.top : r.bottom) - o.top] as const;
    };
    const out: Link[] = [];
    for (const st of strata) {
      const W = snap.params.find((p) => p.key === `${st.id}/W`);
      if (!W) continue;
      const [a, b] = W.shape;
      for (let i = 0; i < Math.min(a, MAX_SHOWN); i++) {
        const p = pos(st.from[0], i, 'bottom');
        if (!p) continue;
        for (let j = 0; j < Math.min(b, MAX_SHOWN); j++) {
          const q = pos(st.show, j, 'top');
          if (q) out.push({ key: W.key, from: st.from[0], to: st.show, i, j, w: W.data[i * b + j], p: [p[0], p[1], q[0], q[1]] });
        }
      }
    }
    return out;
  }, [snap, strata, box, tick, info]);

  const maxW = useMemo(() => links.reduce((m, l) => Math.max(m, Math.abs(l.w)), 1e-6), [links]);
  const unitSel = selection?.kind === 'unit' ? selection : null;
  const isHot = (l: Link) => !!unitSel && ((l.to === unitSel.id && l.j === unitSel.unit) || (l.from === unitSel.id && l.i === unitSel.unit));

  const canvas = useCanvas(box.w, box.h, (ctx) => {
    const sorted = links.length > 900 ? [...links].sort((a, b) => Math.abs(b.w) - Math.abs(a.w)).slice(0, 900) : links;
    const draw = (l: Link, strong: boolean) => {
      const [x0, y0, x1, y1] = l.p;
      const u = Math.abs(l.w) / maxW;
      const m = (y0 + y1) / 2;
      ctx.beginPath();
      ctx.moveTo(x0, y0 + 2);
      ctx.bezierCurveTo(x0, m, x1, m, x1, y1 - 2);
      ctx.strokeStyle = l.w >= 0 ? c.cat[1] : c.cat[0];
      ctx.globalAlpha = strong ? 0.95 : (unitSel ? 0.12 : 0.18 + 0.67 * u);
      ctx.lineWidth = 0.6 + 4.6 * u + (strong ? 0.8 : 0);
      ctx.stroke();
    };
    for (const l of sorted) if (!isHot(l)) draw(l, false);
    for (const l of sorted) if (isHot(l)) draw(l, true);
    const f = edit?.link ?? hover?.link;
    if (f) {
      const l = links.find((q) => q.key === f.key && q.i === f.i && q.j === f.j);
      if (l) {
        ctx.globalAlpha = 1;
        const [x0, y0, x1, y1] = l.p;
        const m = (y0 + y1) / 2;
        ctx.beginPath();
        ctx.moveTo(x0, y0 + 2);
        ctx.bezierCurveTo(x0, m, x1, m, x1, y1 - 2);
        ctx.strokeStyle = c.panel;
        ctx.lineWidth = 9;
        ctx.stroke();
        ctx.strokeStyle = c.ink;
        ctx.lineWidth = 6;
        ctx.stroke();
        ctx.strokeStyle = l.w >= 0 ? c.cat[1] : c.cat[0];
        ctx.lineWidth = 3.2;
        ctx.stroke();
      }
    }
    // Residual paths run down the side, bypassing the layers they skip.
    ctx.globalAlpha = 0.9;
    const o = root.current!.getBoundingClientRect();
    for (const st of strata)
      for (const from of st.skips) {
        const a = tiles.current.get(`${from}:0`)?.getBoundingClientRect();
        const b = tiles.current.get(`${st.show}:0`)?.getBoundingClientRect();
        if (!a || !b) continue;
        const x = Math.min(a.left, b.left) - o.left - 14;
        ctx.beginPath();
        ctx.moveTo(a.left - o.left - 4, a.top + a.height / 2 - o.top);
        ctx.quadraticCurveTo(x - 8, a.top + a.height / 2 - o.top, x - 8, (a.bottom + b.top) / 2 - o.top);
        ctx.quadraticCurveTo(x - 8, b.top + b.height / 2 - o.top, b.left - o.left - 4, b.top + b.height / 2 - o.top);
        ctx.strokeStyle = c.ink2;
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    ctx.globalAlpha = 1;
  }, [links, c, hover, edit, unitSel?.id, unitSel?.unit, maxW]);

  /** Nearest link to a pointer: at the pointer's height, the horizontal gap to each curve. */
  const nearest = (x: number, y: number, tol: number): Link | null => {
    let best: Link | null = null;
    let bd = tol;
    for (const l of links) {
      const [x0, y0, x1, y1] = l.p;
      if (y < y0 + 3 || y > y1 - 3) continue;
      const v = (y - y0) / (y1 - y0);
      let lo = 0;
      let hi = 1;
      for (let k = 0; k < 14; k++) {
        const t = (lo + hi) / 2;
        const yy = 1.5 * (1 - t) ** 2 * t + 1.5 * (1 - t) * t * t + t ** 3;
        if (yy < v) lo = t;
        else hi = t;
      }
      const t = lo;
      const d = Math.abs(x - ((1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * x0 + 3 * (1 - t) * t * t * x1 + t ** 3 * x1));
      if (d < bd) { bd = d; best = l; }
    }
    return best;
  };
  const onMove = (e: React.PointerEvent) => {
    if ((e.target as HTMLElement).closest('.pop, button')) return setHover(null);
    const o = root.current!.getBoundingClientRect();
    const l = nearest(e.clientX - o.left, e.clientY - o.top, 9);
    setHover(l ? { link: l, x: e.clientX - o.left, y: e.clientY - o.top } : null);
  };
  const onClick = (e: React.MouseEvent) => {
    if ((e.target as HTMLElement).closest('.pop, button')) return;
    const o = root.current!.getBoundingClientRect();
    const x = e.clientX - o.left;
    const y = e.clientY - o.top;
    const l = nearest(x, y, 16);
    setEdit(l ? { link: l, x, y } : null);
    if (l) s.select({ kind: 'weight', id: l.key, from: l.i, to: l.j });
  };

  if (!info || !snap) return <Panel title="Network"><p className="muted">{s.error ? 'The network appears here once the settings work.' : 'Setting up the network.'}</p></Panel>;
  const custom = !!config.graph;
  const hidden = config.net.hidden;
  const setHidden = (h: number[]) => s.patch((k) => ({ ...k, net: { ...k.net, hidden: h } }));
  const maxSignal = Math.max(1e-300, ...snap.stats.map((q) => q.signal));
  const total = snap.params.reduce((t, p) => t + p.data.length, 0);
  const names = nameUnits(strata, info.inputNames);
  let hi = -1;

  return (
    <Panel
      title="Network" className="network"
      actions={custom ? (
        <>
          <span className="small muted">Graph from the architecture lab</span>
          <Button size="sm" onClick={() => go('architecture')}>Edit graph</Button>
          <Button size="sm" onClick={() => s.patch((k) => ({ ...k, graph: null }))}>Use layer list</Button>
        </>
      ) : (
        <>
          <span className="small muted">{int(total)} parameters</span>
          <Button size="sm" disabled={hidden.length >= 8} onClick={() => setHidden([...hidden, hidden.at(-1) ?? 4])}>Add layer</Button>
        </>
      )}
    >
      <div className="section" ref={root} onPointerMove={onMove} onPointerLeave={() => setHover(null)} onClick={onClick} style={{ cursor: hover ? 'pointer' : undefined }}>
        <canvas className="links" ref={canvas} aria-hidden="true" />
        {strata.map((st, r) => {
          const f = snap.fields.find((q) => q.id === st.show);
          const stat = snap.stats.find((q) => q.id === st.show) ?? snap.stats.find((q) => q.id === st.id);
          const health = snap.stats.find((q) => q.id === st.id || q.id === st.show);
          const rep = snap.reps.find((q) => q.id === st.show) ?? (st.kind === 'input' ? snap.reps[0] : undefined);
          const n = f?.units ?? 0;
          const size = tileSize(n, box.unitsW);
          const isHidden = st.kind === 'hidden';
          if (isHidden) hi++;
          const layer = hi;
          const off = new Set(s.ablated[st.show] ?? []);
          return (
            <div className="stratum" key={st.id} style={{ '--d': `${strata.length > 1 ? (r / (strata.length - 1)) * 24 : 0}%` } as React.CSSProperties}>
              <div style={{ position: 'relative', zIndex: 2 }}>
                {st.kind === 'input' ? <span className="name">Input</span> : (
                  <div className="name-row">
                    <button type="button" className="name" onClick={() => s.select({ kind: 'layer', id: st.id })} title="Inspect this layer">{st.name}</button>
                    {isHidden && !custom && <button type="button" className="drop" aria-label={`Remove ${st.name}`} title={`Remove ${st.name}`} onClick={() => setHidden(hidden.filter((_, i) => i !== layer))}><Icon name="close" /></button>}
                  </div>
                )}
                <div className="meta">{st.kind === 'input' ? 'after scaling' : st.kind === 'output' ? (info.task === 'classification' ? (info.classes === 2 ? 'one logit' : `${info.classes} logits`) : info.loss === 'gaussianNLL' ? 'mean, log variance' : 'predicted value') : st.detail}{s.frozen.includes(st.id) ? ', frozen' : ''}</div>
                {isHidden && !custom && (
                  <div className="row tight" style={{ marginTop: 5 }}>
                    <Stepper label={`units in ${st.name}`} value={hidden[layer]} min={1} max={48} onChange={(v) => setHidden(hidden.map((h, i) => (i === layer ? v : h)))} />
                  </div>
                )}
                {st.kind !== 'input' && adv && stat && (
                  <div className="signal" title={`Gradient reaching this layer: ${fmt(stat.signal)} (RMS per example). Bar length is logarithmic, six decades.`}>
                    <i style={{ width: `${Math.max(0, Math.min(1, 1 + Math.log10(Math.max(stat.signal, 1e-300) / maxSignal) / 6)) * 100}%` }} />
                  </div>
                )}
              </div>
              <div className="units">
                {f && Array.from({ length: Math.min(n, MAX_SHOWN) }, (_, u) => {
                  let m = 1e-9;
                  const G2 = snap.unitSize ** 2;
                  for (let i = u * G2; i < (u + 1) * G2; i++) m = Math.max(m, Math.abs(f.data[i]));
                  const dead = isHidden && health ? health.dead[u] ?? 0 : 0;
                  const sat = isHidden && health ? health.saturated[u] ?? 0 : 0;
                  const label = names(st.show, u);
                  return (
                    <button
                      key={u} type="button" ref={(el) => { if (el) tiles.current.set(`${st.show}:${u}`, el); else tiles.current.delete(`${st.show}:${u}`); }}
                      className={`unit ${off.has(u) ? 'off' : ''}`} aria-pressed={unitSel?.id === st.show && unitSel.unit === u}
                      aria-label={`${st.name}, ${label}${dead > 0.99 ? ', dead' : ''}${off.has(u) ? ', silenced' : ''}`} title={`${label}${dead > 0.99 ? ': outputs zero for every training point' : sat > 0.5 ? `: saturated on ${pct(sat, 0)} of training points` : ''}`}
                      onClick={() => s.select(unitSel?.id === st.show && unitSel.unit === u ? null : { kind: 'unit', id: st.show, unit: u })}
                    >
                      {st.kind === 'input' && <span className="cap">{label}</span>}
                      <UnitMap data={f.data} offset={u * G2} G={snap.unitSize} size={size} max={m} />
                      {dead > 0.99 && <span className="flag">0</span>}
                      {sat > 0.5 && <span className="flag sat">S</span>}
                    </button>
                  );
                })}
                {n > MAX_SHOWN && <span className="small muted">and {n - MAX_SHOWN} more</span>}
              </div>
              <div className="rep">
                {rep && <RepThumb rep={rep} />}
                {rep && info.task === 'classification' && <div className="cap">{pct(rep.linearSeparability, 0)} linearly separable</div>}
              </div>
            </div>
          );
        })}
        {hover && !edit && <WeightTip link={hover.link} snap={snap} names={names} x={hover.x} y={hover.y} W={box.w} />}
        {edit && <WeightEditor key={`${edit.link.key}${edit.link.i},${edit.link.j}`} link={edit.link} snap={snap} names={names} x={edit.x} y={edit.y} W={box.w} H={box.h} onClose={() => setEdit(null)} />}
      </div>
      <div className="row between small muted" style={{ marginTop: 8 }}>
        <span>Click a line to edit that weight, or a tile to inspect that unit.</span>
        <span className="row"><ScaleKey lo="negative" hi="positive" /><Level from="advanced"><span className="row tight"><svg width="16" height="8"><rect width="16" height="5" y="1.5" rx="2.5" fill={c.cat[2]} /></svg>gradient reaching the layer, log scale</span></Level></span>
      </div>
    </Panel>
  );
}

function RepThumb({ rep }: { rep: Snapshot['reps'][number] }) {
  const { info } = usePlayground();
  const c = useColors();
  const y = useMemo(() => {
    const ds = info!.dataset;
    const out: number[] = [];
    for (let i = 0; i < ds.n && out.length < rep.xy.length / 2; i++) if (ds.split[i] === 0) out.push(ds.y[i]);
    return out;
  }, [info, rep.xy.length]);
  const range = useMemo(() => [Math.min(...y), Math.max(...y)], [y]);
  return <MiniScatter xy={rep.xy} y={y} size={86} height={64} radius={1.6} palette={info!.task === 'regression' ? (v) => sequentialCss(c, 0.15 + (0.85 * (v - range[0])) / (range[1] - range[0] || 1)) : undefined} />;
}

/** Human names for units: input features by name, hidden units as "unit 3 of Hidden 2". */
export function nameUnits(strata: Stratum[], inputs: string[]): (id: string, u: number) => string {
  return (id, u) => {
    const st = strata.find((q) => q.show === id || q.id === id);
    if (!st || st.kind === 'input') return inputs[u] ?? `input ${u + 1}`;
    if (st.kind === 'output') return `output ${u + 1}`;
    return `${st.name} unit ${u + 1}`;
  };
}

type Names = ReturnType<typeof nameUnits>;
const weightAt = (snap: Snapshot, l: Link) => {
  const p = snap.params.find((q) => q.key === l.key)!;
  const k = l.i * p.shape[1] + l.j;
  return { p, k, w: p.data[k], g: p.grad?.[k] ?? null, u: p.update?.[k] ?? null };
};

function WeightTip({ link, snap, names, x, y, W }: { link: Link; snap: Snapshot; names: Names; x: number; y: number; W: number }) {
  const { w, g } = weightAt(snap, link);
  return (
    <div className="tip" style={{ zIndex: 6, top: y + 14, ...(x > W / 2 ? { right: W - x + 8 } : { left: x + 8 }) }}>
      <div className="k">{names(link.from, link.i)} to {names(link.to, link.j)}</div>
      weight <b>{fmt(w)}</b>{g !== null && <>, gradient <b>{fmt(g)}</b></>}
    </div>
  );
}

function WeightEditor({ link, snap, names, x, y, W, H, onClose }: { link: Link; snap: Snapshot; names: Names; x: number; y: number; W: number; H: number; onClose(): void }) {
  const send = usePlayground((s) => s.send);
  const { k, w, g, u } = weightAt(snap, link);
  const [start] = useState(w);
  const lim = Math.max(3, Math.ceil(Math.abs(start) * 2));
  const set = (value: number) => send({ type: 'param', key: link.key, index: k, value });
  return (
    <div className="pop" style={{ left: Math.max(6, Math.min(W - 280, x - 136)), top: Math.max(6, Math.min(H - 230, y + 14)) }} role="dialog" aria-label="Edit weight" onKeyDown={(e) => { if (e.key === 'Escape') onClose(); }}>
      <div className="row between" style={{ flexWrap: 'nowrap', marginBottom: 8 }}><h3>{names(link.from, link.i)} to {names(link.to, link.j)}</h3><Button size="sm" variant="quiet" icon="close" aria-label="Close" onClick={onClose} /></div>
      <Slider label="Weight" value={w} min={-lim} max={lim} step={0.01} onChange={set} />
      <table className="data small" style={{ margin: '8px 0' }}><tbody>
        <tr><td>Gradient of the loss</td><td className="n">{fmt(g)}</td></tr>
        <tr><td>Last training update</td><td className="n">{fmt(u)}</td></tr>
        <tr><td>Training loss now</td><td className="n">{fmt(snap.now.train, 4)}</td></tr>
      </tbody></table>
      <div className="row tight"><Button size="sm" onClick={() => set(start)}>Undo</Button><Button size="sm" onClick={() => set(0)}>Set to zero</Button></div>
    </div>
  );
}
