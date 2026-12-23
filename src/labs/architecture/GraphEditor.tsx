import { useMemo, useRef, useState } from 'react';
import { canConnect, connect, disconnect, layout, remove } from '../../architecture/edit';
import { text } from '../../architecture/tasks';
import type { GraphInfo, GraphSpec } from '../../nn/layers';
import { Glyph, summary, title } from './parts';

const W = 188, H = 48, ROW = 78, PAD = 16;

export function GraphEditor({ graph, info, selected, select, commit }: { graph: GraphSpec; info: GraphInfo; selected: string | null; select(id: string | null): void; commit(g: GraphSpec): void }) {
  const L = useMemo(() => layout(graph), [graph]);
  const svg = useRef<SVGSVGElement>(null);
  const [drag, setDrag] = useState<{ from: string; x: number; y: number; over: string | null } | null>(null);
  const [edge, setEdge] = useState<string | null>(null);
  const gap = Math.max(40, 24 + L.lanes * 11);
  const X = (c: number) => PAD + W / 2 + (c - L.minCol) * (W + gap);
  const Y = (d: number) => PAD + d * ROW;
  const width = X(L.maxCol) + W / 2 + (L.lanes ? 18 + L.lanes * 11 : 0) + PAD;
  const height = Y(L.rows - 1) + H + PAD;
  const at = new Map(L.nodes.map((n) => [n.id, { x: X(n.col), y: Y(n.depth), col: n.col }]));
  const wrong = new Map(info.errors.map((e) => [e.id, e.message]));

  const point = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const x = ((e.clientX - r.left) * width) / r.width;
    const y = ((e.clientY - r.top) * height) / r.height;
    const over = L.nodes.find((n) => Math.abs(x - at.get(n.id)!.x) < W / 2 + 6 && y > at.get(n.id)!.y - 8 && y < at.get(n.id)!.y + H + 8)?.id ?? null;
    return { x, y, over };
  };
  const finish = () => {
    if (drag?.over && canConnect(graph, drag.from, drag.over)) { commit(connect(graph, drag.from, drag.over)); select(drag.over); }
    setDrag(null);
  };
  const cut = (key: string) => { const [a, b] = key.split('>'); commit(disconnect(graph, a, b)); setEdge(null); };

  return (
    <div className="scroll-x arch-canvas" style={{ maxHeight: 700, overflowY: 'auto' }}>
      <svg ref={svg} width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="group" aria-label="Computation graph. Data flows from top to bottom." data-dragging={!!drag}
        onPointerMove={(e) => drag && setDrag({ ...drag, ...point(e) })} onPointerUp={finish} onPointerCancel={() => setDrag(null)}
        onKeyDown={(e) => { if (e.key !== 'Delete' && e.key !== 'Backspace') return; if (edge) { e.preventDefault(); cut(edge); } else if (selected) { e.preventDefault(); commit(remove(graph, selected)); } }}
        onClick={(e) => { if (e.target === svg.current) { select(null); setEdge(null); } }}>
        <defs><marker id="arch-tip" viewBox="0 0 8 8" refX={7} refY={4} markerWidth={7} markerHeight={7} orient="auto-start-reverse"><path d="M0 .6 7.4 4 0 7.4Z" className="arch-tip" /></marker></defs>
        {L.routes.map((r) => {
          const a = at.get(r.from)!, b = at.get(r.to)!;
          const key = `${r.from}>${r.to}`;
          let d: string, mx: number, my: number;
          if (r.lane === null) {
            const y0 = a.y + H, y1 = b.y - 2;
            const k = Math.min(60, (y1 - y0) / 2);
            d = `M${a.x} ${y0}C${a.x} ${y0 + k} ${b.x} ${y1 - k} ${b.x} ${y1}`;
            mx = (a.x + b.x) / 2; my = (y0 + y1) / 2;
          } else {
            const lx = X(0) + W / 2 + 18 + r.lane * 11;
            const s = lx > a.x ? 1 : -1, t = lx > b.x ? 1 : -1;
            const x0 = a.x + (s * W) / 2, x1 = b.x + (t * W) / 2 + t * 2;
            const y0 = a.y + H * 0.64, y1 = b.y + H * 0.34;
            const c = 9;
            d = `M${x0} ${y0}L${lx - s * c} ${y0}Q${lx} ${y0} ${lx} ${y0 + c}L${lx} ${y1 - c}Q${lx} ${y1} ${lx - t * c} ${y1}L${x1} ${y1}`;
            mx = lx; my = (y0 + y1) / 2;
          }
          return (
            <g key={key} className="arch-edge" data-on={edge === key} data-near={selected === r.from || selected === r.to}>
              <path d={d} className="line" markerEnd="url(#arch-tip)" />
              <path d={d} className="hit" onClick={() => { setEdge(edge === key ? null : key); select(null); }}><title>{`${r.from} feeds ${r.to}`}</title></path>
              {edge === key && <g transform={`translate(${mx},${my})`} className="arch-cut" role="button" tabIndex={0} aria-label={`Remove the connection from ${r.from} to ${r.to}`} onClick={() => cut(key)} onKeyDown={(e) => { if (e.key === 'Enter') cut(key); }}><circle r={11} /><path d="M-4 -4 4 4M4 -4 -4 4" /></g>}
            </g>
          );
        })}
        {L.nodes.map(({ id }) => {
          const n = graph.nodes.find((q) => q.id === id)!;
          const q = info.nodes[id];
          const { x, y } = at.get(id)!;
          const target = drag && drag.from !== id ? canConnect(graph, drag.from, id) : null;
          return (
            <g key={id} transform={`translate(${x - W / 2},${y})`} className="arch-node" data-on={selected === id} data-bad={wrong.has(id) || !q.shape} data-frozen={!!n.frozen} data-target={target === null ? undefined : target ? (drag!.over === id ? 'over' : 'yes') : 'no'}>
              <g role="button" tabIndex={0} aria-pressed={selected === id} aria-label={`${title(n)} ${id}, ${q.shape ? `output ${text(q.shape)}` : wrong.get(id) ?? 'does not fit'}`} onClick={() => { select(id); setEdge(null); }} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(id); } }}>
                <rect width={W} height={H} rx={7} />
                <Glyph shape={q.shape} sequence={n.type === 'input' && graph.nodes.some((k) => k.type === 'embedding')} x={4} y={6} />
                <text x={44} y={20} className="t">{title(n)}</text>
                <text x={44} y={36} className="s">{q.shape ? text(q.shape) : 'does not fit'}{id === graph.output ? ', output' : ''}</text>
                <title>{wrong.get(id) ?? `${id}${summary(n) ? `: ${summary(n)}` : ''}`}</title>
              </g>
              <circle className="arch-port" cx={W / 2} cy={H} r={6} />
              <circle className="arch-port-hit" cx={W / 2} cy={H} r={15} onPointerDown={(e) => { e.preventDefault(); svg.current!.setPointerCapture(e.pointerId); setDrag({ from: id, ...point(e) }); }}><title>Drag to another layer to connect them</title></circle>
            </g>
          );
        })}
        {drag && <path className="arch-wire" d={`M${at.get(drag.from)!.x} ${at.get(drag.from)!.y + H}L${drag.x} ${drag.y}`} />}
      </svg>
    </div>
  );
}
