import { move, remove, setSkip, type Item } from '../../architecture/edit';
import { text } from '../../architecture/tasks';
import type { GraphInfo, GraphSpec } from '../../nn/layers';
import { Button, Check } from '../../ui/controls';
import { plural } from '../../ui/format';
import { Glyph, LayerForm, summary, title } from './parts';

export function Stack({ graph, info, items, selected, select, commit, onAdd }: { graph: GraphSpec; info: GraphInfo; items: Item[]; selected: string | null; select(id: string | null): void; commit(g: GraphSpec): void; onAdd(after: string): void }) {
  const wrong = new Map(info.errors.map((e) => [e.id, e.message]));
  return (
    <ol className="arch-stack">
      {items.map(({ node: n, skip }, i) => {
        const q = info.nodes[n.id];
        const open = selected === n.id;
        const canSkip = i > 0 && !!q.shape && q.inShapes.length === 1 && q.shape.join() === q.inShapes[0].join() && n.id !== graph.output;
        return (
          <li key={n.id}>
            <div className="arch-layer" data-open={open} data-bad={wrong.has(n.id) || !q.shape} data-frozen={!!n.frozen}>
              <button type="button" className="arch-head" aria-expanded={open} disabled={n.type === 'input'} onClick={() => select(open ? null : n.id)}>
                <svg width={36} height={36} aria-hidden><Glyph shape={q.shape} sequence={n.type === 'input' && graph.nodes.some((k) => k.type === 'embedding')} /></svg>
                <span className="arch-name"><b>{title(n)}</b>{summary(n) && <span>{summary(n)}</span>}{skip && <span>added to its input</span>}{n.frozen && <span>frozen</span>}</span>
                <span className="arch-meta"><span>{q.shape ? text(q.shape) : 'does not fit'}</span><span className="muted">{q.paramCount ? plural(q.paramCount, 'parameter') : n.type === 'input' ? 'the data' : 'no parameters'}</span></span>
                {n.type !== 'input' && <svg className="arch-chevron" width={14} height={14} viewBox="0 0 14 14" aria-hidden><path d={open ? 'M2 9.5 7 4.5l5 5' : 'M2 4.5 7 9.5l5-5'} /></svg>}
              </button>
              {wrong.has(n.id) && <p className="arch-error">{wrong.get(n.id)}.</p>}
              {open && n.type !== 'input' && <div className="arch-body">
                <LayerForm graph={graph} info={info} node={n} commit={commit} />
                {(canSkip || skip) && <Check label="Add this layer’s input to its output (skip connection)" checked={!!skip} onChange={(on) => commit(setSkip(graph, items, i, on))} />}
                <div className="row tight">
                  <Button size="sm" disabled={i <= 1} onClick={() => commit(move(items, i, -1))}>Move up</Button>
                  <Button size="sm" disabled={i === items.length - 1} onClick={() => commit(move(items, i, 1))}>Move down</Button>
                  <Button size="sm" icon="trash" disabled={items.length <= 2} onClick={() => commit(skip ? remove(setSkip(graph, items, i, false), n.id) : remove(graph, n.id))}>Remove</Button>
                </div>
              </div>}
            </div>
            <button type="button" className="arch-add" aria-label={`Add a layer after ${n.id}`} onClick={() => onAdd(skip ?? n.id)}><span>Add a layer</span></button>
          </li>
        );
      })}
    </ol>
  );
}
