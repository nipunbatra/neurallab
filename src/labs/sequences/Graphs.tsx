import { useEffect, useMemo, useState, type KeyboardEvent } from 'react';
import { defaultGraph, type DepthResult, type GraphConfig, type GraphSnap } from '../../seq/graph-lab';
import { useLoop } from '../../lib/loop';
import { Bars, Key, LineChart } from '../../ui/charts';
import { Button, Check, Group, Lab, Level, Note, Panel, RunBar, Segmented, Select, Slider } from '../../ui/controls';
import { fmt, int, pct } from '../../ui/format';
import { ScaleKey } from '../../ui/plots';
import { divergingCss, textOn, useColors } from '../../ui/theme';
import type { Part } from './index';
import { PartSwitch } from './PartSwitch';

type Snap = GraphSnap & { fixed: NonNullable<GraphSnap['fixed']> };
type Who = 'gcn' | 'mlp' | 'spread' | 'truth';
const DEPTHS = [1, 2, 3, 4, 6, 8, 12, 16];
const mean = (v: number[]) => v.reduce((s, q) => s + q, 0) / v.length;

export function Graphs({ setPart }: { setPart(p: Part): void }) {
  const [cfg, setCfg] = useState<GraphConfig>(defaultGraph);
  const loop = useLoop<GraphSnap, GraphConfig>(() => new Worker(new URL('../../workers/sequences.worker.ts', import.meta.url), { type: 'module' }), cfg, {
    merge: (prev, next) => (next.fixed ? next : { ...next, fixed: prev?.fixed }),
  });
  const c = useColors();
  const snap = loop.snap?.fixed ? (loop.snap as Snap) : null;
  const patch = (p: Partial<GraphConfig>) => setCfg((q) => ({ ...q, ...p }));
  const [who, setWho] = useState<Who>('gcn');
  const [node, setNode] = useState(8);
  const at = snap ? Math.min(node, snap.fixed.n - 1) : 0;
  const rest = snap ? snap.fixed.mask.filter((m) => !m).length : 0;
  return (
    <Lab
      title="Sequences and graphs" lead="Guess the group of every node from a handful of labels, by letting each node average what its neighbours know."
      controls={<>
        <Group title="Data">
          <PartSwitch part="graph" setPart={setPart} />
          <Select label="Graph" value={cfg.graph} options={[{ value: 'karate', label: 'Zachary’s karate club' }, { value: 'blocks', label: 'Random groups' }]} onChange={(graph) => patch({ graph })}
            hint={cfg.graph === 'karate' ? 'The 34 members of a real club that split in two after a dispute (Zachary, 1977). A line means two members met outside the club. Members have no other attributes.' : 'A stochastic block model: nodes link often inside their group and rarely across. Each node also carries eight noisy measurements.'} />
          {cfg.graph === 'blocks' && <>
            <Slider label="Groups" value={cfg.groups} min={2} max={4} int onChange={(groups) => patch({ groups })} />
            <Slider label="Nodes per group" value={cfg.size} min={10} max={40} int onChange={(size) => patch({ size })} />
            <Slider label="Chance of a link inside a group" value={cfg.pin} min={0.02} max={0.6} step={0.01} onChange={(pin) => patch({ pin })} />
            <Slider label="Chance of a link across groups" value={cfg.pout} min={0} max={0.3} step={0.005} onChange={(pout) => patch({ pout })} />
            <Slider label="How telling the measurements are" value={cfg.signal} min={0} max={2} step={0.1} onChange={(signal) => patch({ signal })} />
          </>}
          <Slider label="Labelled nodes per group" value={cfg.labelled} min={1} max={8} int onChange={(labelled) => patch({ labelled })} />
        </Group>
        <Group title="Model">
          <Slider label="Layers" value={cfg.layers} min={1} max={16} int onChange={(layers) => patch({ layers })} hint="With each layer, information travels one link further." />
          <Slider label="Hidden units" value={cfg.hidden} min={2} max={32} int onChange={(hidden) => patch({ hidden })} />
          <Check label="Skip connections" checked={cfg.skip} onChange={(skip) => patch({ skip })} />
          {snap && <p className="small muted">{int(snap.fixed.params)} parameters. The network without edges has exactly as many.</p>}
        </Group>
        <Group title="Training">
          <Slider label="Learning rate" value={cfg.lr} min={0.0005} max={0.2} log onChange={(lr) => patch({ lr })} />
          <Slider label="Steps" value={cfg.steps} min={20} max={1000} log int onChange={(steps) => patch({ steps })} />
          <Level from="advanced"><Slider label="Weight decay" value={cfg.weightDecay} min={0} max={0.1} step={0.005} onChange={(weightDecay) => patch({ weightDecay })} /></Level>
          <Slider label="Seed" value={cfg.seed} min={0} max={999} int onChange={(seed) => patch({ seed })} hint="Also decides which nodes come with a label." />
        </Group>
      </>}
    >
      <RunBar
        running={loop.running} onToggle={loop.toggle} onStep={() => loop.step(1)} onReset={loop.reset} busy={loop.busy} stepLabel="Take one training step" engine="NeuralLab engine, 64-bit floats"
        stats={snap ? [
          { label: 'Step', value: int(snap.step), sub: `of ${int(snap.total)}` }, { label: 'Loss on labelled nodes', value: fmt(snap.loss) }, { label: 'Graph network, unlabelled nodes right', value: pct(snap.accuracy.gcn) },
        ] : undefined}
      />
      {loop.error && <Note kind="bad">{loop.error}</Note>}
      {snap && <>
        <Panel w={7} title={cfg.graph === 'karate' ? 'Who sided with whom' : 'The graph'} note="Choose a node to see how its prediction is put together.">
          <div className="row" style={{ marginBottom: 8 }}>
            <Segmented<Who> label="Colour the nodes by" value={who} onChange={setWho} options={[{ value: 'gcn', label: 'Graph network' }, { value: 'mlp', label: 'Ignoring edges' }, { value: 'spread', label: 'Label spreading' }, { value: 'truth', label: 'Truth' }]} />
          </div>
          <Network snap={snap} who={who} node={at} pick={setNode} />
          <ul className="legend" style={{ marginTop: 6 }}>
            {snap.fixed.classes.map((k, i) => <li key={k}><Key shape="box" color={c.cat[i]} />{k}</li>)}
            <li><svg width="16" height="16" aria-hidden="true"><circle cx="8" cy="8" r="6.2" fill="none" stroke={c.ink} strokeWidth="2.4" /></svg>Label given</li>
            {who !== 'truth' && <li><svg width="14" height="14" aria-hidden="true"><path d="M3 3l8 8M11 3l-8 8" stroke={c.ink} strokeWidth="2" /></svg>Wrong</li>}
          </ul>
        </Panel>
        <Panel w={5} title="Do the edges help?" note={`Share of the ${rest} unlabelled nodes put in the right group.`}>
          <Bars max={1} format={(v) => pct(v)} labelWidth="9.5rem" items={[
            { key: 'g', label: 'Graph network', value: snap.accuracy.gcn, color: c.ink }, { key: 'm', label: 'Same network, edges ignored', value: snap.accuracy.mlp, color: c.cat[4] },
            { key: 'p', label: 'Label spreading, no learning', value: snap.fixed.propagation.accuracy, color: c.ink3 },
          ]} />
          <p className="small muted" style={{ margin: '10px 0' }}>
            {cfg.graph === 'karate' ? 'Without edges, a member is only a name. Nothing learned about one member carries over to another, so the edge-blind network can only guess.' : 'The edge-blind network sees each node’s own noisy measurements. The graph network averages them over neighbours, which cancels noise.'} Label spreading fixes the known labels and lets every other node take the average of its neighbours until nothing changes.
          </p>
          <LineChart series={[{ name: 'Graph network', x: snap.history.step, y: snap.history.gcn, color: c.ink }, { name: 'Edges ignored', x: snap.history.step, y: snap.history.mlp, color: c.cat[4] }]} xLabel="Step" yLabel="Unlabelled nodes right" yDomain={[0, 1.02]} format={pct} height={180} refs={[{ axis: 'y', at: snap.fixed.propagation.accuracy, label: `label spreading ${pct(snap.fixed.propagation.accuracy, 0)}` }]} />
        </Panel>
        <Aggregation snap={snap} cfg={cfg} node={at} pick={setNode} />
        <Smoothing snap={snap} cfg={cfg} call={loop.call} />
      </>}
    </Lab>
  );
}

function Network({ snap, who, node, pick }: { snap: Snap; who: Who; node: number; pick(i: number): void }) {
  const c = useColors();
  const f = snap.fixed;
  const K = f.classes.length;
  const W = 640;
  const H = 440;
  const pos = useMemo(() => {
    let a = Infinity, b = -Infinity, d = Infinity, e = -Infinity;
    for (let i = 0; i < f.n; i++) { a = Math.min(a, f.xy[2 * i]); b = Math.max(b, f.xy[2 * i]); d = Math.min(d, f.xy[2 * i + 1]); e = Math.max(e, f.xy[2 * i + 1]); }
    // Turn the picture so its longer side runs across the page.
    const tall = e - d > b - a;
    const [x0, x1, y0, y1] = tall ? [d, e, a, b] : [a, b, d, e];
    const s = Math.min((W - 44) / (x1 - x0), (H - 44) / (y1 - y0));
    return Array.from({ length: f.n }, (_, i) => {
      const [x, y] = tall ? [f.xy[2 * i + 1], f.xy[2 * i]] : [f.xy[2 * i], f.xy[2 * i + 1]];
      return [W / 2 + (x - (x0 + x1) / 2) * s, H / 2 + (y - (y0 + y1) / 2) * s];
    });
  }, [f]);
  const share = who === 'gcn' ? snap.probs : who === 'mlp' ? snap.mlpProbs : who === 'spread' ? f.propagation.shares : null;
  const guess = (i: number) => {
    if (!share) return { k: f.labels[i], p: 1 };
    let k = 0;
    for (let j = 1; j < K; j++) if (share[i * K + j] > share[i * K + k]) k = j;
    return { k, p: share[i * K + k] };
  };
  const near = new Set(f.edges.flatMap(([i, j]) => (i === node ? [j] : j === node ? [i] : [])));
  const r = f.n > 60 ? 8.5 : 12.5;
  const key = (e: KeyboardEvent, i: number) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(i); return; }
    const d = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
    if (!d) return;
    e.preventDefault();
    const n = (i + d + f.n) % f.n;
    pick(n);
    (e.currentTarget.parentElement?.querySelector(`[data-node="${n}"]`) as SVGElement | null)?.focus();
  };
  return (
    <svg className="sq-graph" viewBox={`0 0 ${W} ${H}`} role="group" aria-label={`Graph with ${f.n} nodes and ${f.edges.length} links. Use the arrow keys to move between nodes.`}>
      {f.edges.map(([i, j]) => {
        const on = i === node || j === node;
        return <line key={`${i}-${j}`} x1={pos[i][0]} y1={pos[i][1]} x2={pos[j][0]} y2={pos[j][1]} stroke={on ? c.ink : c.lineStrong} strokeWidth={on ? 1.8 : 1} opacity={on ? 0.9 : 0.55} />;
      })}
      {pos.map(([x, y], i) => {
        const g = guess(i);
        const fill = c.cat[g.k];
        // Certainty shows as size of the coloured disc, from chance level to sure.
        const sure = Math.max(0.35, Math.min(1, (g.p - 1 / K) / (1 - 1 / K)));
        const wrong = !!share && g.k !== f.labels[i];
        return (
          <g key={i} className="sq-node" data-node={i} transform={`translate(${x},${y})`} role="button" tabIndex={i === node ? 0 : -1} aria-pressed={i === node} onClick={() => pick(i)} onKeyDown={(e) => key(e, i)}
            aria-label={`Node ${i + 1}, ${f.classes[g.k]}${share ? `, ${pct(g.p, 0)} sure${wrong ? ', wrong' : ''}` : ''}${f.mask[i] ? ', label given' : ''}`}>
            <title>{`Node ${i + 1}: ${f.classes[g.k]}${share ? ` with ${pct(g.p, 0)}` : ''}${wrong ? `, truly ${f.classes[f.labels[i]]}` : ''}`}</title>
            <circle className="halo" r={r + 4.5} fill="none" stroke={i === node ? c.ink : near.has(i) ? c.ink3 : 'none'} strokeWidth={i === node ? 2 : 1.2} strokeDasharray={i === node ? undefined : '3 3'} />
            <circle r={r} fill={c.panel} stroke={f.mask[i] ? c.ink : fill} strokeWidth={f.mask[i] ? 2.6 : 1.4} />
            <circle r={(r - 1.6) * Math.sqrt(sure)} fill={fill} />
            {wrong && <path d={`M${-r * 0.45} ${-r * 0.45}L${r * 0.45} ${r * 0.45}M${r * 0.45} ${-r * 0.45}L${-r * 0.45} ${r * 0.45}`} stroke={textOn(fill)} strokeWidth="2.2" />}
          </g>
        );
      })}
    </svg>
  );
}

/** The last layer, written out: weight times message for every neighbour, then the sum. */
function Aggregation({ snap, cfg, node, pick }: { snap: Snap; cfg: GraphConfig; node: number; pick(i: number): void }) {
  const c = useColors();
  const f = snap.fixed;
  const K = f.classes.length;
  const top = snap.layers[snap.layers.length - 1];
  const near = f.edges.flatMap(([i, j]) => (i === node ? [j] : j === node ? [i] : [])).sort((a, b) => a - b);
  const degree = useMemo(() => { const d = new Array<number>(f.n).fill(1); for (const [i, j] of f.edges) { d[i]++; d[j]++; } return d; }, [f]);
  const rows = [node, ...near];
  const w = (j: number) => f.adjacency[node * f.n + j];
  const part = (j: number, k: number) => w(j) * top.messages[j * K + k];
  const max = Math.max(1e-9, ...rows.flatMap((j) => Array.from({ length: K }, (_, k) => Math.abs(part(j, k)))));
  const short = (k: number) => (cfg.graph === 'karate' ? ['Instructor', 'President'][k] : f.classes[k]);
  let best = 0;
  for (let k = 1; k < K; k++) if (snap.probs[node * K + k] > snap.probs[node * K + best]) best = k;
  return (
    <Panel w={7} title={`How node ${node + 1} gets its answer`} note="The last layer, written out with the current weights. Every row is one node that sends a message.">
      <div className="scroll-x"><table className="data">
        <thead>
          <tr><th rowSpan={2}>From</th><th rowSpan={2} className="n">Links + 1</th><th rowSpan={2} className="n">Weight</th><th colSpan={K} style={{ textAlign: 'center' }}>Weight × message in favour of</th></tr>
          <tr>{f.classes.map((k, i) => <th key={k} className="n">{short(i)}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((j) => (
            <tr key={j}>
              <td>{j === node ? `Node ${j + 1} itself` : <Button size="sm" variant="quiet" onClick={() => pick(j)}>Node {j + 1}</Button>}</td><td className="n">{degree[j]}</td><td className="n">{fmt(w(j), 3)}</td>
              {f.classes.map((_, k) => { const v = part(j, k); const bg = divergingCss(c, v / max); return <td key={k} className="n" style={{ background: bg, color: textOn(bg) }}>{fmt(v, 3)}</td>; })}
            </tr>
          ))}
          <tr><td colSpan={3}>Learned offset</td>{f.classes.map((_, k) => <td key={k} className="n">{fmt(top.bias[k], 3)}</td>)}</tr>
          <tr><td colSpan={3}><b>Sum</b></td>{f.classes.map((_, k) => <td key={k} className="n"><b>{fmt(top.out[node * K + k], 3)}</b></td>)}</tr>
          <tr><td colSpan={3}><b>Probability after softmax</b></td>{f.classes.map((_, k) => <td key={k} className="n"><b>{pct(snap.probs[node * K + k])}</b></td>)}</tr>
        </tbody>
      </table></div>
      <div className="row between small muted" style={{ marginTop: 8 }}>
        <span>{near.length ? `The weight of node ${near[0] + 1} is 1 ÷ √(${degree[node]} × ${degree[near[0]]}) = ${fmt(w(near[0]), 3)}. Well-connected senders count for less.` : 'This node has no links, so it hears only itself.'}</span><ScaleKey lo="against" hi="for" />
      </div>
      <p className="small muted" style={{ marginTop: 6 }}>
        {cfg.layers === 1 ? 'With one layer, a message depends only on the sender itself.' : `Each message already contains what the sender gathered in ${cfg.layers - 1 === 1 ? 'the layer' : `the ${cfg.layers - 1} layers`} before, so this node hears from nodes up to ${cfg.layers} links away.`} The prediction is {f.classes[best]}, and that is {best === f.labels[node] ? 'right' : 'wrong'}.
      </p>
    </Panel>
  );
}

function Smoothing({ snap, cfg, call }: { snap: Snap; cfg: GraphConfig; call<T>(name: string, args?: unknown[]): Promise<T> }) {
  const c = useColors();
  const [rows, setRows] = useState<DepthResult[]>([]);
  const [busy, setBusy] = useState(false);
  const key = JSON.stringify({ ...cfg, layers: 0 });
  const [made, setMade] = useState(key);
  useEffect(() => { if (made !== key) { setRows([]); setMade(key); } }, [key, made]);
  const run = async () => {
    setBusy(true);
    setRows([]);
    try {
      const out: DepthResult[] = [];
      for (const d of DEPTHS) { out.push(await call<DepthResult>('depth', [d, 3])); setRows([...out]); }
    } catch { /* the graph was replaced while measuring */ } finally { setBusy(false); }
  };
  const s = snap.fixed.smoothing;
  const best = rows.length ? rows.reduce((a, b) => (mean(b.test) > mean(a.test) ? b : a)) : null;
  const deep = rows[rows.length - 1];
  const drop = best && deep ? mean(best.test) - mean(deep.test) : 0;
  return (
    <Panel w={5} title="Too much averaging" note="Averaging over neighbours again and again, with no learned weights at all, makes all nodes that are linked, directly or through others, look alike.">
      <LineChart series={[{ name: 'Average difference between two nodes', x: s.map((_, i) => i), y: s, color: c.ink }]} xLabel="Rounds of averaging" yLabel="1 − cosine similarity" height={170} yDomain={[0, Math.max(...s) * 1.05]} />
      <div className="row between" style={{ margin: '14px 0 6px' }}><h3>Does depth hurt a trained network?</h3><Button size="sm" disabled={busy} onClick={run}>{busy ? 'Training' : 'Train eight depths'}</Button></div>
      {rows.length ? <>
        <LineChart series={[{ name: 'Labelled nodes', x: rows.map((r) => r.depth), y: rows.map((r) => mean(r.train)), color: c.ink, points: true }, { name: 'Unlabelled nodes', x: rows.map((r) => r.depth), y: rows.map((r) => mean(r.test)), color: c.cat[2], points: true }]} xLabel="Layers" yLabel="Nodes right" format={pct} yDomain={[0, 1.02]} xDomain={[1, 16]} height={190} />
        {!busy && best && deep && <p className="small muted" style={{ marginTop: 6 }}>
          Average of three seeds, {cfg.steps} steps each. On these unlabelled nodes, best at {best.depth === 1 ? 'one layer' : `${best.depth} layers`} with {pct(mean(best.test))}; {deep.depth} layers reach {pct(mean(deep.test))}.
          {drop > 0.08 ? (cfg.skip ? ' Even skip connections do not save the deepest network here.' : mean(deep.train) < 0.95 ? ' The deepest network cannot even fit the labelled nodes. Turn on skip connections and measure again.' : ' Turn on skip connections and measure again.') : ' On this graph, training makes up for the averaging.'}
        </p>}
      </> : <p className="small muted">Trains fresh networks with 1 to 16 layers, three seeds each. It takes a few seconds.</p>}
    </Panel>
  );
}
