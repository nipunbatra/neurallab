import { useEffect, useMemo, useRef, useState } from 'react';
import { OPS, ParseError, backward, finiteDifference, forward, layout, parse, type BackStep, type Graph, type Node } from '../../autodiff/scalar';
import { LineChart } from '../../ui/charts';
import { Button, Check, Group, Lab, Level, Note, Panel, Slider, Tabs, useWidth } from '../../ui/controls';
import { fmt, plural } from '../../ui/format';
import { Tex } from '../../ui/math';
import { useColors } from '../../ui/theme';
import { TensorView } from './TensorView';

interface Preset { name: string; source: string; env: Record<string, number>; train: string[]; about: string }
const PRESETS: Preset[] = [
  { name: 'One neuron', source: 'z = w*x + b\na = tanh(z)\nL = (a - y)^2', env: { w: 0.8, x: 1.5, b: -0.3, y: -0.5 }, train: ['w', 'b'], about: 'A single tanh unit with squared error. This is the smallest piece of a network that learns.' },
  { name: 'Logistic loss', source: 'z = w*x + b\np = sigmoid(z)\nL = -(y*log(p) + (1 - y)*log(1 - p))', env: { w: -0.6, x: 1.2, b: 0.4, y: 1 }, train: ['w', 'b'], about: 'Many factors cancel. The gradient reaching z comes out as exactly p − y.' },
  { name: 'A variable used twice', source: 'x*x + sin(x)', env: { x: 1.4 }, train: ['x'], about: 'x feeds three inputs, so three contributions add up in its gradient.' },
  { name: 'Residual link', source: 'h = tanh(w*x)\ny = x + h\nL = y^2', env: { w: 3, x: 1.1 }, train: ['w'], about: 'The addition hands the gradient straight to x, even when tanh is flat.' },
  { name: 'Two-layer network', source: 'h1 = tanh(a*x1 + b*x2)\nh2 = tanh(c*x1 + d*x2)\no = u*h1 + v*h2\nL = (o - y)^2', env: { a: 0.5, x1: 1, b: -0.8, x2: 0.5, c: -0.4, d: 0.9, u: 1.1, v: -0.7, y: 1 }, train: ['a', 'b', 'c', 'd', 'u', 'v'], about: 'Two hidden units share the inputs, so gradients from both arrive at x₁ and x₂.' },
  { name: 'Saturated chain', source: 's1 = sigmoid(w*x)\ns2 = sigmoid(4*s1 + 2)\ns3 = sigmoid(4*s2 + 2)\nL = (s3 - y)^2', env: { w: 1, x: 2, y: 0 }, train: ['w'], about: 'Each sigmoid multiplies the gradient by at most ¼. Watch it vanish on the way back.' },
];

export default function Autodiff() {
  const [view, setView] = useState<'scalar' | 'tensor'>('scalar');
  const tabs = <Tabs<'scalar' | 'tensor'> label="Level" value={view} onChange={setView} options={[{ value: 'scalar', label: 'One number at a time' }, { value: 'tensor', label: 'Whole matrices' }]} />;
  return view === 'scalar' ? <ScalarView tabs={tabs} /> : <TensorView tabs={tabs} />;
}

function ScalarView({ tabs }: { tabs: React.ReactNode }) {
  const c = useColors();
  const [source, setSource] = useState(PRESETS[0].source);
  const [env, setEnv] = useState<Record<string, number>>(PRESETS[0].env);
  const [train, setTrain] = useState<string[]>(PRESETS[0].train);
  const [expand, setExpand] = useState(false);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [lr, setLr] = useState(0.1);
  const [trace, setTrace] = useState<number[]>([]);
  const [h, setH] = useState(1e-5);

  const parsed = useMemo<{ g: Graph | null; error: string | null; at: number }>(() => {
    try { return { g: parse(source, { expand }), error: null, at: 0 }; } catch (e) { return { g: null, error: (e as Error).message, at: e instanceof ParseError ? e.at : 0 }; }
  }, [source, expand]);
  const last = useRef<Graph | null>(null);
  if (parsed.g) last.current = parsed.g;
  const g = parsed.g ?? last.current!;

  const full = useMemo(() => Object.fromEntries(g.vars.map((v) => [v, env[v] ?? 1])), [g, env]);
  const run = useMemo(() => { const value = forward(g, full); const back = backward(g); return { value, back, nodes: g.nodes.map((n) => ({ ...n })) }; }, [g, full]);
  const ops = useMemo(() => g.nodes.filter((n) => n.inputs.length > 0).map((n) => n.id), [g]);
  const total = ops.length + 1 + run.back.length;
  const at = Math.min(step, total);
  useEffect(() => { setStep(0); setPlaying(false); setTrace([]); }, [source, expand]);
  useEffect(() => {
    if (!playing) return;
    if (at >= total) { setPlaying(false); return; }
    const t = setTimeout(() => setStep(at + 1), at < ops.length ? 420 : 950);
    return () => clearTimeout(t);
  }, [playing, at, total]);

  const preset = PRESETS.find((p) => p.source === source);
  const load = (p: Preset) => { setSource(p.source); setEnv(p.env); setTrain(p.train); };
  const update = (times: number) => {
    let e = { ...full };
    const t = [...(trace.length ? trace : [run.value])];
    for (let i = 0; i < times; i++) {
      forward(g, e);
      backward(g);
      const grads = Object.fromEntries(g.nodes.filter((n) => n.op === 'var').map((n) => [n.name, n.grad]));
      e = Object.fromEntries(Object.entries(e).map(([k, v]) => [k, train.includes(k) ? v - lr * grads[k] : v]));
      t.push(forward(g, e));
    }
    setEnv({ ...env, ...e });
    setTrace(t);
    setStep(total);
  };

  return (
    <Lab
      title="Backpropagation"
      lead="Type any formula. It becomes a graph of simple operations, and the chain rule walks that graph backwards one operation at a time."
      controls={<>
        <Group title="Expression">
          <div className="stack tight">
            <label htmlFor="expr" className="small">The last line is the output</label>
            <textarea id="expr" className="text" spellCheck={false} value={source} rows={4} aria-invalid={!!parsed.error} aria-describedby={parsed.error ? 'expr-error' : undefined} onChange={(e) => setSource(e.target.value)} />
            {parsed.error && <div id="expr-error"><Note kind="bad">{parsed.error}</Note></div>}
            <p className="small muted">Use + − * / ^, parentheses, and exp, log, sin, cos, tanh, sigmoid, relu, softplus, sqrt, abs, max, min.</p>
          </div>
          <div className="chips">{PRESETS.map((p) => <button type="button" key={p.name} className="chip" aria-pressed={p === preset} onClick={() => load(p)}>{p.name}</button>)}</div>
          {preset && <p className="small muted">{preset.about}</p>}
          <Check label="Break functions into basic arithmetic" checked={expand} onChange={setExpand} />
        </Group>
        <Group title="Inputs">
          {g.vars.map((v) => (
            <div key={v}>
              <Slider label={pretty(v)} name={v} value={full[v]} min={-4} max={4} step={0.05} onChange={(x) => { setEnv({ ...env, [v]: x }); setTrace([]); }} />
              <Check label="Learnable" checked={train.includes(v)} onChange={(on) => setTrain(on ? [...train, v] : train.filter((q) => q !== v))} />
            </div>
          ))}
          {g.vars.length === 0 && <p className="small muted">This expression has no variables.</p>}
        </Group>
      </>}
    >
      <div>{tabs}</div>
      <Panel title="Computation graph" note={at <= ops.length ? 'Forward: each operation computes its value from its inputs.' : 'Backward: each operation multiplies the gradient it received by its local derivative and passes it on.'}
        actions={<>
          <Button size="sm" onClick={() => { setPlaying(false); setStep(0); }} disabled={at === 0}>Start</Button>
          <Button size="sm" onClick={() => { setPlaying(false); setStep(Math.max(0, at - 1)); }} disabled={at === 0}>Back</Button>
          <Button size="sm" variant="primary" icon={playing ? 'pause' : 'play'} onClick={() => { if (at >= total) setStep(0); setPlaying(!playing); }}>{playing ? 'Pause' : 'Play'}</Button>
          <Button size="sm" onClick={() => { setPlaying(false); setStep(Math.min(total, at + 1)); }} disabled={at >= total}>Next</Button>
          <Button size="sm" onClick={() => { setPlaying(false); setStep(at < ops.length ? ops.length : total); }} disabled={at >= total}>{at < ops.length ? 'Finish forward' : 'Finish backward'}</Button>
        </>}>
        <GraphView g={g} nodes={run.nodes} ops={ops} back={run.back} at={at} output={g.output} />
        <Narration g={g} nodes={run.nodes} ops={ops} back={run.back} at={at} value={run.value} />
        <div className="row small muted" style={{ marginTop: 10 }}>
          <span>{plural(ops.length, 'operation')}, {plural(g.vars.length, 'variable')}</span>
          <ul className="legend"><li><i className="ad-key val" />value</li><li><i className="ad-key grad" />gradient of the output with respect to this node</li></ul>
        </div>
      </Panel>
      <Panel title="Check against finite differences" w={7} note="Nudge one input by h in both directions and measure the slope of the output. No calculus involved, so agreement is real evidence.">
        <GradCheck g={g} env={full} h={h} setH={setH} nodes={run.nodes} />
      </Panel>
      <Panel title="Learn" w={5} note="One update moves every learnable variable against its gradient.">
        <div className="stack">
          <Slider label="Learning rate" value={lr} min={0.001} max={10} log onChange={setLr} />
          <div className="row tight"><Button variant="primary" disabled={!train.some((t) => g.vars.includes(t))} onClick={() => update(1)}>Take one step</Button><Button disabled={!train.some((t) => g.vars.includes(t))} onClick={() => update(20)}>Take 20 steps</Button>{trace.length > 0 && <Button variant="quiet" onClick={() => { setTrace([]); if (preset) setEnv(preset.env); }}>Restore the inputs</Button>}</div>
          {trace.length > 1 ? <LineChart height={160} xLabel="Update" yLabel="Output" title={`Output fell from ${fmt(trace[0])} to ${fmt(trace.at(-1)!)}`.replace(trace.at(-1)! > trace[0] ? 'fell' : '~', trace.at(-1)! > trace[0] ? 'rose' : '~')} series={[{ name: 'Output', color: c.ink, x: trace.map((_, i) => i), y: trace }]} />
            : <Tex block>{`${train.filter((t) => g.vars.includes(t)).slice(0, 2).map((t) => `${texName(t)} \\leftarrow ${texName(t)} - ${+lr.toPrecision(3)} \\cdot ${fmtTex(run.nodes.find((n) => n.name === t && n.op === 'var')?.grad ?? 0)}`).join(',\\quad ') || '\\text{Tick a learnable variable}'}`}</Tex>}
        </div>
      </Panel>
    </Lab>
  );
}

const pretty = (v: string) => v.replace(/(\d+)$/, (d) => [...d].map((q) => '₀₁₂₃₄₅₆₇₈₉'[+q]).join(''));
const texName = (v: string) => (/^[a-zA-Z]$/.test(v) ? v : /^([a-zA-Z])(\d+)$/.test(v) ? v.replace(/^([a-zA-Z])(\d+)$/, '$1_{$2}') : `\\mathrm{${v.replace(/_/g, '\\_')}}`);
const fmtTex = (v: number) => { const s = fmt(v).replace('−', '-'); const m = /^(.*)e(-?\d+)$/.exec(s); return m ? `${m[1]}{\\times}10^{${m[2]}}` : s === '∞' ? '\\infty' : s === '-∞' ? '-\\infty' : s; };
const wrap = (v: number) => (v < 0 ? `(${fmtTex(v)})` : fmtTex(v));

/** The name of a node in formulas: its variable name, its constant, or v with its number. */
const symbol = (n: Node) => (n.op === 'const' ? String(+n.k.toPrecision(4)) : n.name ? texName(n.name) : `v_{${n.id + 1}}`);

const SUP: Record<string, string> = { '-': '⁻', '.': '·', ...Object.fromEntries([...'⁰¹²³⁴⁵⁶⁷⁸⁹'].map((q, i) => [String(i), q])) };
const NW = 84;
const NH = 58;
const GX = 40;
const GY = 16;

function GraphView({ g, nodes, ops, back, at, output }: { g: Graph; nodes: Node[]; ops: number[]; back: BackStep[]; at: number; output: number }) {
  const c = useColors();
  const L = useMemo(() => layout(g), [g]);
  const [ref, W] = useWidth<HTMLDivElement>(800);
  const natural = L.cols * (NW + GX) - GX + 12;
  const gx = Math.min(110, Math.max(GX, natural < W ? (W - 12 - L.cols * NW) / Math.max(1, L.cols - 1) : GX));
  const w = L.cols * (NW + gx) - gx + 12;
  const H = L.rows * (NH + GY) - GY + 12;
  const x = (i: number) => 6 + L.col[i] * (NW + gx);
  const y = (i: number) => 6 + L.row[i] * (NH + GY);
  const fwd = Math.min(at, ops.length);
  const known = new Set([...nodes.filter((n) => !n.inputs.length).map((n) => n.id), ...ops.slice(0, fwd)]);
  const bs = at - ops.length; // 0: not started, 1: seed, k+1: step k done
  const active = at === 0 ? -1 : at <= ops.length ? ops[at - 1] : bs === 1 ? output : back[bs - 2]?.node ?? -1;
  // Gradients exactly as they stand after the steps shown, including partial sums.
  const grad = new Map<number, number>();
  if (bs >= 1) grad.set(output, 1);
  for (let k = 0; k < bs - 1; k++) for (const f of back[k].flows) grad.set(f.to, f.after);
  const flows = bs >= 2 ? back[bs - 2].flows : [];
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = box.current;
    if (!el || active < 0) return;
    const target = x(active) - el.clientWidth / 2 + NW / 2;
    if (x(active) < el.scrollLeft + 20 || x(active) + NW > el.scrollLeft + el.clientWidth - 20) el.scrollTo({ left: target, behavior: 'smooth' });
  }, [active]);
  return (
    <div ref={ref}>
      <div ref={box} className="scroll-x">
        <svg width={w} height={H} className="chart ad-graph" role="img" aria-label={`Computation graph with ${nodes.length} nodes`} style={{ margin: '0 auto' }}>
          {nodes.flatMap((n) => n.inputs.map((i, a) => {
            const x0 = x(i) + NW, y0 = y(i) + NH / 2;
            const x1 = x(n.id), y1 = y(n.id) + NH * (n.inputs.length === 1 ? 0.5 : a === 0 ? 0.3 : 0.7);
            const m = Math.max(18, (x1 - x0) * 0.5);
            const flow = active === n.id ? flows[a] : undefined;
            const on = active === n.id && at <= ops.length;
            const d = `M${x0} ${y0}C${x0 + m} ${y0} ${x1 - m} ${y1} ${x1} ${y1}`;
            return (
              <g key={`${n.id}.${a}`}>
                <path d={d} fill="none" stroke={flow ? c.cat[2] : on ? c.ink : c.lineStrong} strokeWidth={flow || on ? 3 : 1.5} opacity={known.has(n.id) || at === 0 || on ? 1 : 0.5} />
                {flow && <circle r={4.5} fill={c.cat[2]}><animateMotion dur="0.7s" fill="freeze" keyPoints="1;0" keyTimes="0;1" path={d} calcMode="linear" /></circle>}
              </g>
            );
          }))}
          {nodes.map((n) => {
            const leaf = !n.inputs.length;
            const op = n.op === 'const' ? '' : n.op === 'var' ? pretty(n.name) : n.op === 'pow' ? `( )${[...String(+n.k.toPrecision(3))].map((q) => SUP[q] ?? q).join('')}` : OPS[n.op as keyof typeof OPS].symbol;
            const gv = grad.get(n.id);
            return (
              <g key={n.id} transform={`translate(${x(n.id)} ${y(n.id)})`} opacity={known.has(n.id) || active === n.id ? 1 : 0.55}>
                <rect width={NW} height={NH} rx={leaf ? NH / 2.4 : 7} fill={leaf ? c.sunk : c.panel} stroke={active === n.id ? c.ink : c.lineStrong} strokeWidth={active === n.id ? 2.5 : 1.2} />
                {gv !== undefined && <rect x={5} y={NH - 20} width={NW - 10} height={15} rx={4} fill={c.cat[2]} opacity={0.17} />}
                <text x={NW / 2} y={16} textAnchor="middle" style={{ fill: c.ink, fontWeight: 650, fontSize: 13 }}>{n.op === 'const' ? '' : op}{n.name && !leaf ? <tspan style={{ fontWeight: 400, fill: c.ink2 }}>  {pretty(n.name)}</tspan> : ''}</text>
                <text x={NW / 2} y={n.op === 'const' ? 24 : 32} textAnchor="middle" style={{ fill: c.ink, fontSize: 12.5 }}>{known.has(n.id) ? fmt(n.value) : '?'}</text>
                <text x={NW / 2} y={NH - 8.5} textAnchor="middle" style={{ fill: c.ink, fontSize: 11.5 }}>{gv !== undefined ? fmt(gv) : ''}</text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}

function Narration({ g, nodes, ops, back, at, value }: { g: Graph; nodes: Node[]; ops: number[]; back: BackStep[]; at: number; value: number }) {
  const out = nodes[g.output];
  if (at === 0) return <div className="ad-say"><p>Press Play, or step with Next. The output will be <b>{fmt(value, 4)}</b>.</p></div>;
  if (at <= ops.length) {
    const n = nodes[ops[at - 1]];
    const d = OPS[n.op as keyof typeof OPS];
    const a = n.inputs.map((i) => nodes[i]);
    return <div className="ad-say"><p>Forward step {at} of {ops.length}</p><Tex block>{`${symbol(n)} = ${d.tex(a.map(symbol), n.k)} = ${d.tex(a.map((q) => wrap(q.value)), n.k)} = ${fmtTex(n.value)}`}</Tex></div>;
  }
  const k = at - ops.length - 1;
  if (k === 0) return <div className="ad-say"><p>Start of the backward pass. The output changes one-for-one with itself.</p><Tex block>{`\\frac{\\partial ${symbol(out)}}{\\partial ${symbol(out)}} = 1`}</Tex></div>;
  const s = back[k - 1];
  const n = nodes[s.node];
  const d = OPS[n.op as keyof typeof OPS];
  const a = n.inputs.map((i) => nodes[i]);
  const loc = d.dtex(a.map(symbol), symbol(n), n.k);
  const Lx = symbol(out);
  return (
    <div className="ad-say">
      <p>Backward step {k} of {back.length}. Gradient received by <Tex>{symbol(n)}</Tex>: <b>{fmt(s.grad)}</b>, times the local derivative of <b>{d.symbol}</b>.</p>
      {s.flows.map((f, i) => a[i].op !== 'const' && (
        <div key={i}><Tex block>{`\\frac{\\partial ${Lx}}{\\partial ${symbol(a[i])}} ${f.before !== 0 ? '\\mathrel{+}=' : '='} \\frac{\\partial ${Lx}}{\\partial ${symbol(n)}} \\cdot \\underbrace{${loc[i]}}_{\\partial ${symbol(n)}/\\partial ${symbol(a[i])}} = ${wrap(s.grad)} \\cdot ${wrap(f.local)} = ${fmtTex(f.amount)}`}</Tex>{f.before !== 0 && <p className="small" style={{ textAlign: 'center' }}>Added to what had already arrived: {fmt(f.before)} plus {fmt(f.amount)} makes <b>{fmt(f.after)}</b>.</p>}</div>
      ))}
      {s.flows.every((_, i) => a[i].op === 'const') && <p className="small muted">Every input here is a constant, so nothing needs its gradient.</p>}
      {k === back.length && <p className="small muted">Finished. Every variable now holds the full derivative of the output.</p>}
    </div>
  );
}

function GradCheck({ g, env, h, setH, nodes }: { g: Graph; env: Record<string, number>; h: number; setH(v: number): void; nodes: Node[] }) {
  const c = useColors();
  const rows = g.vars.map((v) => {
    const auto = nodes.find((n) => n.op === 'var' && n.name === v)!.grad;
    const fd = finiteDifference(g, env, v, h);
    return { v, auto, fd, err: Math.abs(auto - fd) / Math.max(Math.abs(auto), Math.abs(fd), 1e-12) };
  });
  const curve = useMemo(() => {
    const hs = Array.from({ length: 45 }, (_, i) => 10 ** (-12 + i * 0.25));
    const err = (hh: number) => Math.max(1e-17, ...g.vars.map((v) => { const a = nodes.find((n) => n.op === 'var' && n.name === v)!.grad; const f = finiteDifference(g, env, v, hh); return Math.abs(a - f) / Math.max(Math.abs(a), Math.abs(f), 1e-12); }));
    return { hs, e: hs.map(err) };
  }, [g, env, nodes]);
  return (
    <div className="stack">
      <div className="scroll-x"><table className="data">
        <thead><tr><th>Variable</th><th className="n">Backpropagation</th><th className="n">Finite difference</th><th className="n">Relative error</th><th><span className="sr">Verdict</span></th></tr></thead>
        <tbody>{rows.map((r) => <tr key={r.v}><td>{pretty(r.v)}</td><td className="n">{fmt(r.auto, 6)}</td><td className="n">{fmt(r.fd, 6)}</td><td className="n">{r.err.toExponential(1).replace('-', '−')}</td><td>{r.err < 1e-4 ? 'agrees' : 'differs'}</td></tr>)}</tbody>
      </table></div>
      <Slider label="Step h" value={h} min={1e-12} max={0.1} log onChange={setH} />
      <Level from="advanced">
        <LineChart height={170} logX logY xLabel="Step h" yLabel="Largest error" title="Too large and curvature leaks in. Too small and rounding takes over." series={[{ name: 'Relative error', color: c.cat[2], x: curve.hs, y: curve.e }]} refs={[{ axis: 'x', at: h, label: 'now' }]} onPick={setH} />
      </Level>
    </div>
  );
}
