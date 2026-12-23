import { useState, type CSSProperties, type ReactNode } from 'react';
import { showToken } from '../../seq/tokenizer';
import type { LayerTrace } from '../../seq/trace';
import type { TransformerConfig, TransformerSnap } from '../../seq/transformer-lab';
import { Bars } from '../../ui/charts';
import { Button, Panel, Segmented, Stats, Tabs } from '../../ui/controls';
import { fmt, pct } from '../../ui/format';
import { Tex } from '../../ui/math';
import { Heatmap, ScaleKey } from '../../ui/plots';
import { sequentialCss, textOn, useColors } from '../../ui/theme';
import type { ProbeState } from './index';

type Stage = 'tokens' | 'attention' | 'vectors' | 'residual' | 'ff' | 'next';
const STAGES: { value: Stage; label: string }[] = [
  { value: 'tokens', label: 'Tokens and positions' }, { value: 'attention', label: 'Attention' }, { value: 'vectors', label: 'Queries, keys, values' },
  { value: 'residual', label: 'Residual stream' }, { value: 'ff', label: 'Feed-forward' }, { value: 'next', label: 'Next token' },
];

export interface View {
  snap: TransformerSnap;
  cfg: TransformerConfig;
  pos: number;
  layer: number;
  head: number;
}

const norm = (v: ArrayLike<number>, at: number, n: number) => {
  let s = 0;
  for (let i = 0; i < n; i++) s += v[at + i] ** 2;
  return Math.sqrt(s);
};

export function Inspector({ snap, cfg, probe, setProbe, pos: chosen, setPos }: {
  snap: TransformerSnap; cfg: TransformerConfig; probe: ProbeState; setProbe(p: Partial<ProbeState>): void; pos: number | null; setPos(p: number | null): void;
}) {
  const t = snap.trace;
  const c = useColors();
  const [stage, setStage] = useState<Stage>('attention');
  const [at, setAt] = useState<[number, number]>([0, 0]);
  const [draft, setDraft] = useState<string | null>(null);
  const pos = Math.min(chosen ?? t.T - 1, t.T - 1);
  const layer = Math.min(at[0], t.layers.length - 1);
  const head = Math.min(at[1], t.H - 1);
  const view: View = { snap, cfg, pos, layer, head };
  const name = (i: number) => showToken(snap.vocab[t.tokens[i]]);
  const text = draft ?? probe.prompt ?? snap.prompt;
  const submit = () => { setProbe({ prompt: text, edited: null, zero: null }); setDraft(null); setPos(null); };
  return (
    <Panel title="Inside one prediction" note="Every number here is read from the network above, with its current weights. It updates while training runs.">
      <form className="row" onSubmit={(e) => { e.preventDefault(); submit(); }} style={{ marginBottom: 10 }}>
        <div className="grow"><input className="text" aria-label="Prompt" value={text} onChange={(e) => setDraft(e.target.value)} /></div>
        <Button type="submit" disabled={draft === null}>Read this prompt</Button>
      </form>
      {snap.skipped > 0 && <p className="small muted" style={{ marginBottom: 8 }}>{snap.skipped === 1 ? 'One character was' : `${snap.skipped} characters were`} skipped because the training text never uses {snap.skipped === 1 ? 'it' : 'them'}.</p>}
      <div className="tf-strip" role="group" aria-label="Tokens of the prompt; choose one to follow">
        {t.tokens.map((id, i) => {
          const p = i === 0 ? null : t.probs[(i - 1) * t.V + id];
          const bg = p === null ? c.sunk : sequentialCss(c, p * 0.85);
          return (
            <button
              key={i} type="button" className={`tf-tok ${probe.edited && probe.edited[i] !== snap.trace.tokens[i] ? 'edited' : ''}`} aria-pressed={i === pos} onClick={() => setPos(i)}
              style={{ background: bg, color: p === null ? c.ink : textOn(bg) }} title={`Token ${i + 1}, id ${id}${p === null ? '' : `, expected with probability ${pct(p)}`}`}
            >{showToken(snap.vocab[id])}</button>
          );
        })}
      </div>
      <div className="row between small muted" style={{ margin: '8px 0 12px' }}>
        <span>Following token {pos + 1}, “{name(pos)}”. Choose another to follow it instead.</span>
        <ScaleKey kind="sequential" label="How strongly the model expected each token" lo="0%" hi="100%" />
      </div>
      <Tabs label="Part of the computation" value={stage} onChange={setStage} options={STAGES} />
      {(stage === 'attention' || stage === 'vectors' || stage === 'ff' || stage === 'residual') && (
        <div className="row" style={{ marginBottom: 12 }}>
          {t.layers.length > 1 && stage !== 'residual' && <Segmented label="Block" value={layer} onChange={(l) => setAt([l, head])} options={t.layers.map((_, i) => ({ value: i, label: `Block ${i + 1}` }))} />}
          {t.H > 1 && (stage === 'attention' || stage === 'vectors') && <Segmented label="Head" value={head} onChange={(h) => setAt([layer, h])} options={Array.from({ length: t.H }, (_, i) => ({ value: i, label: `Head ${i + 1}` }))} />}
        </div>
      )}
      {stage === 'tokens' && <TokensStage {...view} name={name} setPos={setPos} />}
      {stage === 'attention' && <AttentionStage {...view} name={name} probe={probe} setAt={setAt} setPos={setPos} />}
      {stage === 'vectors' && <VectorsStage {...view} name={name} setPos={setPos} />}
      {stage === 'residual' && <ResidualStage {...view} name={name} setPos={setPos} />}
      {stage === 'ff' && <FeedForwardStage {...view} name={name} setPos={setPos} />}
      {stage === 'next' && <NextStage {...view} name={name} />}
    </Panel>
  );
}

interface StageProps extends View { name(i: number): string; setPos(p: number): void }

function Matrix({ title, data, cols, T, name, pos, setPos, kind = 'diverging', max, colName, children }: {
  title: string; data: ArrayLike<number>; cols: number; T: number; name(i: number): string; pos: number; setPos(p: number): void; kind?: 'diverging' | 'sequential'; max?: number; colName?(j: number): string; children?: ReactNode;
}) {
  return (
    <div>
      <h3 style={{ marginBottom: 4 }}>{title}</h3>
      <Heatmap data={data} rows={T} cols={cols} kind={kind} max={max} label={title} rowLabels rowName={name} colName={colName ?? ((j) => `dimension ${j + 1}`)} maxCell={T > 24 ? 11 : 15} onPick={(r) => setPos(r)} />
      <PositionMark pos={pos} name={name} />
      {children}
    </div>
  );
}
const PositionMark = ({ pos, name }: { pos: number; name(i: number): string }) => <p className="small muted" style={{ marginTop: 3 }}>One row per token. You are following row {pos + 1}, “{name(pos)}”.</p>;

function TokensStage({ snap, cfg, pos, name, setPos }: StageProps) {
  const t = snap.trace;
  return (
    <div className="stack">
      <p className="prose">
        The model only sees integers. “{name(pos)}” is entry {t.tokens[pos]} of a vocabulary with {snap.vocab.length} entries, so it picks up row {t.tokens[pos]} of the embedding table: {t.D} learned numbers.
        {cfg.positions === 'none' ? ' This model adds no position information, so attention by itself cannot tell what order the tokens came in, apart from the causal mask.' : ` A second vector of the same width says where the token stands, and the two are added.`}
      </p>
      <div className="tf-grid tf-3">
        <Matrix title="Token embedding" data={t.embedding} cols={t.D} T={t.T} name={name} pos={pos} setPos={setPos} />
        {t.positions && <Matrix title={cfg.positions === 'learned' ? 'Learned position vectors' : 'Sine and cosine positions'} data={t.positions} cols={t.D} T={t.T} name={(i) => String(i + 1)} pos={pos} setPos={setPos} />}
        <Matrix title={t.positions ? 'Their sum enters block 1' : 'This enters block 1'} data={t.start} cols={t.D} T={t.T} name={name} pos={pos} setPos={setPos} />
      </div>
      <ScaleKey lo="negative" hi="positive" />
    </div>
  );
}

/** Where a head looks on average, measured on the visible prompt. */
function habit(attn: Float32Array, h: number, T: number): string {
  const by = new Float64Array(T);
  let self = 0;
  let first = 0;
  let n = 0;
  for (let i = 1; i < T; i++) {
    n++;
    for (let j = 0; j <= i; j++) by[i - j] += attn[(h * T + i) * T + j];
    self += attn[(h * T + i) * T + i];
    first += attn[(h * T + i) * T];
  }
  if (!n) return '';
  let best = 0;
  for (let d = 1; d < Math.min(T, 12); d++) if (by[d] / Math.max(1, T - d) > by[best] / Math.max(1, T - best)) best = d;
  const share = by[best] / Math.max(1, T - Math.max(best, 1));
  if (first / n > 0.5) return `first token ${pct(first / n, 0)}`;
  if (share < 0.22) return 'spread out';
  return best === 0 ? `itself ${pct(self / n, 0)}` : `${best} back ${pct(share, 0)}`;
}

function AttentionStage({ snap, cfg, pos, layer, head, name, probe, setAt, setPos }: StageProps & { probe: ProbeState; setAt(a: [number, number]): void }) {
  const t = snap.trace;
  const [src, setSrc] = useState<number | null>(null);
  const L = t.layers[layer];
  const T = t.T;
  const A = L.attn.subarray(head * T * T, (head + 1) * T * T);
  let best = 0;
  for (let j = 1; j < T; j++) if (A[pos * T + j] > A[pos * T + best]) best = j;
  const j = Math.min(src ?? best, T - 1);
  return (
    <div className="stack">
      <div className="tf-heads" style={{ '--n': t.H } as CSSProperties}>
        {t.layers.flatMap((l, a) => Array.from({ length: t.H }, (_, h) => (
          <button key={`${a}:${h}`} type="button" className={`tf-head ${probe.heads.includes(`${a}:${h}`) ? 'off' : ''}`} aria-pressed={a === layer && h === head} onClick={() => setAt([a, h])}>
            <Heatmap data={l.attn.subarray(h * T * T, (h + 1) * T * T)} rows={T} cols={T} kind="sequential" max={1} label={`Attention of block ${a + 1}, head ${h + 1}`} minCell={1} />
            <span className="small" style={{ display: 'block', marginTop: 4, lineHeight: 1.3 }}>Block {a + 1}, head {h + 1}<br /><span className="muted">{probe.heads.includes(`${a}:${h}`) ? 'silenced' : habit(l.attn, h, T)}</span></span>
          </button>
        )))}
      </div>
      <div className="tf-grid tf-2">
        <div>
          <h3 style={{ marginBottom: 4 }}>Block {layer + 1}, head {head + 1}</h3>
          <Heatmap
            data={A} rows={T} cols={T} kind="sequential" max={1} label={`Attention weights of block ${layer + 1}, head ${head + 1}`} rowLabels colLabels rowName={name} colName={name} maxCell={T > 24 ? 13 : 26} format={(v) => pct(v)}
            selected={[pos, j]} onPick={(r, q) => { setPos(r); setSrc(q); }} maxWidth={620}
          />
          <p className="small muted" style={{ marginTop: 6 }}>Each row is one token deciding where to look, and adds up to 100%. {cfg.causal ? 'The empty triangle is the causal mask: later tokens are hidden.' : 'Without a causal mask, tokens can also look ahead.'} Choose a cell to see how its value is computed.</p>
          <ScaleKey kind="sequential" lo="0%" hi="100%" />
        </div>
        <CellMath snap={snap} L={L} head={head} i={pos} j={j} name={name} causal={cfg.causal} />
      </div>
    </div>
  );
}

function CellMath({ snap, L, head, i, j, name, causal }: { snap: TransformerSnap; L: LayerTrace; head: number; i: number; j: number; name(i: number): string; causal: boolean }) {
  const t = snap.trace;
  const { T, dk } = t;
  const q = L.q.subarray((head * T + i) * dk, (head * T + i + 1) * dk);
  const k = L.k.subarray((head * T + j) * dk, (head * T + j + 1) * dk);
  const products = Float32Array.from(q, (v, d) => v * k[d]);
  const dot = products.reduce((a, b) => a + b, 0);
  const scores = L.scores.subarray((head * T + i) * T, (head * T + i + 1) * T);
  const visible = causal ? i + 1 : T;
  let z = 0;
  for (let m = 0; m < visible; m++) z += Math.exp(scores[m]);
  const masked = causal && j > i;
  const weight = L.attn[(head * T + i) * T + j];
  const m = Math.max(...Array.from(q, Math.abs), ...Array.from(k, Math.abs), 1e-6);
  const col = (d: number) => `dimension ${d + 1}`;
  const num = (v: number) => (Math.abs(v) >= 1e4 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(1).replace(/e\+?(-?)0*(\d+)/, '\\times 10^{$1$2}') : v.toFixed(3));
  return (
    <div className="stack tight">
      <h3>How much “{name(i)}” (token {i + 1}) looks at “{name(j)}” (token {j + 1})</h3>
      <p className="small muted">1. Multiply the query of “{name(i)}” with the key of “{name(j)}”, one dimension at a time, and add up.</p>
      <Heatmap data={Float32Array.from([...q, ...k])} rows={2} cols={dk} max={m} label="Query and key" rowLabels rowName={(r) => ['query', 'key'][r]} colName={col} maxCell={26} />
      <Heatmap data={products} rows={1} cols={dk} label="Products of query and key" rowLabels rowName={() => 'product'} colName={col} maxCell={26} />
      <Tex block>{`q_{${i + 1}} \\cdot k_{${j + 1}} = ${num(dot)}`}</Tex>
      <p className="small muted">2. Divide by the square root of the head's {dk} dimensions, so the scores keep a similar size whatever the width.</p>
      <Tex block>{`s = \\frac{${num(dot)}}{\\sqrt{${dk}}} = ${num(scores[j])}`}</Tex>
      {masked ? (
        <p className="small">3. Token {j + 1} comes after token {i + 1}, so the causal mask replaces this score with minus infinity. The weight is <b>0</b>.</p>
      ) : <>
        <p className="small muted">3. Exponentiate, then divide by the sum over the {visible} visible tokens.</p>
        <Tex block>{`\\frac{e^{${num(scores[j])}}}{${num(z)}} = ${num(weight)}`}</Tex>
      </>}
    </div>
  );
}

function VectorsStage({ snap, cfg, pos, layer, head, name, setPos }: StageProps) {
  const t = snap.trace;
  const c = useColors();
  const { T, dk } = t;
  const L = t.layers[layer];
  const at = (v: Float32Array) => v.subarray(head * T * dk, (head + 1) * T * dk);
  const scores = L.scores.subarray((head * T + pos) * T, (head * T + pos + 1) * T);
  const attn = L.attn.subarray((head * T + pos) * T, (head * T + pos + 1) * T);
  const out = L.headOut.subarray((head * T + pos) * dk, (head * T + pos + 1) * dk);
  const visible = cfg.causal ? pos + 1 : T;
  const rows = Array.from({ length: visible }, (_, j) => j).sort((a, b) => attn[b] - attn[a]).slice(0, 10);
  return (
    <div className="stack">
      <p className="prose">Three learned matrices turn the {cfg.normFirst ? 'normalized ' : ''}residual stream into a query (what a token looks for), a key (what it can be found by) and a value (what it hands over). This head uses {dk} of the {t.D} dimensions. The followed token takes a weighted average of all visible values.</p>
      <div className="tf-grid tf-3">
        <Matrix title="Queries" data={at(L.q)} cols={dk} T={T} name={name} pos={pos} setPos={setPos} />
        <Matrix title="Keys" data={at(L.k)} cols={dk} T={T} name={name} pos={pos} setPos={setPos} />
        <Matrix title="Values" data={at(L.v)} cols={dk} T={T} name={name} pos={pos} setPos={setPos} />
      </div>
      <div className="tf-grid tf-2">
        <div>
          <h3 style={{ marginBottom: 6 }}>Where token {pos + 1}, “{name(pos)}”, takes its information from</h3>
          <Bars items={rows.map((j) => ({ key: String(j), label: <>“{name(j)}” <span className="small muted">token {j + 1}, score {fmt(scores[j], 2)}</span></>, value: attn[j], color: c.cat[0] }))} max={1} format={(v) => pct(v)} labelWidth="11rem" />
          {visible > 10 && <p className="small muted" style={{ marginTop: 6 }}>The ten largest of {visible} weights.</p>}
        </div>
        <div className="stack tight">
          <h3>What this head writes</h3>
          <Heatmap data={out} rows={1} cols={dk} label="Head output" colName={(d) => `dimension ${d + 1}`} rowName={() => 'output'} maxCell={26} />
          <p className="small muted">The weighted average of the values, size {fmt(norm(out, 0, dk))}. The {t.H === 1 ? 'output goes' : `outputs of all ${t.H} heads are placed side by side, then go`} through one more learned matrix before joining the residual stream.</p>
          <Tex block>{`\\mathrm{head}_{${head + 1}} = \\mathrm{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{${dk}}}\\right) V`}</Tex>
        </div>
      </div>
    </div>
  );
}

function ResidualStage({ snap, cfg, pos, name, setPos }: StageProps) {
  const t = snap.trace;
  const c = useColors();
  const { T, D, V } = t;
  const items = [
    { key: 'start', label: 'Embedding', value: norm(t.start, pos * D, D), color: c.ink3 },
    ...t.layers.flatMap((l, i) => [
      { key: `a${i}`, label: `Block ${i + 1} attention adds`, value: norm(l.attnOut, pos * D, D), color: c.cat[0] },
      { key: `f${i}`, label: `Block ${i + 1} feed-forward adds`, value: norm(l.ffOut, pos * D, D), color: c.cat[1] },
      { key: `r${i}`, label: `Stream after block ${i + 1}`, value: norm(l.out, pos * D, D), color: c.ink3 },
    ]),
  ];
  const S = t.stages.length;
  const final = Array.from({ length: T }, (_, i) => { let b = 0; for (let k = 1; k < V; k++) if (t.probs[i * V + k] > t.probs[i * V + b]) b = k; return b; });
  const grid = Float32Array.from({ length: S * T }, (_, q) => t.lens[(Math.floor(q / T) * T + (q % T)) * V + final[q % T]]);
  const top = (s: number) => Array.from({ length: V }, (_, k) => k).sort((a, b) => t.lens[(s * T + pos) * V + b] - t.lens[(s * T + pos) * V + a]).slice(0, 5);
  const stat = (x: Float32Array) => {
    const v = x.subarray(pos * D, (pos + 1) * D);
    const m = v.reduce((a, b) => a + b, 0) / D;
    return { m, sd: Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / D) };
  };
  return (
    <div className="stack">
      <p className="prose">Each token owns one vector that runs from the embedding to the output. Attention and the feed-forward layer never replace it; they add to it{cfg.normFirst ? '' : ', and here a layer norm follows each addition'}. That is why it is called a residual stream.</p>
      <div className="tf-grid tf-2">
        <div><h3 style={{ marginBottom: 6 }}>Size of each vector for token {pos + 1}, “{name(pos)}”</h3><Bars items={items} labelWidth="12rem" /></div>
        <div>
          <h3 style={{ marginBottom: 6 }}>What the output layer would say if the network stopped early</h3>
          <div className="scroll-x"><table className="data"><thead><tr><th>After</th><th>Five likeliest next tokens</th></tr></thead><tbody>
            {t.stages.map((s, i) => <tr key={s}><td>{s}</td><td>{top(i).map((k) => <span key={k} style={{ marginRight: 12, whiteSpace: 'nowrap' }}><b>{showToken(snap.vocab[k])}</b> <span className="small muted">{pct(t.lens[(i * T + pos) * V + k], 0)}</span></span>)}</td></tr>)}
          </tbody></table></div>
        </div>
      </div>
      <div>
        <h3 style={{ marginBottom: 4 }}>When each prediction forms</h3>
        <Heatmap data={grid} rows={S} cols={T} kind="sequential" max={1} label="Probability of the final answer at each stage" colLabels rowLabels={false} rowName={(r) => `After ${t.stages[r].toLowerCase()}`} colName={name} maxCell={26} format={(v) => pct(v)} onPick={(_, q) => setPos(q)} />
        <p className="small muted" style={{ marginTop: 6 }}>Top row: straight after the embedding. Bottom row: the finished network. Shade shows the probability that stage gives to the token the finished network ranks first.</p>
      </div>
      <div>
        <h3 style={{ marginBottom: 4 }}>What layer norm does to this token</h3>
        <div className="scroll-x"><table className="data">
          <thead><tr><th>Where</th><th className="n">Mean before</th><th className="n">Spread before</th><th className="n">Mean after</th><th className="n">Spread after</th></tr></thead>
          <tbody>{t.layers.flatMap((l, i) => {
            const pairs: [string, Float32Array, Float32Array][] = cfg.normFirst
              ? [[`Block ${i + 1}, entering attention`, l.input, l.attnIn], [`Block ${i + 1}, entering feed-forward`, l.mid, l.ffIn]]
              : [[`Block ${i + 1}, after attention`, sum(l.input, l.attnOut), l.mid], [`Block ${i + 1}, after feed-forward`, sum(l.mid, l.ffOut), l.out]];
            return pairs.map(([label, a, b]) => { const p = stat(a), q = stat(b); return <tr key={label}><td>{label}</td><td className="n">{fmt(p.m)}</td><td className="n">{fmt(p.sd)}</td><td className="n">{fmt(q.m)}</td><td className="n">{fmt(q.sd)}</td></tr>; });
          })}</tbody>
        </table></div>
        <p className="small muted" style={{ marginTop: 6 }}>Layer norm sets the mean to 0 and the spread to 1, then applies a learned scale and shift per dimension, so the values after it are near, not exactly at, 0 and 1.</p>
      </div>
    </div>
  );
}
const sum = (a: Float32Array, b: Float32Array) => a.map((v, i) => v + b[i]);

function FeedForwardStage({ snap, cfg, pos, layer, name, setPos }: StageProps) {
  const t = snap.trace;
  const c = useColors();
  const L = t.layers[layer];
  const row = L.ffHidden.subarray(pos * t.ff, (pos + 1) * t.ff);
  const order = Array.from({ length: t.ff }, (_, i) => i).sort((a, b) => Math.abs(row[b]) - Math.abs(row[a])).slice(0, 8);
  const active = row.reduce((n, v) => n + (v > 0.01 ? 1 : 0), 0) / t.ff;
  let all = 0;
  for (const v of L.ffHidden) if (v > 0.01) all++;
  return (
    <div className="stack">
      <p className="prose">After attention has moved information between tokens, the feed-forward layer works on each token alone: widen from {t.D} to {t.ff} units, apply {cfg.activation === 'gelu' ? 'GELU' : cfg.activation === 'silu' ? 'SiLU' : cfg.activation === 'relu' ? 'ReLU' : 'tanh'}, and narrow back.</p>
      <Matrix title={`Block ${layer + 1}: ${t.ff} units after the activation`} data={L.ffHidden} cols={t.ff} T={t.T} name={name} pos={pos} setPos={setPos} colName={(j) => `unit ${j + 1}`} />
      <div className="tf-grid tf-2">
        <div><h3 style={{ marginBottom: 6 }}>Units that respond most to token {pos + 1}, “{name(pos)}”</h3><Bars items={order.map((u) => ({ key: String(u), label: `Unit ${u + 1}`, value: row[u], color: row[u] < 0 ? c.cat[0] : c.cat[1] }))} /></div>
        <Stats items={[
          { label: 'Units above 0.01 for this token', value: pct(active, 0) }, { label: 'Averaged over the prompt', value: pct(all / L.ffHidden.length, 0) },
          { label: 'Size of what it adds', value: fmt(norm(L.ffOut, pos * t.D, t.D)) },
        ]} />
      </div>
    </div>
  );
}

function NextStage({ snap, pos, name }: Omit<StageProps, 'setPos'>) {
  const t = snap.trace;
  const c = useColors();
  const p = t.probs.subarray(pos * t.V, (pos + 1) * t.V);
  const z = t.logits.subarray(pos * t.V, (pos + 1) * t.V);
  const order = Array.from({ length: t.V }, (_, i) => i).sort((a, b) => p[b] - p[a]).slice(0, 12);
  let H = 0;
  for (const v of p) if (v > 0) H -= v * Math.log(v);
  const actual = pos + 1 < t.T ? t.tokens[pos + 1] : null;
  return (
    <div className="tf-grid tf-2">
      <div>
        <h3 style={{ marginBottom: 6 }}>After “{name(pos)}”, the next token is probably</h3>
        <Bars items={order.map((k) => ({ key: String(k), label: <><b>{showToken(snap.vocab[k])}</b>{k === actual ? <span className="small muted"> actual</span> : ''}</>, value: p[k], color: c.cat[0], note: `logit ${fmt(z[k])}` }))} max={1} format={(v) => pct(v)} labelWidth="5rem" />
      </div>
      <div className="stack">
        <p>The last linear layer gives each of the {t.V} tokens a score, called a logit. Softmax turns the scores into probabilities.</p>
        <Tex block>{`p_k = \\frac{e^{z_k}}{\\sum_{j=1}^{${t.V}} e^{z_j}}`}</Tex>
        <Stats items={[
          { label: 'Largest logit', value: fmt(z[order[0]]) }, { label: 'Uncertainty (entropy)', value: `${fmt(H, 2)} nats`, sub: `of ${fmt(Math.log(t.V), 2)}` },
          { label: 'Equivalent number of choices', value: fmt(Math.exp(H), 1) }, ...(actual !== null ? [{ label: `Loss on the actual token “${name(pos + 1)}”`, value: fmt(-Math.log(p[actual])) }] : []),
        ]} />
      </div>
    </div>
  );
}
