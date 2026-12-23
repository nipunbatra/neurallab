import { useEffect, useMemo, useState } from 'react';
import { HARBOUR } from '../../seq/corpus';
import { TASKS, type TaskKind } from '../../seq/tasks';
import { defaultTransformer } from '../../seq/transformer-defaults';
import type { TransformerConfig, TransformerSnap } from '../../seq/transformer-lab';
import { useLoop } from '../../lib/loop';
import { useRoute } from '../../lib/router';
import { LineChart } from '../../ui/charts';
import { Button, Check, Group, Lab, Level, Note, Panel, RunBar, Segmented, Select, Slider, Tabs, toast } from '../../ui/controls';
import { fmt, int, pct } from '../../ui/format';
import { useColors } from '../../ui/theme';
import { Generate } from './Generate';
import { Inspector } from './Inspector';
import { Interventions } from './Interventions';
import './style.css';

const PRESETS: Record<TaskKind, Partial<TransformerConfig>> = {
  text: { layers: 2, dim: 48, heads: 4, ff: 128, dropout: 0.2, weightDecay: 0.01, lr: 0.003, batch: 16, steps: 2000 },
  reverse: { layers: 1, dim: 32, heads: 2, ff: 64, dropout: 0, weightDecay: 0.01, lr: 0.002, batch: 32, steps: 600 },
  copy: { layers: 1, dim: 32, heads: 2, ff: 64, dropout: 0, weightDecay: 0.01, lr: 0.002, batch: 32, steps: 600 },
  sort: { layers: 1, dim: 32, heads: 2, ff: 64, dropout: 0, weightDecay: 0.01, lr: 0.003, batch: 32, steps: 1500 },
  add: { layers: 1, dim: 48, heads: 4, ff: 128, dropout: 0, weightDecay: 1, lr: 0.003, batch: 64, steps: 4000 },
};

export interface ProbeState {
  prompt?: string;
  edited: number[] | null;
  heads: string[];
  ffs: number[];
  zero: { stage: number; pos: number } | null;
}
const CLEAN: ProbeState = { edited: null, heads: [], ffs: [], zero: null };

export default function TransformerPage() {
  const route = useRoute();
  const wanted = route.query.get('task') as TaskKind | null;
  const [cfg, setCfg] = useState<TransformerConfig>(() => {
    const task = wanted && wanted in PRESETS ? wanted : 'text';
    return { ...defaultTransformer, ...PRESETS[task], task };
  });
  const loop = useLoop<TransformerSnap, TransformerConfig>(() => new Worker(new URL('../../workers/transformer.worker.ts', import.meta.url), { type: 'module' }), cfg);
  const { snap } = loop;
  const c = useColors();
  const [probe, setProbeState] = useState<ProbeState>(CLEAN);
  const [pos, setPos] = useState<number | null>(null);
  const [tab, setTab] = useState<'loss' | 'accuracy'>('loss');
  const patch = (p: Partial<TransformerConfig>) => setCfg((q) => ({ ...q, ...p }));
  // A rebuilt model starts from its own prompt, without interventions.
  useEffect(() => { setProbeState(CLEAN); setPos(null); }, [loop.built]);

  const setProbe = (p: Partial<ProbeState>) => {
    const next = { ...probe, ...p };
    setProbeState(next);
    void loop.call('probe', [p], true).catch((e: Error) => toast(e.message));
  };

  const answer = snap?.answerAt != null;
  const history = snap?.history;
  const series = useMemo(() => {
    if (!history) return [];
    return tab === 'loss'
      ? [{ name: 'Training', x: history.step, y: history.train, color: c.ink }, { name: 'Held out', x: history.step, y: history.val, color: c.cat[2] }]
      : [{ name: 'Held out', x: history.step, y: history.accuracy, color: c.cat[2] }];
  }, [history, tab, c]);

  const best = useMemo(() => {
    if (!history || history.val.length < 12) return '';
    let b = 0;
    history.val.forEach((v, i) => { if (v < history.val[b]) b = i; });
    // Judge a rise by the middle of the last eight measurements, so one spike does not count as overfitting.
    const recent = (v: number[]) => v.filter(Number.isFinite).slice(-8).sort((p, q) => p - q)[4];
    const risen = cfg.task === 'text' && history.val.length - b > 8 && recent(history.val) > history.val[b] * 1.03;
    // Overfitting needs both: worse on held-out text while still improving on the training text.
    const memorizing = recent(history.train) < recent(history.train.slice(0, b + 4)) * 0.99;
    return ` Lowest held-out loss so far: ${fmt(history.val[b])} at step ${int(history.step[b])}.${!risen ? '' : memorizing ? ' It has risen since while the training loss kept falling, which is overfitting.' : ' It has risen since, and the training loss did not keep falling, so this is unstable training and not overfitting. Try a lower learning rate.'}`;
  }, [history, cfg.task]);
  // When the two baselines nearly coincide, one line and one label carry both.
  const together = !!snap && Math.abs(snap.uniform - snap.bigram) < 0.12 * snap.uniform;
  const baselines = snap ? (together
    ? [{ axis: 'y' as const, at: snap.bigram, label: `token pairs ${fmt(snap.bigram, 2)}, uniform guess ${fmt(snap.uniform, 2)}` }]
    : [{ axis: 'y' as const, at: snap.uniform, label: `guessing uniformly ${fmt(snap.uniform, 2)}` }, { axis: 'y' as const, at: snap.bigram, label: `table of token pairs ${fmt(snap.bigram, 2)}` }]) : undefined;

  return (
    <Lab
      title="Transformers" lead="Train a small Transformer in this browser, from random weights, and follow one prediction through every step of its arithmetic."
      controls={<Setup cfg={cfg} patch={patch} setCfg={setCfg} snap={snap} />}
    >
      <RunBar
        running={loop.running} onToggle={loop.toggle} onStep={() => loop.step()} onReset={loop.reset} busy={loop.busy} stepLabel="Take five training steps" engine={snap?.engine}
        stats={snap ? [
          { label: 'Step', value: int(snap.step), sub: `of ${int(snap.total)}` },
          { label: 'Training loss', value: fmt(snap.trainLoss) },
          { label: 'Held-out loss', value: fmt(snap.val.loss) },
          { label: answer ? 'Held-out answers right' : 'Held-out accuracy', value: pct(answer ? snap.val.exact : snap.val.accuracy) },
        ] : undefined}
      />
      {(loop.error || snap?.diverged) && <Note kind="bad">{loop.error ?? 'Training diverged: the loss is no longer a finite number. Lower the learning rate, then reset.'}</Note>}
      {!cfg.causal && <Note kind="warn">The causal mask is off, so every position can read the very token it has to predict. The loss will look excellent and mean nothing, and generated text will show it.</Note>}
      {snap && <>
        <Panel w={7} title="Learning" note={answer ? undefined : `The held-out loss uses the last tenth of the text, ${int(snap.valSize)} characters the model never trains on.`}>
          <Tabs label="Curve" value={tab} onChange={setTab} options={[{ value: 'loss', label: 'Loss' }, { value: 'accuracy', label: answer ? 'Answers right' : 'Accuracy' }]} />
          <LineChart
            series={series} xLabel="Step" yLabel={tab === 'loss' ? 'Cross-entropy, nats' : answer ? 'Share of whole answers right' : 'Share of characters right'} height={230}
            yDomain={tab === 'loss' ? [0, Math.max(snap.uniform * 1.12, ...(history?.val ?? []), ...(history?.train ?? []).filter(Number.isFinite))] : [0, 1.02]} format={tab === 'accuracy' ? pct : undefined}
            refs={tab === 'loss' ? baselines : undefined}
          />
          <p className="small muted" style={{ marginTop: 6 }}>
            {together ? 'Here, knowing the current token barely helps: a table of token pairs does about as well as guessing. ' : snap.bigram < snap.uniform ? 'The upper line knows nothing. The lower one only knows which token tends to follow the current token. ' : 'The table of token pairs does worse than guessing here, because it saw too few pairs to count well. '}Beating the table means the model uses more than the last token.{best}
          </p>
        </Panel>
        <Panel w={5} title={answer ? 'Held-out problems' : 'What it writes as it learns'} note={answer ? 'The model has never seen these. It writes one token at a time and always takes its most likely choice.' : 'Same prompt, same random numbers, temperature 0.7. Only the weights change.'}>
          {answer ? (
            <div className="scroll-x"><table className="data">
              <thead><tr><th>Given</th><th>Model</th><th>Correct answer</th></tr></thead>
              <tbody>{snap.problems.map((p) => <tr key={p.given}><td>{p.given}</td><td><b style={{ color: p.ok ? 'var(--good)' : 'var(--bad)' }}>{p.predicted}</b> <span className="small muted">{p.ok ? 'right' : 'wrong'}</span></td><td>{p.answer}</td></tr>)}</tbody>
            </table></div>
          ) : (
            <div className="stack tight" style={{ maxHeight: 330, overflowY: 'auto' }}>
              {[...snap.samples].reverse().map((s) => <div key={s.step}><div className="small muted">After {int(s.step)} steps</div><p style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{s.text}</p></div>)}
            </div>
          )}
        </Panel>
        <Inspector snap={snap} cfg={cfg} probe={probe} setProbe={setProbe} pos={pos} setPos={setPos} />
        <Interventions snap={snap} cfg={cfg} probe={probe} setProbe={setProbe} pos={pos} call={loop.call} running={loop.running} clear={() => setProbe(CLEAN)} built={loop.built} />
        <Generate snap={snap} cfg={cfg} heads={probe.heads} call={loop.call} built={loop.built} />
      </>}
    </Lab>
  );
}

function Setup({ cfg, patch, setCfg, snap }: { cfg: TransformerConfig; patch(p: Partial<TransformerConfig>): void; setCfg(f: (c: TransformerConfig) => TransformerConfig): void; snap: TransformerSnap | null }) {
  const [text, setText] = useState('');
  const [lower, setLower] = useState(true);
  const about = TASKS.find((t) => t.value === cfg.task)!.about;
  const own = cfg.text !== HARBOUR;
  const use = () => {
    const t = (lower ? text.toLowerCase() : text).replace(/\r\n?/g, '\n').slice(0, 200000);
    if (t.trim().length < 200) return toast('Paste at least 200 characters.');
    patch({ text: t });
  };
  return (
    <>
      <Group title="Task">
        <Select<TaskKind> label="What to learn" value={cfg.task} options={TASKS} hint={about} onChange={(task) => setCfg((q) => ({ ...q, ...PRESETS[task], task }))} />
        {cfg.task === 'text' ? (
          <details className="fold" open={own}>
            <summary>{own ? 'Your text' : 'Use your own text'}</summary>
            <div className="stack tight">
              <textarea className="text" aria-label="Training text" value={text} placeholder="Paste any text. It stays in this browser." onChange={(e) => setText(e.target.value)} />
              <Check label="Convert to lower case (fewer distinct characters)" checked={lower} onChange={setLower} />
              <div className="row tight">
                <Button size="sm" onClick={use}>Train on this text</Button>
                {own && <Button size="sm" variant="quiet" onClick={() => patch({ text: HARBOUR })}>Use the built-in story</Button>}
              </div>
            </div>
          </details>
        ) : cfg.task === 'add' ? <>
          <Slider label="Modulus" value={cfg.modulus} min={5} max={31} int onChange={(modulus) => patch({ modulus })} />
          <Slider label="Share of the table to train on" value={cfg.tableShare} min={0.2} max={0.9} step={0.05} onChange={(tableShare) => patch({ tableShare })} />
        </> : <Slider label="Digits per sequence" value={cfg.length} min={2} max={12} int onChange={(length) => patch({ length })} />}
        {snap && <p className="small muted">{int(snap.trainSize)} {snap.unit} to train on, {int(snap.valSize)} held out, {snap.vocab.length} distinct tokens.</p>}
      </Group>
      <Group title="Model">
        <Slider label="Blocks" value={cfg.layers} min={1} max={4} int onChange={(layers) => patch({ layers })} />
        <Segmented label="Attention heads" showLabel fill value={cfg.heads} options={[1, 2, 4, 8].map((h) => ({ value: h, label: String(h) }))} onChange={(heads) => patch({ heads })} />
        <Slider label="Model width" value={cfg.dim} min={16} max={96} step={8} format={String} onChange={(dim) => patch({ dim })} />
        <Slider label="Feed-forward width" value={cfg.ff} min={16} max={384} step={16} format={String} onChange={(ff) => patch({ ff })} />
        {cfg.task === 'text' && <Slider label="Context, in characters" value={cfg.context} min={8} max={96} step={8} format={String} onChange={(context) => patch({ context })} />}
        <Select label="Position information" value={cfg.positions} options={[{ value: 'learned', label: 'Learned vectors' }, { value: 'sinusoidal', label: 'Fixed sines and cosines' }, { value: 'none', label: 'None' }]} onChange={(positions) => patch({ positions })} />
        <Level from="advanced">
          <Select label="Layer norm" value={cfg.normFirst ? 'pre' : 'post'} options={[{ value: 'pre', label: 'Before each part (pre-norm)' }, { value: 'post', label: 'After each part (post-norm)' }]} onChange={(v) => patch({ normFirst: v === 'pre' })} />
          <Select label="Feed-forward activation" value={cfg.activation} options={[{ value: 'gelu', label: 'GELU' }, { value: 'relu', label: 'ReLU' }, { value: 'silu', label: 'SiLU' }, { value: 'tanh', label: 'Tanh' }]} onChange={(activation) => patch({ activation })} />
          <Check label="Causal mask" checked={cfg.causal} onChange={(causal) => patch({ causal })} />
        </Level>
        {snap && (
          <details className="fold"><summary>{int(snap.params)} parameters</summary>
            <table className="data"><tbody>{snap.parts.map((p) => <tr key={p.name}><td>{p.name}</td><td className="n">{int(p.count)}</td></tr>)}</tbody></table>
          </details>
        )}
      </Group>
      <Group title="Training">
        <Slider label="Learning rate" value={cfg.lr} min={0.0001} max={0.05} log onChange={(lr) => patch({ lr })} />
        <Slider label="Batch size" value={cfg.batch} min={2} max={64} int log onChange={(batch) => patch({ batch })} />
        <Slider label="Steps" value={cfg.steps} min={100} max={20000} int log onChange={(steps) => patch({ steps })} />
        <Level from="advanced">
          <Slider label="Weight decay" value={cfg.weightDecay} min={0} max={2} step={0.01} onChange={(weightDecay) => patch({ weightDecay })} hint={cfg.task === 'add' ? 'With decay the model tends to memorize first and find the rule later. Try it at zero.' : 'AdamW: shrinks weights directly.'} />
          <Slider label="Dropout" value={cfg.dropout} min={0} max={0.5} step={0.05} onChange={(dropout) => patch({ dropout })} />
          <Select label="Learning-rate schedule" value={cfg.decay} options={[{ value: 'constant', label: 'Warm-up, then constant' }, { value: 'cosine', label: 'Warm-up, then cosine' }]} onChange={(decay) => patch({ decay })} />
          <Slider label="Seed" value={cfg.seed} min={0} max={999} int onChange={(seed) => patch({ seed })} />
        </Level>
        <Level from="research">
          {snap && <p className="small muted">{snap.check === null ? 'The 64-bit reference engine is doing the training.' : `Before training, one batch of gradients was compared with the 64-bit reference engine. Largest relative difference: ${fmt(snap.check)}.`} Gradient norm before clipping at 1: {fmt(snap.gradNorm)}.</p>}
        </Level>
      </Group>
    </>
  );
}
