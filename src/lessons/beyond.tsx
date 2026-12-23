import { useEffect, useMemo, useState } from 'react';
import { LENGTH, LETTERS } from '../architecture/tasks';
import { TRAIN, VAL, generate } from '../data/tabular';
import { RNG } from '../engine/rng';
import { Tensor, noGrad } from '../engine/tensor';
import { PLANE, TARGETS, type TargetKind } from '../gen/targets';
import { makeNode, type GraphSpec } from '../nn/layers';
import type { SessionJob, SessionResult } from '../nn/jobs';
import { Model, type ModelState } from '../nn/model';
import { Session } from '../nn/session';
import { LineChart } from '../ui/charts';
import { Button, Panel, Select, Slider } from '../ui/controls';
import { fmt, int, pct, plural, sig } from '../ui/format';
import { Tex } from '../ui/math';
import { CurvePlot, FieldPlot, type PlotPoint } from '../ui/plots';
import { meanBand } from '../lib/bands';
import { Strip } from '../ui/strip';
import { useColors } from '../ui/theme';
import { ASK, ASK_LENGTH, lookupData, type FlowOutput, type LettersOutput } from './jobs';
import { Picture, config, mean, session, useRuns, type Lesson } from './kit';

const seedsOf = (n: number) => Array.from({ length: n }, (_, i) => i + 1);
const logistic = (z: number) => 1 / (1 + Math.exp(-z));
const D = 16;
const out = (from: string) => makeNode('dense', 'out', [from], { units: 1, activation: 'linear' });
const head = () => [makeNode('input', 'x', [], { shape: [LENGTH] }), makeNode('embedding', 'embed1', ['x'], { vocab: LETTERS.length, dim: D })];

const WIDTH = 16;
/** One attention head that must answer from the position of the question. */
const asking = (): GraphSpec => ({ nodes: [makeNode('input', 'x', [], { shape: [ASK_LENGTH] }), makeNode('embedding', 'embed1', ['x'], { vocab: 3 * ASK.length, dim: WIDTH }), makeNode('attention', 'attn1', ['embed1'], { heads: 1 }), makeNode('seqpool', 'pool1', ['attn1'], { pool: 'last' }), out('pool1')], output: 'out' });
const sequenceNets: { id: string; name: string; graph: GraphSpec }[] = [
  { id: 'bag', name: 'Average of letter vectors', graph: { nodes: [...head(), makeNode('seqpool', 'pool1', ['embed1'], { pool: 'mean' }), makeNode('dense', 'dense1', ['pool1'], { units: 32, activation: 'relu' }), out('dense1')], output: 'out' } },
  { id: 'nopos', name: 'Transformer without positions', graph: { nodes: [...head(), makeNode('transformer', 'block1', ['embed1'], { heads: 2, ff: 32, causal: false }), makeNode('seqpool', 'pool1', ['block1'], { pool: 'mean' }), out('pool1')], output: 'out' } },
  { id: 'pos', name: 'Transformer with positions', graph: { nodes: [...head(), makeNode('posenc', 'pos1', ['embed1']), makeNode('transformer', 'block1', ['pos1'], { heads: 2, ff: 32, causal: false }), makeNode('seqpool', 'pool1', ['block1'], { pool: 'mean' }), out('pool1')], output: 'out' } },
  { id: 'gru', name: 'GRU', graph: { nodes: [...head(), makeNode('rnn', 'rnn1', ['embed1'], { cell: 'gru', units: 16 }), out('rnn1')], output: 'out' } },
];

const idsOf = (w: string) => Float64Array.from({ length: LENGTH }, (_, i) => Math.max(0, LETTERS.indexOf(w[i] ?? 'b')));
const lastVowel = (w: string) => (w.lastIndexOf('e') > w.lastIndexOf('a') ? 'e' : 'a');
const answer = (graph: GraphSpec, state: ModelState, w: string) => noGrad(() => logistic(Model.fromState(graph, state).forward(new Tensor(idsOf(w), [1, LENGTH])).data[0]));

function WordInput({ value, onChange }: { value: string; onChange(v: string): void }) {
  const clean = (v: string) => [...v.toLowerCase()].filter((q) => LETTERS.includes(q)).join('').slice(0, LENGTH);
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  return (
    <div className="field"><label htmlFor="lesson-word">Twelve letters from a to h</label>
      <input id="lesson-word" className="text" value={text} maxLength={LENGTH} spellCheck={false} autoCapitalize="off" autoComplete="off" onChange={(e) => { const v = clean(e.target.value); setText(v); if (v.length === LENGTH) onChange(v); }} />
      {text.length < LENGTH && <span className="hint">{plural(LENGTH - text.length, 'letter')} to go.</span>}
    </div>
  );
}
/** A reordering of the word that changes the right answer, whenever one exists. */
const shuffled = (w: string, seed: number) => {
  const r = new RNG(seed);
  let v = w;
  for (let i = 0; i < 60; i++) { v = Array.from(r.permutation(LENGTH), (j) => w[j]).join(''); if (lastVowel(v) !== lastVowel(w)) break; }
  return v;
};

const position: Lesson = {
  id: 'position', title: 'Why sequence models need positions', about: 'Attention on its own cannot tell “ab” from “ba”.',
  idea: <><p>Every sequence in this task has exactly two “a” and two “e” among other letters. The question is which of the two vowels comes last. Counting letters is no help, because the counts are always the same.</p><p>A recurrent network reads from left to right, so order is built in. Attention compares all letters at once. Unless each letter carries its position, order is lost.</p></>,
  predict: { q: 'You remove the position vectors from a Transformer and average its outputs. How well can it do on this task, given enough training?', options: ['No better than guessing', 'Somewhat worse than with positions', 'Just as well, because attention sees every letter'], answer: 0, because: 'Without positions, shuffling the input shuffles the outputs in the same way, and their average does not change at all. The network gives the same answer to every ordering.' },
  useExperiment() {
    const c = useColors();
    const r = useRuns({ epochs: 6, seeds: 2 }, (s) => sequenceNets.flatMap((n) => seedsOf(s.seeds).map((seed) => ({ kind: 'letters' as const, graph: n.graph, examples: 1000, epochs: s.epochs, lr: 0.01, seed }))));
    const S = r.ran ?? r.s;
    const [w, setW] = useState('bafecagehdbd');
    const [k, setK] = useState(1);
    const cols = [c.cat[3], c.cat[1], c.cat[0], c.cat[2]];
    const of = (i: number) => (r.out.slice(i * S.seeds, (i + 1) * S.seeds) as (LettersOutput | null)[]).filter((q): q is LettersOutput => !!q);
    const end = (i: number) => mean(of(i).map((q) => q.val[q.val.length - 1]));
    const mixed = shuffled(w, k);
    const answers = r.done ? sequenceNets.map((n, i) => { const st = of(i)[0].state; return [answer(n.graph, st, w), answer(n.graph, st, mixed)]; }) : null;
    return r.shell({
      work: `${plural(sequenceNets.length * r.s.seeds, 'network')}, each trained on 1,000 sequences`,
      controls: <>
        <Slider label="Epochs" value={r.s.epochs} min={2} max={20} int onChange={(epochs) => r.set({ epochs })} />
        <Slider label="Random starts" value={r.s.seeds} min={1} max={5} int onChange={(seeds) => r.set({ seeds })} />
      </>,
      results: <>
        <Panel title="Learning which vowel comes last" note="Accuracy on 400 new sequences.">
          <LineChart height={280} xLabel="Epoch" yLabel="Share correct" yDomain={[0.3, 1]} refs={[{ axis: 'y', at: 0.5, label: 'guessing' }]} series={sequenceNets.map((n, i) => { const m = meanBand(of(i).map((q) => ({ x: q.epoch, y: q.val }))); return { name: n.name, color: cols[i], x: m.x, y: m.y, points: true }; })} />
        </Panel>
        {answers && <Panel title="Shuffle a sequence yourself" note="Probability each trained network gives to “e comes last”.">
          <div className="lesson-row"><WordInput value={w} onChange={setW} /><Button onClick={() => setK(k + 1)}>Shuffle again</Button></div>
          <div className="scroll-x"><table className="data"><thead><tr><th>Network</th><th className="n">{w}</th><th className="n">{mixed}</th><th className="n">Difference</th></tr></thead><tbody>
            {sequenceNets.map((n, i) => <tr key={n.id}><td><i className="swatch" style={{ background: cols[i] }} />{n.name}</td><td className="n">{pct(answers[i][0])}</td><td className="n">{pct(answers[i][1])}</td><td className="n">{sig(Math.abs(answers[i][0] - answers[i][1]))}</td></tr>)}
            <tr><td><b>Correct answer</b></td><td className="n">{lastVowel(w)}</td><td className="n">{lastVowel(mixed)}</td><td /></tr>
          </tbody></table></div>
        </Panel>}
      </>,
      observed: answers && <p>With positions, the Transformer ended at {pct(end(2))}; without them, at {pct(end(1))}. The average of letter vectors reached {pct(end(0))} and the GRU {pct(end(3))}. Shuffling “{w}” {answers[1][0] === answers[1][1] ? 'did not change the answer of the Transformer without positions at all' : `moved the answer of the Transformer without positions by ${sig(Math.abs(answers[1][0] - answers[1][1]))}, which is rounding error`}.</p>,
    });
  },
  why: <><p>Let <Tex>P</Tex> be a matrix that reorders the rows of the input <Tex>X</Tex>. Attention without positions satisfies</p><Tex block>{'\\operatorname{Attn}(PX)=\\operatorname{softmax}\\!\\Big(\\tfrac{PQK^\\top P^\\top}{\\sqrt d}\\Big)PV=P\\operatorname{Attn}(X).'}</Tex><p>Layer norm and the feed-forward layer act on each position separately, so they keep this property, and averaging over positions removes <Tex>P</Tex> altogether. Adding a different vector to each position breaks the symmetry.</p></>,
  general: <p>The result is exact for attention without a mask. A causal mask leaks some order on its own, because later positions see more letters. In text, words often hint at their order through meaning, so removing positions hurts less than it does here.</p>,
  open: { label: 'Build these networks in the architecture lab', path: 'architecture' },
};

const capital = (t: number) => t >= ASK.length && t < 2 * ASK.length;
const show = (t: number) => (t >= 2 * ASK.length ? `${ASK[t - 2 * ASK.length]}?` : capital(t) ? ASK[t - ASK.length].toUpperCase() : ASK[t]);
const attention: Lesson = {
  id: 'attention', title: 'How attention works', about: 'Train a single attention head to look something up, and watch where it looks.',
  idea: <><p>Attention is a soft lookup. Each position sends out a query. Every position offers a key, and the better a key fits the query, the more of that position’s value is copied over.</p><p>Here the network sees eight different letters, some of them capitals, followed by a question such as “c?”. It must say whether that letter was a capital, and it has to answer from the question’s own position.</p></>,
  predict: { q: 'After training, where will the question “c?” look?', options: ['Evenly at all the letters', 'Mostly at the letter next to it', 'Mostly at the c or C, wherever it is'], answer: 2, because: 'Only that letter holds the answer. Nobody told the network to match a question with its letter. It learned keys and queries that do so because that is what reduces the loss.' },
  useExperiment() {
    const c = useColors();
    const r = useRuns({ epochs: 15, examples: 1500, seed: 1 }, (s) => [{ kind: 'letters' as const, task: 'lookup' as const, graph: asking(), ...s, lr: 0.01 }]);
    const [w, setW] = useState([5, 10, 0, 15, 4, 9, 11, 6, 18]);
    const [scale, setScale] = useState(1);
    const res = r.out[0] as LettersOutput | null;
    const K = ASK.length;
    const look = useMemo(() => {
      if (!res) return null;
      const m = Model.fromState(asking(), res.state);
      const read = (ids: Float64Array, n: number) => {
        const got: Record<string, Tensor> = {};
        const o = noGrad(() => m.forward(new Tensor(ids, [n, ASK_LENGTH]), { hook: (_, site, t) => {
          if (site === 'scores') { const s = new Tensor(t.data.map((v) => v * scale), t.shape); got.scores = s; return s; }
          if (site === 'attn') got.attn = t;
        } }));
        return { p: logistic(o.data[0]), out: o.data, scores: got.scores.data, attn: got.attn.data };
      };
      const one = read(Float64Array.from(w), 1);
      const v = lookupData(400, 77);
      const many = read(v.X, 400);
      let hit = 0, right = 0;
      for (let i = 0; i < 400; i++) {
        const q = v.X[i * ASK_LENGTH + K] - 2 * K;
        for (let t = 0; t < K; t++) if (v.X[i * ASK_LENGTH + t] % K === q) hit += many.attn[(i * ASK_LENGTH + K) * ASK_LENGTH + t];
        if ((many.out[i] > 0 ? 1 : 0) === v.y[i]) right++;
      }
      const row = K * ASK_LENGTH;
      return { p: one.p, attn: Array.from(one.attn.subarray(row, row + ASK_LENGTH)), scores: Array.from(one.scores.subarray(row, row + ASK_LENGTH)), hit: hit / 400, right: right / 400 };
    }, [res, w, scale]);
    const asked = w[K] - 2 * K;
    const target = w.findIndex((t, i) => i < K && t % K === asked);
    const total = look ? look.scores.reduce((s, v) => s + Math.exp(v), 0) : 1;
    return r.shell({
      work: `one network trained on ${int(r.s.examples)} examples`,
      controls: <>
        <Slider label="Epochs" value={r.s.epochs} min={1} max={30} int onChange={(epochs) => r.set({ epochs })} />
        <Slider label="Weight seed" value={r.s.seed} min={1} max={50} int onChange={(seed) => r.set({ seed })} />
        {look && <Slider label="Multiply the scores by" value={scale} min={0} max={5} step={0.1} onChange={setScale} hint="0 makes attention even. Large values pick a single letter." />}
      </>,
      results: !look ? null : <>
        <Panel w={8} title="Where the question looks" note="Bars are the attention weights of the trained network. They add up to 100%. Choose a letter to switch between small and capital.">
          <div className="lesson-row"><Select label="Ask about" value={asked} options={[...ASK].map((l, i) => ({ value: i, label: l }))} onChange={(q) => setW([...w.slice(0, K), 2 * K + Number(q)])} /><Button onClick={() => { const o = new RNG(w.reduce((a, b) => a * 31 + b, 7) >>> 0).permutation(K); setW([...Array.from(o, (i) => w[i]), w[K]]); }}>Shuffle the letters</Button></div>
          <div className="attend nine">{look.attn.map((a, i) => <div key={i} className={i === K ? 'here' : ''}><span className="v">{pct(a)}</span><i style={{ height: `${Math.max(1, a * 110)}px`, background: i === target ? c.cat[1] : c.cat[0] }} />{i < K ? <button type="button" aria-label={`Letter ${show(w[i])}, attention ${pct(a)}. Switch its case.`} onClick={() => setW(w.map((t, k) => (k === i ? (t + K) % (2 * K) : t)))}>{show(w[i])}</button> : <b>{show(w[i])}</b>}</div>)}</div>
          <p className="small muted">The orange bar is the letter asked about. The network gives “capital” a probability of {pct(look.p)}. The correct answer is {capital(w[target]) ? 'capital' : 'small'}.</p>
        </Panel>
        <Panel w={4} title={`The weight on “${show(w[target])}”`}>
          <p className="small">Its score, the query of “{show(w[K])}” times the key of “{show(w[target])}”, divided by √{WIDTH}{scale !== 1 ? ` and multiplied by ${scale}` : ''}:</p><Tex block>{`s=${look.scores[target].toFixed(3)}`}</Tex>
          <p className="small">Softmax turns scores into shares:</p><Tex block>{`\\frac{e^{${look.scores[target].toFixed(2)}}}{\\sum_j e^{s_j}}=\\frac{${Number(Math.exp(look.scores[target]).toPrecision(4))}}{${Number(total.toPrecision(4))}}=${look.attn[target].toFixed(3)}`}</Tex>
        </Panel>
        <Panel title="Learning"><LineChart height={200} xLabel="Epoch" yLabel="Share correct" yDomain={[0.4, 1]} refs={[{ axis: 'y', at: 0.5, label: 'guessing' }]} series={[{ name: 'New examples', color: c.cat[2], x: res!.epoch, y: res!.val, points: true }]} /></Panel>
      </>,
      observed: look && <p>On 400 new examples the network was right {pct(look.right)} of the time. The question put {pct(look.hit)} of its attention on the letter it named. Even attention would give that letter {pct(1 / ASK_LENGTH)}.{scale !== 1 ? ' These numbers include your change to the scores.' : ' Shuffling the letters changes nothing, because this lookup goes by content and not by place.'}</p>,
    });
  },
  why: <><p>With queries <Tex>{'Q=XW_Q'}</Tex>, keys <Tex>{'K=XW_K'}</Tex> and values <Tex>{'V=XW_V'}</Tex>,</p><Tex block>{'\\operatorname{Attn}(X)=\\operatorname{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt d}\\right)V.'}</Tex><p>Here the key has to say which letter it is, the query which letter is wanted, and the value whether it is a capital. If the entries of a query and a key are independent with variance 1, their product has variance <Tex>d</Tex>, so dividing by <Tex>{'\\sqrt d'}</Tex> keeps the scores where softmax still has a useful slope.</p></>,
  general: <p>An attention weight says how much of a value was copied, not that the letter caused the answer. In larger networks, earlier layers have already mixed information between positions, so weights are a clue and not an explanation. To test a cause, change something, as you did by switching a letter’s case.</p>,
  open: { label: 'Look inside a larger Transformer', path: 'transformer' },
};

const generative: Lesson = {
  id: 'generative', title: 'How generative models move distributions', about: 'Learn a wind that blows a round cloud of noise into a shape.',
  idea: <><p>Sampling from a round Gaussian is easy. Sampling from two moons is not. A generative model learns a map from the first to the second.</p><p>Flow matching learns that map as a velocity: at every place and time, which way should a point drift so that the cloud ends up shaped like the data?</p></>,
  predict: { q: 'During training, each noise point is paired with a random data point and a straight line between them. Will the points travel in straight lines when you sample?', options: ['Yes, that is what the network was trained on', 'No, their paths bend', 'They do not move until the last step'], answer: 1, because: 'Many training lines cross at the same place, going different ways. The network can only answer with one velocity there, and squared error makes it the average. Following averages gives curved paths that never cross.' },
  useExperiment() {
    const c = useColors();
    const r = useRuns({ target: 'moons' as TargetKind, steps: 1500, seed: 1 }, (s) => [{ kind: 'flow' as const, ...s, width: 48, samples: 700, frames: 40 }]);
    const [t, setT] = useState(1);
    const res = r.out[0] as FlowOutput | null;
    const i = res ? Math.round(t * (res.frames.length - 1)) : 0;
    const pts = (f: ArrayLike<number>, k: number): PlotPoint[] => Array.from({ length: f.length / 2 }, (_, j) => ({ x: f[2 * j], y: f[2 * j + 1], k }));
    const bend = useMemo(() => {
      if (!res) return 0;
      let s = 0;
      const n = res.frames[0].length / 2;
      for (let j = 0; j < n; j++) {
        let len = 0;
        for (let k = 1; k < res.frames.length; k++) len += Math.hypot(res.frames[k][2 * j] - res.frames[k - 1][2 * j], res.frames[k][2 * j + 1] - res.frames[k - 1][2 * j + 1]);
        const last = res.frames[res.frames.length - 1];
        s += len / Math.max(1e-9, Math.hypot(last[2 * j] - res.frames[0][2 * j], last[2 * j + 1] - res.frames[0][2 * j + 1]));
      }
      return s / n;
    }, [res]);
    return r.shell({
      work: `one network trained for ${int(r.s.steps)} steps`,
      controls: <>
        <Select<TargetKind> label="Shape to learn" value={r.s.target} options={TARGETS.filter((q) => q.kind !== 'drawn').map((q) => ({ value: q.kind, label: q.label }))} onChange={(target) => r.set({ target })} />
        <Slider label="Training steps" value={r.s.steps} min={100} max={5000} step={100} int onChange={(steps) => r.set({ steps })} />
        <Slider label="Seed" value={r.s.seed} min={1} max={50} int onChange={(seed) => r.set({ seed })} />
      </>,
      results: !res ? null : <>
        <Panel w={7} title="From noise to data" note="Seven hundred points, all following the learned velocity. Lines trace 60 of them.">
          <Slider label="Time" value={t} min={0} max={1} step={0.025} onChange={setT} />
          <FieldPlot domain={PLANE} K={0} points={pts(res.frames[i], 0)} radius={2.4} axes={false} label="Points on their way from noise to data" overlayKey={i} overlay={(g, sx, sy, col) => {
            g.strokeStyle = col.ink; g.globalAlpha = 0.35; g.lineWidth = 1;
            for (let j = 0; j < 60; j++) { g.beginPath(); for (let k = 0; k <= i; k++) { const f = res.frames[k]; if (k) g.lineTo(sx(f[2 * j]), sy(f[2 * j + 1])); else g.moveTo(sx(f[2 * j]), sy(f[2 * j + 1])); } g.stroke(); }
            g.globalAlpha = 1;
          }} />
        </Panel>
        <Panel w={5} title="Real data"><FieldPlot domain={PLANE} K={0} points={pts(res.data, 1)} radius={2.4} axes={false} label="Real data" />
          <LineChart height={170} xLabel="Training step" yLabel="Velocity error" series={[{ name: 'Training', color: c.ink, x: res.loss.step, y: res.loss.value }]} />
          <p className="small muted">The error settles well above zero. Lines that cross in training disagree, and no single velocity can match them all.</p>
        </Panel>
      </>,
      observed: res && <p>The distance between the untouched noise and real data was {sig(res.distance.noise)}. After following the flow it was {sig(res.distance.samples)}. Two separate samples of real data differ by {sig(res.distance.real)}, so {res.distance.samples < 1.5 * res.distance.real ? 'at this sample size the flow is hard to tell from the real thing' : 'there is still room to improve'}. Paths were on average {bend.toFixed(2)} times as long as the straight line between their ends.</p>,
    });
  },
  why: <><p>Take noise <Tex>{'x_0'}</Tex>, data <Tex>{'x_1'}</Tex> and the point <Tex>{'x_t=(1-t)x_0+t\\,x_1'}</Tex> between them. Training minimizes</p><Tex block>{'\\mathbb E\\,\\lVert v_\\theta(x_t,t)-(x_1-x_0)\\rVert^2,'}</Tex><p>and the best answer to a squared error is the conditional mean, <Tex>{'v(x,t)=\\mathbb E[x_1-x_0\\mid x_t=x]'}</Tex>. Moving points with this average velocity, <Tex>{'\\dot x=v(x,t)'}</Tex>, gives the cloud the right shape at every time, although no point follows its own training line.</p></>,
  general: <p>With a perfect velocity field and exact integration, the final distribution equals the data distribution. This network is small and only approximates both. Diffusion models, GANs, VAEs and normalizing flows solve the same problem by other routes, with other trade-offs.</p>,
  open: { label: 'Compare six generative models', path: 'generative' },
};

const LAMBDAS = [0, 0.0001, 0.001, 0.01, 0.1, 1];
const regularization: Lesson = {
  id: 'regularization', title: 'Regularization and generalization', about: 'Make a network worse on its training data so that it does better on new data.',
  idea: <><p>A big network with little data can fit every noisy point. That looks perfect on the training set and wrong everywhere else.</p><p>Weight decay pulls weights towards zero at every step, which favours smoother functions. The question is how hard to pull.</p></>,
  predict: { q: 'You increase weight decay from zero to very strong. What happens to the validation loss?', options: ['It only falls', 'It only rises', 'It falls first and then rises'], answer: 2, because: 'A little decay removes wiggles that only fitted noise. Too much removes the signal as well. The training loss, meanwhile, only gets worse.' },
  useExperiment() {
    const c = useColors();
    const mk = (s: { n: number; width: number; seeds: number }, l: number, k: number) => { const n = s.n + 400; return config({ kind: 'moons', n, noise: 0.45, valFrac: 400 / n, testFrac: 0, seed: k }, { hidden: [s.width, s.width], activation: 'tanh' }, { epochs: 400, lr: 0.01, kind: 'adamw', weightDecay: l }, k); };
    const r = useRuns({ n: 60, width: 32, seeds: 8 }, (s): SessionJob[] => LAMBDAS.flatMap((l) => seedsOf(s.seeds).map((k) => session(mk(s, l, k), { field: k === 1 ? 60 : 0 }))));
    const S = r.ran ?? r.s;
    const of = (i: number) => r.out.slice(i * S.seeds, (i + 1) * S.seeds) as (SessionResult | null)[];
    const avg = (i: number, k: 'val' | 'train') => mean(of(i).map((q) => q!.final[k]));
    const best = r.done ? LAMBDAS.reduce((a, _, i) => (avg(i, 'val') < avg(a, 'val') ? i : a), 0) : 2;
    const gains = r.done ? of(0).map((q, k) => q!.final.val - of(best)[k]!.final.val) : [];
    const show = [0, best === 0 ? 3 : best, LAMBDAS.length - 1].filter((v, i, a) => a.indexOf(v) === i);
    return r.shell({
      work: plural(LAMBDAS.length * r.s.seeds, 'training run'),
      controls: <>
        <Slider label="Training points" value={r.s.n} min={20} max={400} step={10} int onChange={(n) => r.set({ n })} />
        <Slider label="Units per layer" value={r.s.width} min={4} max={64} int onChange={(width) => r.set({ width })} />
        <Slider label="Repeats with new data" value={r.s.seeds} min={3} max={20} int onChange={(seeds) => r.set({ seeds })} />
      </>,
      results: <>
        <Panel w={6} title="Loss on training points"><Strip axis="Training loss" format={(v) => fmt(v)} rows={LAMBDAS.map((l, i) => ({ key: String(l), label: l ? `Weight decay ${l}` : 'No weight decay', color: c.cat[0], values: of(i).map((q) => q?.final.train ?? null) }))} /></Panel>
        <Panel w={6} title="Loss on new points"><Strip axis="Validation loss" format={(v) => fmt(v)} rows={LAMBDAS.map((l, i) => ({ key: String(l), label: l ? `Weight decay ${l}` : 'No weight decay', color: c.cat[2], values: of(i).map((q) => q?.final.val ?? null) }))} /></Panel>
        {r.done && <Panel title="The boundaries behind the numbers" note="First repeat. Only the training points are filled; the hollow ones were never seen."><div className="lesson-pics">{show.map((i) => <figure key={i}><figcaption>{LAMBDAS[i] ? `Weight decay ${LAMBDAS[i]}` : 'No weight decay'}</figcaption><Picture job={r.batch.jobs[i * S.seeds]} result={of(i)[0]} label={`Boundary with weight decay ${LAMBDAS[i]}`} /></figure>)}</div></Panel>}
      </>,
      observed: r.done && <p>Without decay the network averaged a training loss of {fmt(avg(0, 'train'))} but a validation loss of {fmt(avg(0, 'val'))}. {best === 0 ? 'Here no amount of decay improved the validation loss.' : <>The lowest average validation loss was {fmt(avg(best, 'val'))}, at a decay of {LAMBDAS[best]}. It beat no decay in {gains.filter((g) => g > 0).length} of {S.seeds} repeats.</>} At a decay of 1 the losses were {fmt(avg(5, 'train'))} and {fmt(avg(5, 'val'))}.</p>,
    });
  },
  why: <><p>Weight decay shrinks every weight by a fixed share in each step, on top of the gradient step:</p><Tex block>{'w\\leftarrow(1-\\eta\\lambda)\\,w-\\eta\\,\\nabla\\mathcal L(w).'}</Tex><p>For plain gradient descent this is the same as adding <Tex>{'\\tfrac{\\lambda}{2}\\lVert w\\rVert^2'}</Tex> to the loss, which is what a Gaussian prior on the weights gives in MAP estimation. Smaller weights keep tanh units near their linear range, so the function bends less.</p></>,
  general: <p>There is no universally best strength. It depends on the data, the network and the training time, so it is chosen on validation data. The winner’s validation loss is then slightly optimistic, which is why the final score has to come from a test set used once.</p>,
  open: { label: 'Compare more kinds of regularization', path: 'generalization' },
};

const AMOUNTS = Array.from({ length: 11 }, (_, i) => i / 10);
const shift: Lesson = {
  id: 'shift', title: 'Why distribution shift breaks models', about: 'Rotate the world a little and watch accuracy fall while confidence stays.',
  idea: <><p>Training error and test error are only linked if both sets come from the same source. When the world changes after training, the guarantee is gone.</p><p>Here the network trains on two moons as usual. Then the test data is rotated further and further, while the network stays as it is.</p></>,
  predict: { q: 'As the test points rotate away from what the network has seen, what happens to its average confidence?', options: ['It drops along with the accuracy', 'It stays high', 'It drops first, as a warning'], answer: 1, because: 'Confidence measures distance from the learned boundary. Rotated points land far on the wrong side of it, where the network is sure and wrong. It has no notion of having left familiar ground.' },
  useExperiment() {
    const c = useColors();
    const r = useRuns({ kind: 'rotate' as 'rotate' | 'translate' | 'noise', seeds: 6 }, (s) => seedsOf(s.seeds).map((k) => ({ kind: 'shift' as const, shift: s.kind, amounts: AMOUNTS, config: config({ kind: 'moons', n: 1200, noise: 0.15, valFrac: 0.2, testFrac: 0.6, seed: k }, { hidden: [16, 16] }, { epochs: 120, lr: 0.01 }, k) })));
    const S = r.ran ?? r.s;
    const [a, setA] = useState(0.5);
    const got = r.out.filter((q): q is NonNullable<typeof q> => !!q);
    const band = (k: 'metric' | 'confidence') => meanBand(got.map((q) => ({ x: AMOUNTS, y: q[k] })));
    const acc = band('metric');
    const conf = band('confidence');
    const i = Math.round(a * 10);
    const scene = useMemo(() => {
      const ds = generate({ ...config({ kind: 'moons', n: 1200, noise: 0.15, valFrac: 0.2, testFrac: 0.6, seed: 1 }, {}).data, shift: a > 0 ? S.kind : 'none', shiftAmount: a });
      const v: PlotPoint[] = [];
      for (let q = 0; q < ds.n; q += 2) if (ds.split[q] === TRAIN || ds.split[q] > VAL) v.push({ x: ds.X[2 * q], y: ds.X[2 * q + 1], k: ds.y[q], faded: ds.split[q] === TRAIN, hollow: ds.split[q] !== TRAIN });
      return v;
    }, [a, S.kind]);
    return r.shell({
      work: plural(r.s.seeds, 'training run'),
      controls: <>
        <Select<'rotate' | 'translate' | 'noise'> label="What changes after training" value={r.s.kind} options={[{ value: 'rotate', label: 'Points rotate' }, { value: 'translate', label: 'Points move sideways' }, { value: 'noise', label: 'Measurements get noisier' }]} onChange={(kind) => r.set({ kind })} />
        <Slider label="Repeats with new data" value={r.s.seeds} min={2} max={16} int onChange={(seeds) => r.set({ seeds })} />
      </>,
      results: got.length === 0 ? null : <>
        <Panel w={7} title="Accuracy and confidence as the data shifts" note={`Average of ${got.length} networks with a 95% interval.`}>
          <LineChart height={300} xLabel="Strength of the shift" yLabel="Share" yDomain={[0, 1]} refs={[{ axis: 'x', at: a, label: 'shown' }]} onPick={(x) => setA(Math.round(x * 10) / 10)} series={[{ name: 'Accuracy', color: c.cat[4], x: acc.x, y: acc.y, band: acc.band, points: true }, { name: 'Average confidence', color: c.cat[3], x: conf.x, y: conf.y, band: conf.band, points: true }]} />
        </Panel>
        <Panel w={5} title="What the network now receives" note="Pale points are the training data. Hollow ones are the shifted test data.">
          <Slider label="Strength shown" value={a} min={0} max={1} step={0.1} onChange={setA} />
          <FieldPlot domain={{ x0: -4, x1: 4, y0: -4, y1: 4 }} K={2} points={scene} radius={2.6} axes={false} label="Training data and shifted test data" />
        </Panel>
      </>,
      observed: r.done && <p>With no shift, accuracy was {pct(acc.y[0])} and average confidence {pct(conf.y[0])}. At strength {AMOUNTS[i]}, accuracy was {pct(acc.y[i])} while confidence was still {pct(conf.y[i])}. The largest gap between the two was {pct(Math.max(...conf.y.map((v, k) => v - acc.y[k])))}.</p>,
    });
  },
  why: <><p>Training minimizes risk under the training distribution <Tex>p</Tex>. What matters later is risk under <Tex>q</Tex>:</p><Tex block>{'\\mathbb E_{q}[\\ell(f(x),y)]=\\mathbb E_{p}\\!\\left[\\frac{q(x,y)}{p(x,y)}\\,\\ell(f(x),y)\\right].'}</Tex><p>Where <Tex>p</Tex> puts almost no points but <Tex>q</Tex> puts many, the ratio explodes, and training says nothing about the loss there. A validation set drawn from <Tex>p</Tex> cannot reveal this.</p></>,
  general: <p>Some shifts are harmless, for example moving along the boundary. Nothing in the training data tells you which one you will meet. Collecting data from the new setting, or augmenting with changes you expect, is the usual remedy. The CNN lab shows the same effect when digits are moved by a few pixels.</p>,
  open: { label: 'Try other shifts', path: 'generalization', query: 'view=shift' },
};

const uncertainty: Lesson = {
  id: 'uncertainty', title: 'Uncertainty is not the same as error', about: 'A model can be honest about noise and still be blind to its own ignorance.',
  idea: <><p>There are two reasons to be unsure. The world may be noisy: repeat the measurement and it changes. Or the model may be ignorant: it has never seen data here.</p><p>The networks below predict a mean and a noise level for every input. Training several from different starts shows where they only guess.</p></>,
  predict: { q: 'Each network predicts its own noise level. What will that level do far away from the training data?', options: ['Grow, because the network knows it has no data there', 'Whatever the function happens to do when extended; it need not grow', 'Go to zero'], answer: 1, because: 'The noise output is just another function fitted where there was data. Nothing pins it down elsewhere. What does grow is the disagreement between networks.' },
  useExperiment() {
    const c = useColors();
    const mk = (s: { n: number; members: number }, k: number) => ({ ...config({ kind: 'heteroscedastic', n: s.n, noise: 0.35, valFrac: 0.4, testFrac: 0, seed: 1 }, { hidden: [24, 24], activation: 'relu', init: 'heNormal' }, { epochs: 300, lr: 0.005 }, k), loss: 'gaussianNLL' as const });
    const r = useRuns({ n: 300, members: 6 }, (s): SessionJob[] => seedsOf(s.members).map((k) => session(mk(s, k), { state: true })));
    const S = r.ran ?? r.s;
    const scene = useMemo(() => { const cfg = mk(S, 1).data; const ds = generate(cfg); let lo = Infinity, hi = -Infinity; for (const v of ds.y) { lo = Math.min(lo, v); hi = Math.max(hi, v); } return { ds, dom: { x0: -7, x1: 7, y0: lo - 2, y1: hi + 2 } }; }, [S.n]);
    const got = r.out.filter((q): q is SessionResult => !!q?.state);
    const M = useMemo(() => {
      if (!got.length) return null;
      const G = 200;
      const { dom, ds } = scene;
      const x = Array.from({ length: G }, (_, i) => dom.x0 + ((i + 0.5) / G) * (dom.x1 - dom.x0));
      // Each trained network, evaluated well beyond the range it was trained on.
      const base = new Session(mk(S, 1));
      const grid = base.prep.transform(Float64Array.from(x));
      const outs = got.map((q) => { base.trainer.setState(q.state!); return base.trainer.predict(grid); });
      const mu = x.map((_, i) => mean(outs.map((o) => o[2 * i])));
      const noise = x.map((_, i) => Math.sqrt(mean(outs.map((o) => Math.exp(o[2 * i + 1])))));
      const spread = x.map((_, i) => Math.sqrt(mean(outs.map((o) => (o[2 * i] - mu[i]) ** 2))));
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < ds.n; i++) if (ds.split[i] === TRAIN) { lo = Math.min(lo, ds.X[i]); hi = Math.max(hi, ds.X[i]); }
      // Coverage is counted at the new points themselves, not at the nearest place on the drawn curve.
      const { X: Xv, y: yv } = base.split(1);
      const n = yv.length;
      const at = got.map((q) => { base.trainer.setState(q.state!); return base.trainer.predict(Xv); });
      let inside = 0;
      for (let i = 0; i < n; i++) if (Math.abs(yv[i] - mean(at.map((o) => o[2 * i]))) < 1.96 * Math.sqrt(mean(at.map((o) => Math.exp(o[2 * i + 1]))))) inside++;
      const zone = (f: (v: number) => boolean, v: number[]) => mean(v.filter((_, i) => f(x[i])));
      const within = (v: number) => v >= lo && v <= hi;
      return { x, mu, noise, spread, cover: inside / n, n, lo, hi, in: { noise: zone(within, noise), spread: zone(within, spread) }, out: { noise: zone((v) => !within(v), noise), spread: zone((v) => !within(v), spread) } };
    }, [r.out, scene]);
    return r.shell({
      work: plural(r.s.members, 'network'),
      controls: <>
        <Slider label="Data points" value={r.s.n} min={40} max={800} step={20} int onChange={(n) => r.set({ n })} />
        <Slider label="Networks" value={r.s.members} min={2} max={12} int onChange={(members) => r.set({ members })} />
      </>,
      results: M && <>
        <Panel title="Predictions with both kinds of uncertainty" note="The inner band is the noise the networks predict, 1.96 standard deviations either side. The outer band adds their disagreement. There is no data left of −3 or right of 3.">
          <CurvePlot height={340} domain={scene.dom} label="Regression with predicted noise and ensemble spread" xName="x" yName="y"
            points={Array.from({ length: scene.ds.n }, (_, i) => ({ x: scene.ds.X[i], y: scene.ds.y[i], hollow: scene.ds.split[i] !== TRAIN }))}
            curves={[{ name: 'Average prediction', color: c.cat[0], x: M.x, y: M.mu, width: 2.4, bands: [{ half: M.x.map((_, i) => 1.96 * Math.hypot(M.noise[i], M.spread[i])), opacity: 0.16, color: c.cat[2] }, { half: M.noise.map((v) => 1.96 * v), opacity: 0.22 }] }]} />
        </Panel>
        <Panel title="The two parts, separately" note="Dashed lines mark where the training data ends.">
          <LineChart height={240} xLabel="x" yLabel="Standard deviation" refs={[{ axis: 'x', at: M.lo, label: 'first point' }, { axis: 'x', at: M.hi, label: 'last point' }]} series={[{ name: 'Predicted noise', color: c.cat[0], x: M.x, y: M.noise }, { name: 'Disagreement between networks', color: c.cat[2], x: M.x, y: M.spread }]} />
        </Panel>
      </>,
      observed: r.done && M && <p>Where there was data, the predicted noise covered {pct(M.cover)} of {M.n} new points, against a target of 95%. Outside that range, disagreement between networks was {(M.out.spread / M.in.spread).toFixed(1)} times as large as inside. The predicted noise simply continued its trend: {fmt(M.noise[0])} at the far left and {fmt(M.noise[M.noise.length - 1])} at the far right.</p>,
    });
  },
  why: <><p>The variance of a new observation splits into two parts, by the law of total variance over networks <Tex>{'\\theta'}</Tex>:</p><Tex block>{'\\operatorname{Var}(y\\mid x)=\\underbrace{\\mathbb E_\\theta[\\sigma_\\theta^2(x)]}_{\\text{noise}}+\\underbrace{\\operatorname{Var}_\\theta(\\mu_\\theta(x))}_{\\text{disagreement}}.'}</Tex><p>More data shrinks the second part and leaves the first alone. Raise the number of points and run again to check.</p></>,
  general: <p>A handful of networks from different starts is a rough stand-in for a proper posterior, and it can still agree on something wrong. Low uncertainty is not evidence of low error: a biased model can be certain. Coverage on held-out data checks the first part, and only where held-out data exists.</p>,
  open: { label: 'Explore both kinds in the probability lab', path: 'probability' },
};

export const BEYOND: Lesson[] = [position, attention, generative, regularization, shift, uncertainty];
