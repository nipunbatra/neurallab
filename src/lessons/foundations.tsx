import { useMemo } from 'react';
import { analyzeGraph, buildMlp, type Activation, type InitScheme } from '../nn/layers';
import type { SessionJob } from '../nn/jobs';
import { Session } from '../nn/session';
import { LineChart } from '../ui/charts';
import { Panel, Segmented, Select, Slider } from '../ui/controls';
import { fmt, int, pct, plural, sig } from '../ui/format';
import { Tex } from '../ui/math';
import { Strip } from '../ui/strip';
import { useColors } from '../ui/theme';
import { Picture, config, curve, mean, session, useRuns, type Lesson } from './kit';

const seedsOf = (n: number) => Array.from({ length: n }, (_, i) => i + 1);

const xor: Lesson = {
  id: 'xor', title: 'Why XOR needs nonlinear features', about: 'One straight line cannot do it. One extra feature can.',
  idea: <><p>In XOR, opposite corners share a class. A network without hidden layers draws a single straight line, so it must get at least one corner wrong.</p><p>There are two ways out. You can hand the network a feature that already solves the problem, or let a hidden layer find one.</p></>,
  predict: { q: 'Which of these can separate XOR?', options: ['Only a network with a hidden layer', 'A linear model given the product x₁x₂, or a network with a hidden layer', 'All of them, with enough training'], answer: 1, because: 'The product x₁x₂ is positive in two opposite corners and negative in the others, so in that feature the classes are separated by a single threshold. The model on top can stay linear.' },
  useExperiment() {
    const c = useColors();
    const build = (s: { noise: number; hidden: number; seeds: number }): SessionJob[] => [0, 1, 2].flatMap((m) => seedsOf(s.seeds).map((k) => session({
      ...config({ kind: 'xor', n: 300, noise: s.noise, seed: k }, { hidden: m === 2 ? [s.hidden] : [] }, { epochs: 150, lr: 0.03 }, k), features: m === 1 ? ['x1', 'x2', 'x1x2'] : ['x1', 'x2'],
    }, { field: k === 1 ? 60 : 0 })));
    const r = useRuns({ noise: 0.1, hidden: 4, seeds: 5 }, build);
    const S = r.ran ?? r.s;
    const names = ['A line in x₁, x₂', 'A line in x₁, x₂, x₁x₂', `${plural(S.hidden, 'hidden unit')}`];
    const of = (m: number) => r.out.slice(m * S.seeds, (m + 1) * S.seeds);
    const acc = (m: number) => of(m).map((q) => q?.final.valMetric ?? null);
    const avg = (m: number) => mean(acc(m).filter((v): v is number => v !== null));
    return r.shell({
      work: plural(3 * r.s.seeds, 'short training run'),
      controls: <>
        <Slider label="Noise" value={r.s.noise} min={0} max={0.6} step={0.05} onChange={(noise) => r.set({ noise })} />
        <Slider label="Hidden units" value={r.s.hidden} min={1} max={16} int onChange={(hidden) => r.set({ hidden })} />
        <Slider label="Repeats with new data" value={r.s.seeds} min={2} max={12} int onChange={(seeds) => r.set({ seeds })} />
      </>,
      results: <>
        <Panel title="What each model draws" note="First repeat. Filled points were trained on, hollow ones are for validation.">
          <div className="lesson-pics">{[0, 1, 2].map((m) => <figure key={m}><figcaption>{names[m]}</figcaption>{r.batch.jobs[m * S.seeds] && <Picture job={r.batch.jobs[m * S.seeds]} result={of(m)[0] ?? null} label={`Decision regions of ${names[m]}`} />}</figure>)}</div>
        </Panel>
        <Panel title="Validation accuracy in every repeat"><Strip axis="Validation accuracy" format={pct} domain={[0, 1.02]} rows={[0, 1, 2].map((m) => ({ key: names[m], label: names[m], color: c.cat[m === 0 ? 3 : m === 1 ? 1 : 0], values: acc(m) }))} /></Panel>
      </>,
      observed: r.done && <p>The plain line reached {pct(avg(0))} on average, the line with the product feature {pct(avg(1))}, and the network with {plural(S.hidden, 'hidden unit')} {pct(avg(2))}. {avg(2) < 0.95 ? `With so few units, some runs get stuck: the best one reached ${pct(Math.max(...(acc(2) as number[])))}.` : 'The hidden layer found its own useful features every time.'}</p>,
    });
  },
  why: <><p>Suppose a line <Tex>{'f(x)=w_1x_1+w_2x_2+b'}</Tex> were positive at (1, 1) and (−1, −1), and negative at (1, −1) and (−1, 1). Adding each pair gives</p><Tex block>{'\\begin{aligned}f(1,1)+f(-1,-1)&=2b>0,\\\\ f(1,-1)+f(-1,1)&=2b<0,\\end{aligned}'}</Tex><p>which cannot both hold. With the extra feature, <Tex>{'f(x)=x_1x_2'}</Tex> is enough. A hidden layer reaches the same end by bending the plane until the classes line up on two sides.</p></>,
  general: <p>No linear model can represent XOR, whatever the training. That a hidden layer can represent it does not promise that gradient descent finds it: with two or three units, some starts fail.</p>,
  open: { label: 'Try it in the playground', path: 'playground', config: config({ kind: 'xor', n: 300, noise: 0.1 }, { hidden: [4] }, { lr: 0.03 }) },
};

const outputs = 1;
const count = (hidden: number[]) => analyzeGraph(buildMlp({ inputDim: 2, hidden, outputDim: outputs, activation: 'relu' })).totalParams;
/** The width whose parameter count comes closest to the budget at this depth. */
export function widthFor(depth: number, budget: number): number {
  let best = 1;
  for (let w = 1; w <= 200; w++) if (Math.abs(count(new Array(depth).fill(w)) - budget) < Math.abs(count(new Array(depth).fill(best)) - budget)) best = w;
  return best;
}

const depth: Lesson = {
  id: 'depth', title: 'Why depth and width matter', about: 'Spend the same number of parameters on one wide layer or several narrow ones.',
  idea: <><p>More units in one layer give the network more pieces to build with. More layers let it build with the pieces it has already built.</p><p>To compare them fairly, the first part of the experiment holds the number of parameters fixed and only changes how they are stacked.</p></>,
  predict: { q: 'With the same number of parameters on the spirals, which has the lower validation error?', options: ['One wide hidden layer', 'Two or three narrower layers', 'They are the same, since the parameter count is the same'], answer: 1, because: 'Parameters are not interchangeable. A second layer reuses the folds made by the first, so a few narrow layers can make a more winding boundary than one wide layer of the same size.' },
  useExperiment() {
    const c = useColors();
    const widths = [2, 4, 8, 16, 32, 64];
    const depths = [1, 2, 3, 4];
    const mk = (s: { budget: number; act: Activation; seeds: number }, hidden: number[], k: number) => config({ kind: 'spirals', classes: 2, n: 500, noise: 0.1, seed: k }, { hidden, activation: s.act, init: s.act === 'relu' ? 'heNormal' : 'glorotUniform' }, { epochs: 150, lr: 0.01 }, k);
    const r = useRuns({ budget: 100, act: 'relu' as Activation, seeds: 6 }, (s): SessionJob[] => [
      ...depths.flatMap((d) => seedsOf(s.seeds).map((k) => session(mk(s, new Array(d).fill(widthFor(d, s.budget)), k), { field: k === 1 ? 60 : 0 }))),
      ...widths.flatMap((w) => seedsOf(s.seeds).map((k) => session(mk(s, [w], k)))),
    ]);
    const S = r.ran ?? r.s;
    const err = (i: number) => r.out.slice(i * S.seeds, (i + 1) * S.seeds).map((q) => (q ? 1 - q.final.valMetric : null));
    const avg = (i: number) => mean(err(i).filter((v): v is number => v !== null));
    const shape = (d: number) => new Array(d).fill(widthFor(d, S.budget)).join(', ');
    const best = r.done ? depths.reduce((a, b) => (avg(b - 1) < avg(a - 1) ? b : a)) : 1;
    return r.shell({
      work: plural(10 * r.s.seeds, 'training run'),
      controls: <>
        <Slider label="Parameters to spend" value={r.s.budget} min={40} max={1000} step={10} int onChange={(budget) => r.set({ budget })} hint="With very few, deep stacks become too narrow to work." />
        <Select<Activation> label="Activation" value={r.s.act} options={[{ value: 'relu', label: 'ReLU' }, { value: 'tanh', label: 'Tanh' }]} onChange={(act) => r.set({ act })} />
        <Slider label="Repeats with new data" value={r.s.seeds} min={2} max={10} int onChange={(seeds) => r.set({ seeds })} />
      </>,
      results: <>
        <Panel title="Same parameters, stacked differently" note={`Each network has as close to ${S.budget} parameters as whole units allow. Pictures show the first repeat.`}>
          <Strip axis="Validation error" format={pct} rows={depths.map((d, i) => ({ key: String(d), label: `${plural(d, 'layer')}: ${shape(d)}`, color: c.cat[0], values: err(i), note: `${int(count(new Array(d).fill(widthFor(d, S.budget))))} parameters` }))} />
          <div className="lesson-pics four">{depths.map((d, i) => <figure key={d}><figcaption>{plural(d, 'layer')}</figcaption>{r.batch.jobs[i * S.seeds] && <Picture job={r.batch.jobs[i * S.seeds]} result={r.out[i * S.seeds]} label={`Decision regions with ${plural(d, 'layer')}`} />}</figure>)}</div>
        </Panel>
        <Panel title="One layer, made wider" note="Here the number of parameters grows with the width.">
          <Strip axis="Validation error" format={pct} rows={widths.map((w, i) => ({ key: String(w), label: `${w} units, ${count([w])} parameters`, color: c.cat[2], values: err(depths.length + i) }))} />
        </Panel>
      </>,
      observed: r.done && <p>At about {S.budget} parameters, one layer had a validation error of {pct(avg(0))}. The best stack here had {plural(best, 'layer')}, at {pct(avg(best - 1))}. Widening a single layer from 2 to 64 units took the error from {pct(avg(4))} to {pct(avg(9))}, at {count([64])} parameters.</p>,
    });
  },
  why: <><p>A ReLU network is piecewise linear. One layer of <Tex>n</Tex> units folds the plane along <Tex>n</Tex> lines, which makes at most</p><Tex block>{'1+n+\\tbinom{n}{2}'}</Tex><p>regions. A second layer folds the already folded plane, so each of its lines cuts many regions at once. The number of possible pieces grows polynomially with width but exponentially with depth.</p></>,
  general: <p>Some functions need exponentially many units in a shallow network but few in a deep one. That is a statement about what can be represented. On smooth, easy data depth buys nothing. Squeezed too narrow, a deep stack does worse than one layer: spend 60 parameters and see. Very deep plain networks also become harder to train, which is the subject of the lesson on residual connections.</p>,
  open: { label: 'Try it in the playground', path: 'playground', config: config({ kind: 'spirals', classes: 2, n: 500, noise: 0.05 }, { hidden: [12, 12], activation: 'relu', init: 'heNormal' }, { lr: 0.01 }) },
};

interface InitS { layers: number; act: 'tanh' | 'relu'; seeds: number }
const inits = (act: string): { name: string; init: InitScheme; scale: number }[] => [
  { name: 'Far too small', init: 'lecunNormal', scale: 0.3 },
  { name: act === 'relu' ? 'He, made for ReLU' : 'Glorot, made for tanh', init: act === 'relu' ? 'heNormal' : 'glorotNormal', scale: 1 },
  { name: 'Far too large', init: 'lecunNormal', scale: 4 },
];
const init: Lesson = {
  id: 'initialization', title: 'Why initialization affects training', about: 'Follow a signal through a deep network before any training has happened.',
  idea: <><p>Before the first update, a network is a chain of random matrices. If each one shrinks its input a little, the signal has vanished by the last layer. If each one stretches it, the signal explodes or saturates.</p><p>The same happens to gradients on the way back.</p></>,
  predict: { q: 'The weights of a deep tanh network start about three times too small. What reaches the last layer?', options: ['A signal about three times smaller', 'A signal that shrinks by the same factor at every layer, so almost nothing', 'The same signal, since tanh rescales it'], answer: 1, because: 'The factor applies once per layer. Over ten layers, 0.3 becomes 0.3 to the tenth power, about 0.000006.' },
  useExperiment() {
    const c = useColors();
    const cols = [c.cat[4], c.cat[0], c.cat[3]];
    const mk = (s: InitS, i: number, k: number) => config({ kind: 'moons', n: 300, noise: 0.15 }, { hidden: new Array(s.layers).fill(16), activation: s.act, init: inits(s.act)[i].init, initScale: inits(s.act)[i].scale }, { epochs: 60, lr: 0.02, kind: 'sgd' }, k);
    const r = useRuns<InitS, SessionJob>({ layers: 10, act: 'tanh', seeds: 4 }, (s) => [0, 1, 2].flatMap((i) => seedsOf(s.seeds).map((k) => session(mk(s, i, k)))));
    const S = r.ran ?? r.s;
    const start = useMemo(() => (r.ran ? [0, 1, 2].map((i) => new Session(mk(r.ran!, i, 1)).snapshot(false, 8).stats.slice(0, -1)) : null), [r.ran]);
    const xs = Array.from({ length: S.layers }, (_, i) => i + 1);
    const L = inits(S.act);
    const of = (i: number) => r.out.slice(i * S.seeds, (i + 1) * S.seeds);
    const loss = (i: number) => mean(of(i).map((q) => q!.final.train));
    return r.shell({
      work: plural(3 * r.s.seeds, 'training run'),
      controls: <>
        <Slider label="Hidden layers" value={r.s.layers} min={2} max={16} int onChange={(layers) => r.set({ layers })} />
        <Segmented<'tanh' | 'relu'> label="Activation" fill value={r.s.act} onChange={(act) => r.set({ act })} options={[{ value: 'tanh', label: 'Tanh' }, { value: 'relu', label: 'ReLU' }]} />
        <Slider label="Random starts" value={r.s.seeds} min={2} max={10} int onChange={(seeds) => r.set({ seeds })} />
      </>,
      results: start && <>
        <Panel w={6} title="Signal going forward" note="Spread of each layer’s outputs before training."><LineChart height={250} logY xLabel="Hidden layer" yLabel="Standard deviation" series={L.map((q, i) => ({ name: q.name, color: cols[i], x: xs, y: start[i].map((l) => Math.max(l.outStd, 1e-30)), points: true }))} /></Panel>
        <Panel w={6} title="Gradient coming back" note="Size of the loss gradient at each layer’s output before training."><LineChart height={250} logY xLabel="Hidden layer" yLabel="Typical gradient" series={L.map((q, i) => ({ name: q.name, color: cols[i], x: xs, y: start[i].map((l) => Math.max(l.signal, 1e-30)), points: true }))} /></Panel>
        <Panel title="Training from each start" note={`Plain gradient descent, average of ${S.seeds} random starts with a 95% interval.`}><LineChart height={260} xLabel="Epoch" yLabel="Training loss" yDomain={[0, 1.2]} series={L.map((q, i) => { const m = curve(of(i)); return { name: q.name, color: cols[i], x: m.x, y: m.y, band: m.band }; })} /></Panel>
      </>,
      observed: r.done && start && <p>Before training, the last hidden layer of the network with small weights had outputs with a spread of {sig(start[0][S.layers - 1].outStd)}, against {sig(start[1][S.layers - 1].outStd)} for the matched start. After 60 epochs the average training losses were {fmt(loss(0))} from small weights, {fmt(loss(1))} from matched ones and {Number.isFinite(loss(2)) ? fmt(loss(2)) : 'no longer finite'} from large ones.</p>,
    });
  },
  why: <><p>For a layer with <Tex>n</Tex> inputs and independent weights of variance <Tex>{'\\sigma_w^2'}</Tex>, the variance of each pre-activation is</p><Tex block>{'\\operatorname{Var}(z)=n\\,\\sigma_w^2\\,\\mathbb{E}[x^2].'}</Tex><p>The signal keeps its size when <Tex>{'n\\sigma_w^2=1'}</Tex>. ReLU throws away half of it, so He initialization uses <Tex>{'n\\sigma_w^2=2'}</Tex>. Gradients follow the same rule with outputs in place of inputs, and Glorot averages the two conditions.</p></>,
  general: <p>The variance argument is exact only for random weights before training and for wide layers. Normalization layers, residual connections and adaptive optimizers all make networks less sensitive to it, but none of them makes any start safe.</p>,
  open: { label: 'Inspect the layers in the playground', path: 'playground', config: config({ kind: 'moons', n: 300, noise: 0.15 }, { hidden: new Array(8).fill(8), init: 'lecunNormal', initScale: 0.3 }, { lr: 0.02, kind: 'sgd' }) },
};

const residual: Lesson = {
  id: 'residual', title: 'Why residual connections help', about: 'Train a very deep network with and without shortcuts.',
  idea: <><p>A deeper network can represent everything a shallower one can: the extra layers only have to copy their input. In practice, plain deep networks often train worse, because copying is surprisingly hard to learn.</p><p>A residual connection adds each layer’s input to its output. Doing nothing then becomes the easy starting point, and the gradient gets a direct path back.</p></>,
  predict: { q: 'Two networks have 20 hidden layers and exactly the same parameters. One adds each layer’s input to its output. After the same training, which has the lower training loss?', options: ['The plain one, because it is less constrained', 'The one with shortcuts', 'Neither: the parameters are the same'], answer: 1, because: 'This is a difference in optimization. The shortcuts add no parameters, but they change which functions are easy to reach from a random start.' },
  useExperiment() {
    const c = useColors();
    interface S { layers: number; act: 'tanh' | 'relu'; seeds: number }
    const mk = (s: S, res: boolean, k: number) => config({ kind: 'spirals', classes: 2, n: 400, noise: 0.05 }, { hidden: new Array(s.layers).fill(12), activation: s.act, init: s.act === 'relu' ? 'heNormal' : 'glorotNormal', initScale: res ? 0.5 : 1, residual: res }, { epochs: 100, lr: 0.003 }, k);
    const r = useRuns<S, SessionJob>({ layers: 20, act: 'relu', seeds: 5 }, (s) => [false, true].flatMap((q) => seedsOf(s.seeds).map((k) => session(mk(s, q, k)))));
    const s = r.ran ?? r.s;
    const start = useMemo(() => (r.ran ? [false, true].map((q) => new Session(mk(r.ran!, q, 1)).snapshot(false, 8).stats.slice(0, -1).filter((l) => /^h\d+$/.test(l.id))) : null), [r.ran]);
    const of = (i: number) => r.out.slice(i * s.seeds, (i + 1) * s.seeds);
    const names = ['Plain', 'With residual connections'];
    const cols = [c.cat[3], c.cat[0]];
    return r.shell({
      work: plural(2 * r.s.seeds, 'training run'),
      controls: <>
        <Slider label="Hidden layers" value={r.s.layers} min={3} max={30} int onChange={(layers) => r.set({ layers })} />
        <Segmented<'tanh' | 'relu'> label="Activation" fill value={r.s.act} onChange={(act) => r.set({ act })} options={[{ value: 'relu', label: 'ReLU' }, { value: 'tanh', label: 'Tanh' }]} />
        <Slider label="Random starts" value={r.s.seeds} min={2} max={10} int onChange={(seeds) => r.set({ seeds })} />
      </>,
      results: start && <>
        <Panel w={7} title="Training loss" note={`Average of ${s.seeds} random starts with a 95% interval.`}><LineChart height={280} xLabel="Epoch" yLabel="Training loss" yDomain={[0, 0.9]} series={names.map((name, i) => { const m = curve(of(i)); return { name, color: cols[i], x: m.x, y: m.y, band: m.band }; })} /></Panel>
        <Panel w={5} title="Gradient at each layer before training"><LineChart height={280} logY xLabel="Hidden layer" yLabel="Typical gradient" series={names.map((name, i) => ({ name, color: cols[i], x: start[i].map((_, k) => k + 1), y: start[i].map((l) => Math.max(l.signal, 1e-30)), points: true }))} /></Panel>
        <Panel title="Final training loss, start by start"><Strip axis="Training loss" format={(v) => fmt(v)} rows={names.map((name, i) => ({ key: name, label: name, color: cols[i], values: of(i).map((q) => q?.final.train ?? null) }))} /></Panel>
      </>,
      observed: r.done && <p>With {s.layers} layers, the plain network ended at an average training loss of {fmt(mean(of(0).map((q) => q!.final.train)))} and the residual one at {fmt(mean(of(1).map((q) => q!.final.train)))}. Validation accuracy was {pct(mean(of(0).map((q) => q!.final.valMetric)))} against {pct(mean(of(1).map((q) => q!.final.valMetric)))}. A loss of 0.693 is what a network earns by always answering 50%.</p>,
    });
  },
  why: <><p>With <Tex>{'h_{l+1}=h_l+F_l(h_l)'}</Tex>, the chain rule through all layers gives</p><Tex block>{'\\frac{\\partial\\mathcal L}{\\partial h_0}=\\frac{\\partial\\mathcal L}{\\partial h_L}\\prod_{l}\\left(I+\\frac{\\partial F_l}{\\partial h_l}\\right).'}</Tex><p>Expanding the product leaves a term with no layer Jacobians in it at all: the gradient at the output, handed straight back. A plain network has only the product of all Jacobians, which shrinks or grows with depth.</p><p className="small muted">The residual network starts with weights half the usual size. Without that, adding every layer’s output would make the signal grow with depth.</p></>,
  general: <p>Shortcuts help optimization. They do not add capacity, and in shallow networks they make little difference: lower the number of layers and run it again. Good initialization and normalization address part of the same problem.</p>,
  open: { label: 'Wire one yourself in the architecture lab', path: 'architecture' },
};

const rate: Lesson = {
  id: 'learning-rate', title: 'Learning rates that are too high or too low', about: 'There is a sharp edge between converging and blowing up, and you can compute where it is.',
  idea: <><p>Gradient descent takes a step against the slope. The learning rate scales the step. Too small wastes time. Too large jumps past the bottom to somewhere steeper than before.</p><p>On a parabola, the edge between the two is exact. On a network it is not, but the same picture appears.</p></>,
  predict: { q: 'The loss is 5x², starting at x = 1, with learning rate 0.25. What does gradient descent do?', options: ['Reaches the bottom in one step', 'Crawls slowly downhill', 'Jumps from side to side, further out each time'], answer: 2, because: 'The slope is 10x, so each step maps x to x − 2.5x = −1.5x. The sign flips and the distance grows by half every step. Any rate above 2/10 = 0.2 does this.' },
  useExperiment() {
    const c = useColors();
    const rates = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10];
    const r = useRuns({ lr: 0.25, curvature: 10, seeds: 3, momentum: false }, (s): SessionJob[] => rates.flatMap((lr) => seedsOf(s.seeds).map((k) => session(config({ kind: 'moons', n: 300, noise: 0.15 }, { hidden: [12, 12] }, { epochs: 60, lr, kind: s.momentum ? 'momentum' : 'sgd' }, k)))));
    const s = r.s;
    // The parabola is cheap, so it follows the sliders immediately.
    const path = (lr: number) => { const x = [1]; for (let i = 0; i < 25; i++) x.push(x[i] - lr * s.curvature * x[i]); return x; };
    const edge = 2 / s.curvature;
    // A diverging path soon leaves any useful scale, so only its first steps are drawn.
    const all = path(s.lr);
    const x = s.lr > edge ? all.slice(0, Math.max(5, all.findIndex((v) => Math.abs(v) > 12) + 1 || all.length)) : all;
    const S = r.ran ?? r.s;
    const of = (i: number) => r.out.slice(i * S.seeds, (i + 1) * S.seeds);
    const val = (i: number) => of(i).map((q) => (q && !q.diverged && Number.isFinite(q.final.train) ? q.final.train : null));
    const ok = rates.map((_, i) => val(i).filter((v): v is number => v !== null));
    const best = r.done ? rates.reduce((a, _, i) => (ok[i].length === S.seeds && (ok[a].length < S.seeds || mean(ok[i]) < mean(ok[a])) ? i : a), 0) : 0;
    return r.shell({
      work: plural(rates.length * r.s.seeds, 'training run'),
      controls: <>
        <Slider label="Learning rate on the parabola" value={s.lr} min={0.005} max={0.5} log onChange={(lr) => r.set({ lr })} />
        <Slider label="Curvature of the parabola" value={s.curvature} min={1} max={30} step={0.5} onChange={(curvature) => r.set({ curvature })} />
        <Segmented<'sgd' | 'momentum'> label="Optimizer for the network" fill value={s.momentum ? 'momentum' : 'sgd'} onChange={(v) => r.set({ momentum: v === 'momentum' })} options={[{ value: 'sgd', label: 'Plain' }, { value: 'momentum', label: 'Momentum' }]} />
        <Slider label="Random starts" value={s.seeds} min={2} max={8} int onChange={(seeds) => r.set({ seeds })} />
      </>,
      results: <>
        <Panel w={6} title="On a parabola" note={`Each step multiplies x by 1 − ${fmt(s.lr)} × ${s.curvature} = ${fmt(1 - s.lr * s.curvature)}. The edge is at 2 ÷ ${s.curvature} = ${fmt(edge)}.`}>
          <LineChart height={270} xLabel="Step" yLabel="Distance from the bottom, x" yDomain={s.lr > edge ? undefined : [-1.2, 1.2]} refs={[{ axis: 'y', at: 0, label: 'bottom' }]} series={[{ name: s.lr > edge ? 'Diverges' : s.lr > 1 / s.curvature ? 'Overshoots, but settles' : 'Slides down one side', color: s.lr > edge ? c.cat[3] : c.cat[0], x: x.map((_, i) => i), y: x, points: true }]} />
        </Panel>
        <Panel w={6} title="On a network" note={`Training loss after 60 epochs on two moons, ${plural(S.seeds, 'random start')} at each rate.`}>
          <LineChart height={270} logX xLabel="Learning rate" yLabel="Final training loss" yDomain={[0, 1]} series={[{ name: S.momentum ? 'Momentum' : 'Plain gradient descent', color: c.cat[0], x: rates.filter((_, i) => ok[i].length), y: rates.map((_, i) => ok[i]).filter((v) => v.length).map(mean), points: true }]} />
          {rates.some((_, i) => of(i).some((q) => q && (q.diverged || !Number.isFinite(q.final.train)))) && <p className="small muted">Diverged: {rates.filter((_, i) => of(i).some((q) => q && (q.diverged || !Number.isFinite(q.final.train)))).map((v, i) => `${i ? ', ' : ''}${v}`)}.</p>}
        </Panel>
      </>,
      observed: r.done && <p>The network’s best rate here was {rates[best]}, with a final training loss of {fmt(mean(ok[best]))}. At {rates[0]} it had only reached {fmt(mean(ok[0]))}, and at {rates[rates.length - 1]} it {ok[rates.length - 1].length === S.seeds ? `ended at ${fmt(mean(ok[rates.length - 1]))}` : 'diverged from at least one start'}.</p>,
    });
  },
  why: <><p>On <Tex>{'\\tfrac{\\lambda}{2}x^2'}</Tex> one step gives <Tex>{'x_{t+1}=(1-\\eta\\lambda)\\,x_t'}</Tex>, so</p><Tex block>{'|1-\\eta\\lambda|<1\\iff 0<\\eta<\\frac{2}{\\lambda}.'}</Tex><p>With several directions, the steepest one sets the limit, <Tex>{'\\eta<2/\\lambda_{\\max}'}</Tex>, while the flattest one sets the pace. Their ratio, the condition number, is why badly scaled problems are slow at any rate.</p></>,
  general: <p>The 2/λ rule is exact for quadratics. A network’s curvature changes as it trains, and large rates are often seen to steer training towards flatter regions, so the best rate has to be found by trying. Momentum and adaptive methods move the edge but do not remove it.</p>,
  open: { label: 'Compare optimizers on more surfaces', path: 'optimization' },
};

const batch: Lesson = {
  id: 'batch-size', title: 'Batch size and noisy gradients', about: 'A batch is an opinion poll. See how the error falls with its size.',
  idea: <><p>The true gradient averages over every training example. A batch averages over a few, so it points roughly the right way, with some error.</p><p>Here you freeze a partly trained network, draw thousands of random batches, and measure how far their gradients land from the true one.</p></>,
  predict: { q: 'You make the batch four times larger. What happens to the typical error of its gradient?', options: ['It falls to a quarter', 'It falls to a half', 'It does not change on average'], answer: 1, because: 'Errors of averages shrink with the square root of the sample size. Four times the work buys half the error.' },
  useExperiment() {
    const c = useColors();
    const sizes = [1, 2, 4, 8, 16, 32, 64, 128, 240];
    const train = [1, 8, 64, 240];
    const base = (batchSize: number, k: number) => config({ kind: 'moons', n: 400, noise: 0.25 }, { hidden: [12, 12] }, { epochs: 40, lr: 0.05, kind: 'sgd', batchSize }, k);
    const r = useRuns({ warmup: 5, draws: 300 }, (s) => [{ kind: 'noise' as const, config: base(32, 1), warmup: s.warmup, sizes, draws: s.draws }, ...train.map((b) => session(base(b, 1)))]);
    const N = r.out[0] as import('./jobs').NoiseOutput | null;
    const T = r.out.slice(1) as (import('../nn/jobs').SessionResult | null)[];
    const cols = [c.cat[3], c.cat[1], c.cat[0], c.cat[2]];
    return r.shell({
      work: `${int(r.s.draws * sizes.length)} batch gradients and ${train.length} training runs`,
      controls: <>
        <Slider label="Epochs before measuring" value={r.s.warmup} min={0} max={40} int onChange={(warmup) => r.set({ warmup })} />
        <Slider label="Random batches of each size" value={r.s.draws} min={50} max={1000} step={50} int onChange={(draws) => r.set({ draws })} />
      </>,
      results: <>
        <Panel w={7} title="Error of a batch gradient" note="Typical distance from the full gradient, as a multiple of the full gradient’s length.">
          {N ? <LineChart height={290} logX logY xLabel="Batch size" yLabel="Relative error" series={[{ name: 'Measured', color: c.cat[0], x: sizes.slice(0, -1), y: N.error.slice(0, -1), points: true }, { name: 'Predicted from single examples', color: c.ink, dash: true, x: sizes.slice(0, -1), y: N.theory.slice(0, -1) }]} /> : <p className="small muted">Measuring.</p>}
          {N && <p className="small muted">With all {N.n} examples in one batch the error is zero, which a logarithmic axis cannot show.</p>}
        </Panel>
        <Panel w={5} title="How often a batch points downhill" note="Share of batches within 90° of the full gradient.">
          {N && <LineChart height={290} logX xLabel="Batch size" yLabel="Share of batches" yDomain={[0.4, 1]} series={[{ name: 'Downhill', color: c.cat[2], x: sizes, y: N.downhill, points: true }]} />}
        </Panel>
        <Panel title="The same learning rate at four batch sizes" note="Plain gradient descent at rate 0.05. Every epoch visits every example once, whatever the batch size.">
          <LineChart height={260} xLabel="Epoch" yLabel="Training loss" yDomain={[0, 0.8]} series={train.map((b, i) => ({ name: b === 240 ? 'All 240' : `Batches of ${b}`, color: cols[i], x: T[i]?.history.map((h) => h.epoch) ?? [], y: T[i]?.history.map((h) => h.train) ?? [] }))} />
        </Panel>
      </>,
      observed: N && r.done && <p>Going from 4 to 16 examples cut the error from {fmt(N.error[2])} to {fmt(N.error[4])} times the gradient’s length, a factor of {(N.error[2] / N.error[4]).toFixed(2)}. Even single examples pointed downhill {pct(N.downhill[0])} of the time. In 40 epochs, batches of 1 made {int(T[0]!.steps)} updates and reached a loss of {fmt(T[0]!.final.train)}, while full batches made {T[3]!.steps} and reached {fmt(T[3]!.final.train)}.</p>,
    });
  },
  why: <><p>Let <Tex>{'S^2'}</Tex> be the spread of single-example gradients around the full gradient <Tex>g</Tex>. For a batch of <Tex>B</Tex> drawn without repeats from <Tex>N</Tex> examples,</p><Tex block>{'\\mathbb E\\,\\lVert g_B-g\\rVert^2=\\frac{S^2}{B}\\left(1-\\frac BN\\right).'}</Tex><p>The square root of this is the dashed line. It uses only single-example gradients, and still predicts the error at every batch size.</p></>,
  general: <p>The formula holds for any network at fixed weights. How batch size affects the final result is a different question. It depends on the learning rate, the schedule and the training time, so compare batch sizes only after tuning the rate for each.</p>,
  open: { label: 'Step through single batches in the playground', path: 'playground', config: base1() },
};
function base1() { return config({ kind: 'moons', n: 400, noise: 0.25 }, { hidden: [12, 12] }, { lr: 0.05, kind: 'sgd', batchSize: 8 }); }

export const FOUNDATIONS: Lesson[] = [xor, depth, init, residual, rate, batch];
