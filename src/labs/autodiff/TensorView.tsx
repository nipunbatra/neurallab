import { useMemo, useState } from 'react';
import { runDemo, type TensorDemo } from '../../autodiff/tensor-demo';
import { Button, Group, Lab, Panel, Slider, Stats } from '../../ui/controls';
import { fmt } from '../../ui/format';
import { Tex } from '../../ui/math';
import { Heatmap, ScaleKey } from '../../ui/plots';

const ORDER = ['X', 'W1', 'b1', 'Z1', 'H', 'W2', 'b2', 'Z2', 'L'];

export function TensorView({ tabs }: { tabs: React.ReactNode }) {
  const [shape, setShape] = useState({ n: 5, d: 3, h: 4, k: 2 });
  const [seed, setSeed] = useState(3);
  const [step, setStep] = useState(8);
  const [cell, setCell] = useState<{ key: string; r: number; c: number }>({ key: 'W1', r: 0, c: 0 });
  const demo = useMemo(() => runDemo(shape, seed), [shape, seed]);
  const S = demo.steps;
  const back = Math.max(0, step - S.length);
  const seen = new Set(['X', 'W1', 'b1', 'W2', 'b2', ...S.slice(0, step).map((s) => s.out)]);
  const graded = new Set(back > 0 ? ['L', ...S.slice(S.length - back + 0).flatMap((s) => s.backward.map((b) => b.to))] : []);
  const cur = step === 0 ? null : step <= S.length ? { s: S[step - 1], dir: 'f' as const } : { s: S[S.length - back], dir: 'b' as const };
  const set = (p: Partial<typeof shape>) => { setShape({ ...shape, ...p }); setCell({ key: 'W1', r: 0, c: 0 }); };

  return (
    <Lab title="Backpropagation" lead="The same chain rule, applied to whole matrices. A batch of examples goes through a two-layer network, and every gradient has the shape of the thing it belongs to."
      controls={<>
        <Group title="Shapes">
          <Slider label="Examples in the batch" value={shape.n} min={2} max={8} int onChange={(n) => set({ n })} />
          <Slider label="Inputs" value={shape.d} min={1} max={6} int onChange={(d) => set({ d })} />
          <Slider label="Hidden units" value={shape.h} min={1} max={8} int onChange={(h) => set({ h })} />
          <Slider label="Classes" value={shape.k} min={2} max={5} int onChange={(k) => set({ k })} />
          <Slider label="Seed" value={seed} min={1} max={99} int onChange={setSeed} />
        </Group>
      </>}>
      <div>{tabs}</div>
      <Panel title="One batch, forwards and back" note="Upper tile: values. Lower tile, beside the violet bar: gradient of the loss with respect to those values. The data X needs none. Click any gradient cell of W₁ or W₂ to see where it comes from."
        actions={<>
          <Button size="sm" disabled={step === 0} onClick={() => setStep(0)}>Start</Button>
          <Button size="sm" disabled={step === 0} onClick={() => setStep(step - 1)}>Back</Button>
          <Button size="sm" variant="primary" disabled={step >= S.length * 2} onClick={() => setStep(step + 1)}>Next operation</Button>
          <Button size="sm" disabled={step >= S.length * 2} onClick={() => setStep(S.length * 2)}>Finish</Button>
        </>}>
        <div className="tensor-row">
          {ORDER.map((key) => {
            const t = demo.nodes[key];
            const on = cur && (cur.s.out === key || (cur.dir === 'f' ? cur.s.inputs.includes(key) : cur.s.backward.some((b) => b.to === key)));
            const maxCell = 20;
            return (
              <div key={key} className="tensor-tile" data-on={!!on}>
                <div className="small"><b>{t.name}</b> <span className="muted">{key === 'L' ? 'scalar' : `${t.shape[0]} × ${t.shape[1]}`}</span></div>
                <div style={{ width: Math.max(44, t.shape[1] * maxCell), marginLeft: key === 'X' ? 0 : 8 }}>
                  {seen.has(key) ? (key === 'L' ? <div className="tensor-num">{fmt(t.data[0])}</div> : <Heatmap data={t.data} rows={t.shape[0]} cols={t.shape[1]} maxCell={maxCell} label={`Values of ${t.name}`} />) : <Blank r={t.shape[0]} c={t.shape[1]} s={maxCell} />}
                </div>
                {key !== 'X' && <div style={{ width: Math.max(44, t.shape[1] * maxCell), marginTop: 6 }} className="tensor-grad">
                  {graded.has(key) ? (key === 'L' ? <div className="tensor-num">1</div> : (
                    <Heatmap data={t.grad} rows={t.shape[0]} cols={t.shape[1]} maxCell={maxCell} label={`Gradient of ${t.name}`} selected={cell.key === key ? [cell.r, cell.c] : null} onPick={key === 'W1' || key === 'W2' ? (r, c) => setCell({ key, r, c }) : undefined} />
                  )) : <Blank r={t.shape[0]} c={t.shape[1]} s={maxCell} />}
                </div>}
              </div>
            );
          })}
        </div>
        <div className="ad-say">
          {!cur ? <p>Press Next operation to begin.</p> : cur.dir === 'f' ? <><p>{cur.s.title}, forward</p><Tex block>{cur.s.forward}</Tex></> : (
            <><p>{cur.s.title}, backward. A bar marks the gradient of the loss, so <Tex>{'\\bar Z = \\partial L / \\partial Z'}</Tex>.</p>{cur.s.backward.map((b) => <Tex key={b.to} block>{b.tex}</Tex>)}</>
          )}
        </div>
        <ScaleKey lo="negative" hi="positive" />
      </Panel>
      <Panel title={`One entry of the gradient of ${demo.nodes[cell.key].name}`} w={7} note="A weight touches every example in the batch, so its gradient is a sum over examples.">
        <Entry demo={demo} cell={cell} shape={shape} seed={seed} />
      </Panel>
      <Panel title="Loss for this batch" w={5}>
        <Stats items={[{ label: 'Cross-entropy', value: fmt(demo.nodes.L.data[0], 4) }, { label: 'Uniform guess', value: fmt(Math.log(shape.k), 4) }]} />
        <div className="scroll-x" style={{ marginTop: 10 }}><table className="data"><thead><tr><th>Example</th><th>Label</th><th className="n">Probability of the label</th></tr></thead>
          <tbody>{demo.y.map((y, i) => <tr key={i}><td>{i + 1}</td><td>{'ABCDE'[y]}</td><td className="n">{fmt(demo.probs[i * shape.k + y])}</td></tr>)}</tbody></table></div>
      </Panel>
    </Lab>
  );
}

const Blank = ({ r, c, s }: { r: number; c: number; s: number }) => <div style={{ width: c * s, height: r * s, border: '1px dashed var(--line-strong)', borderRadius: 3 }} />;

function Entry({ demo, cell, shape, seed }: { demo: TensorDemo; cell: { key: string; r: number; c: number }; shape: { n: number; d: number; h: number; k: number }; seed: number }) {
  const W = demo.nodes[cell.key];
  const A = demo.nodes[cell.key === 'W1' ? 'X' : 'H'];
  const Z = demo.nodes[cell.key === 'W1' ? 'Z1' : 'Z2'];
  const r = Math.min(cell.r, W.shape[0] - 1);
  const c = Math.min(cell.c, W.shape[1] - 1);
  const idx = r * W.shape[1] + c;
  const h = 1e-5;
  const at = (v: number) => runDemo(shape, seed, { key: cell.key, index: idx, value: v }).nodes.L.data[0];
  const fd = (at(W.data[idx] + h) - at(W.data[idx] - h)) / (2 * h);
  const terms = Array.from({ length: demo.n }, (_, n) => ({ a: A.data[n * A.shape[1] + r], z: Z.grad[n * Z.shape[1] + c] }));
  return (
    <div className="stack">
      <Tex block>{`\\bar ${cell.key[0]}_{${cell.key[1]}}[${r + 1},${c + 1}] = \\sum_n ${cell.key === 'W1' ? 'X' : 'H'}[n,${r + 1}]\\;\\bar Z_{${cell.key[1]}}[n,${c + 1}]`}</Tex>
      <div className="scroll-x"><table className="data">
        <thead><tr><th>Example n</th><th className="n">{A.name}[n, {r + 1}]</th><th className="n">Gradient of {Z.name}[n, {c + 1}]</th><th className="n">Product</th></tr></thead>
        <tbody>{terms.map((t, i) => <tr key={i}><td>{i + 1}</td><td className="n">{fmt(t.a)}</td><td className="n">{fmt(t.z, 4)}</td><td className="n">{fmt(t.a * t.z, 4)}</td></tr>)}
          <tr><td colSpan={3}><b>Sum, by hand from this table</b></td><td className="n"><b>{fmt(terms.reduce((s, t) => s + t.a * t.z, 0), 6)}</b></td></tr>
          <tr><td colSpan={3}>Engine’s backward pass</td><td className="n">{fmt(W.grad[idx], 6)}</td></tr>
          <tr><td colSpan={3}>Finite difference, h = 10⁻⁵</td><td className="n">{fmt(fd, 6)}</td></tr></tbody>
      </table></div>
    </div>
  );
}
