import { useEffect, useMemo, useState } from 'react';
import { meanStd } from '../../engine/metrics';
import { toRun } from '../../experiments/record';
import { PARAMS, cost, paramOf, parseValues, plan, valueLabel, type Axis, type Param, type Trial } from '../../experiments/sweep';
import { useBatch } from '../../lib/jobs';
import type { SessionJob } from '../../nn/jobs';
import type { LabConfig } from '../../nn/session';
import { useExperiments } from '../../store/experiments';
import { describe, usePlayground } from '../../store/playground';
import { go } from '../../lib/router';
import { Button, Check, Group, Lab, Level, Note, Panel, Progress, Segmented, Select, Slider, toast } from '../../ui/controls';
import { compact, fmt, int, pct, plural, sig } from '../../ui/format';
import { Heatmap, ScaleKey } from '../../ui/plots';
import { Strip } from '../../ui/strip';
import { useColors } from '../../ui/theme';

interface Draft { param: string; text: string; picks: string[] }
const draft = (p: Param): Draft => ({ param: p.id, text: p.choices ? '' : p.defaults.join(', '), picks: p.choices ? (p.defaults as string[]) : [] });
const read = (d: Draft) => { const p = paramOf(d.param); return p.choices ? { values: d.picks, error: d.picks.length ? '' : 'Tick at least one option.' } : parseValues(p, d.text); };

export function Sweep({ tabs, onSaved }: { tabs: React.ReactNode; onSaved(group: string): void }) {
  const base = usePlayground((s) => s.config);
  const c = useColors();
  const usable = PARAMS.filter((p) => !p.applies || p.applies(base));
  const [axes, setAxes] = useState<Draft[]>([draft(paramOf('lr')), draft(paramOf('width'))]);
  const [seeds, setSeeds] = useState(3);
  const [mode, setMode] = useState<'grid' | 'random'>('grid');
  const [samples, setSamples] = useState(10);
  const [budget, setBudget] = useState(60);
  const [epochs, setEpochs] = useState(Math.min(base.train.epochs, 200));
  const [resample, setResample] = useState(false);
  const batch = useBatch<SessionJob>();
  const [done, setDone] = useState<{ axes: Axis[]; trials: Trial[]; base: LabConfig; stopped: boolean; group: string } | null>(null);
  const [saved, setSaved] = useState(false);
  useEffect(() => { setAxes((a) => { const k = a.filter((d) => usable.some((p) => p.id === d.param)); return k.length ? k : [draft(paramOf('lr'))]; }); }, [base.graph, base.data.kind]);

  const parsed = axes.map(read);
  const bad = parsed.some((p) => p.error);
  const start: LabConfig = useMemo(() => ({ ...base, train: { ...base.train, epochs } }), [base, epochs]);
  const ready: Axis[] = axes.map((a, i) => ({ param: a.param, values: parsed[i].values }));
  const trials = useMemo(() => (bad ? [] : plan(start, ready, seeds, { random: mode === 'random' ? samples : undefined, resample })), [JSON.stringify(ready), seeds, mode, samples, resample, start, bad]);
  const macs = useMemo(() => { const seen = new Map<number, number>(); for (const t of trials) if (!seen.has(t.cell)) seen.set(t.cell, cost(t.config)); return trials.reduce((s, t) => s + seen.get(t.cell)!, 0); }, [trials]);

  const run = () => {
    const group = `${ready.map((a) => paramOf(a.param).label).join(' × ')}, ${new Date().toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}`;
    setDone({ axes: ready, trials, base: start, stopped: false, group });
    setSaved(false);
    void batch.run(trials.map((t) => ({ kind: 'session', config: t.config, state: true, points: 120 })), { budgetMs: budget * 1000 });
  };
  const D = done;
  const cells = useMemo(() => {
    if (!D) return [];
    const m = new Map<number, { values: Trial['values']; val: (number | null)[]; metric: number[]; trials: number[] }>();
    D.trials.forEach((t, i) => {
      const q = m.get(t.cell) ?? { values: t.values, val: [], metric: [], trials: [] };
      const r = batch.results[i];
      q.val.push(r ? (r.diverged || !Number.isFinite(r.final.val) ? Infinity : r.final.val) : null);
      if (r) { q.metric.push(r.final.valMetric); q.trials.push(i); }
      m.set(t.cell, q);
    });
    return [...m.values()].map((q) => { const ok = q.val.filter((v): v is number => v !== null); const div = ok.filter((v) => !Number.isFinite(v)).length; return { ...q, n: ok.length, div, s: ok.length && !div ? meanStd(ok) : null, m: q.metric.length ? meanStd(q.metric) : null }; });
  }, [D, batch.results]);
  const rank = cells.filter((q) => q.s).sort((a, b) => a.s!.mean - b.s!.mean);
  const best = rank[0];
  const finished = batch.results.filter(Boolean).length;
  const cls = usePlayground((s) => s.info?.task) === 'classification';
  const name = (v: Trial['values']) => Object.entries(v).map(([k, q]) => `${paramOf(k).label.toLowerCase()} ${valueLabel(paramOf(k), q)}`).join(', ');

  const saveAll = async () => {
    const save = useExperiments.getState().save;
    let n = 0;
    for (let i = 0; i < D!.trials.length; i++) { const r = batch.results[i]; if (!r) continue; const t = D!.trials[i]; await save(toRun(t.config, r, { group: D!.group, name: `${name(t.values)}, seed ${t.config.seed}` })); n++; }
    setSaved(true);
    toast(`Saved ${plural(n, 'run')}.`);
    onSaved(D!.group);
  };

  return (
    <Lab title="Experiments" lead="Vary one or two settings, repeat each with several seeds, and stop when the time budget runs out. Sweeps choose by validation loss and never touch the test set."
      controls={<>
        <Group title="Starting point"><p className="small">{describe(base)}</p><p className="small muted">Everything you do not vary stays as it is in the playground.</p><Button size="sm" onClick={() => go('playground')}>Change it</Button></Group>
        <Group title="What to vary">
          {axes.map((a, i) => {
            const p = paramOf(a.param);
            const set = (d: Partial<Draft>) => setAxes(axes.map((q, j) => (j === i ? { ...q, ...d } : q)));
            return (
              <div key={i} className="stack tight">
                <Select label={i === 0 ? 'First setting' : 'Second setting'} value={a.param} onChange={(id) => setAxes(axes.map((q, j) => (j === i ? draft(paramOf(id)) : q)))} options={usable.filter((q) => q.id === a.param || !axes.some((d) => d.param === q.id)).map((q) => ({ value: q.id, label: q.label }))} />
                {p.choices ? p.choices.map((o) => <Check key={o.value} label={o.label} checked={a.picks.includes(o.value)} onChange={(v) => set({ picks: v ? [...a.picks, o.value] : a.picks.filter((q) => q !== o.value) })} />)
                  : <div className="field"><label htmlFor={`vals-${i}`}>Values, separated by commas</label><input id={`vals-${i}`} className="text" value={a.text} aria-invalid={!!parsed[i].error} onChange={(e) => set({ text: e.target.value })} /></div>}
                {parsed[i].error && <Note kind="bad">{parsed[i].error}</Note>}
              </div>
            );
          })}
          {axes.length < 2 ? <Button size="sm" onClick={() => setAxes([...axes, draft(usable.find((p) => !axes.some((a) => a.param === p.id))!)])}>Vary a second setting</Button> : <Button size="sm" onClick={() => setAxes(axes.slice(0, 1))}>Vary only one setting</Button>}
        </Group>
        <Group title="Budget">
          <Slider label="Seeds for each setting" value={seeds} min={1} max={20} int onChange={setSeeds} />
          <Slider label="Epochs in each run" value={epochs} min={5} max={2000} int log onChange={setEpochs} />
          <Slider label="Time limit" value={budget} min={5} max={600} log int onChange={setBudget} format={(v) => (v < 90 ? `${v} s` : `${(v / 60).toFixed(1)} min`)} />
          <Segmented<'grid' | 'random'> label="Search" fill value={mode} onChange={setMode} options={[{ value: 'grid', label: 'Full grid' }, { value: 'random', label: 'Random sample' }]} />
          {mode === 'random' && <Slider label="Combinations to try" value={samples} min={1} max={50} int onChange={setSamples} />}
          <Level from="advanced"><Check label="Draw new data for each seed" checked={resample} onChange={setResample} /></Level>
          <p className="small muted">{plural(trials.length, 'run')}, about {compact(macs)} multiply-adds.</p>
          <Button variant="primary" disabled={bad || batch.running || !trials.length} onClick={run}>Start the sweep</Button>
        </Group>
      </>}>
      {tabs}
      {batch.running && <Progress value={batch.progress} label={`${finished} of ${batch.jobs.length} runs`} onStop={batch.stop} />}
      {batch.error && <Note kind="bad">{batch.error}</Note>}
      {!D ? <Panel title="Ready when you are"><p>The sweep below will train {plural(trials.length, 'network')}, several at once, on your processor. Results appear as they finish, and one seed of every combination runs before any second seed.</p></Panel> : <>
        {!batch.running && finished < D.trials.length && <Note kind="warn">{finished} of {D.trials.length} runs finished before the {batch.jobs.length === D.trials.length ? 'budget ran out or you stopped it' : 'sweep ended'}. Raise the time limit to complete the grid.</Note>}
        <Panel title="Validation loss" note={D.axes.length === 2 ? `Mean over seeds. Lower, and lighter, is better.` : 'Lower is better.'} w={7}>
          {D.axes.length === 2 ? grid() : <Strip axis="Validation loss" format={(v) => fmt(v)} rows={cells.map((q, i) => ({ key: String(i), label: valueLabel(paramOf(D.axes[0].param), q.values[D.axes[0].param]) + (q.div ? ' (diverged)' : ''), color: q === best ? c.cat[4] : c.cat[0], values: q.val.map((v) => (v === null || !Number.isFinite(v) ? null : v)) }))} />}
        </Panel>
        <Panel title="Best settings so far" w={5} note="Ranked by mean validation loss.">
          <div className="scroll-x"><table className="data"><thead><tr><th />{D.axes.map((a) => <th key={a.param} className="n">{paramOf(a.param).short}</th>)}<th className="n">Loss</th><th className="n">{cls ? 'Accuracy' : 'RMSE'}</th></tr></thead>
            <tbody>{rank.slice(0, 8).map((q, i) => <tr key={i}><td>{i + 1}</td>{D.axes.map((a) => <td key={a.param} className="n">{valueLabel(paramOf(a.param), q.values[a.param])}</td>)}<td className="n">{sig(q.s!.mean)}{Number.isFinite(q.s!.ci95) && <span className="muted"> ± {sig(q.s!.ci95, 1)}</span>}</td><td className="n">{cls ? pct(q.m!.mean) : fmt(q.m!.mean)}</td></tr>)}</tbody></table></div>
          {best && rank[1] && Number.isFinite(best.s!.ci95) && best.s!.mean + best.s!.ci95 > rank[1].s!.mean && <p className="small muted" style={{ marginTop: 8 }}>The top two overlap, so {seeds} seeds cannot separate them.</p>}
          {cells.some((q) => q.div) && <p className="small muted">{plural(cells.filter((q) => q.div).length, 'setting')} diverged and {cells.filter((q) => q.div).length === 1 ? 'is' : 'are'} left out.</p>}
          <div className="row tight" style={{ marginTop: 12 }}>
            <Button variant="primary" disabled={!best || batch.running} onClick={() => { const i = best.trials.reduce((a, b) => (batch.results[a]!.final.val <= batch.results[b]!.final.val ? a : b)); usePlayground.getState().configure(structuredClone(D.trials[i].config), { state: batch.results[i]!.state }); go('playground'); }}>Open the best in the playground</Button>
            <Button disabled={!finished || batch.running || saved} onClick={saveAll}>Save {plural(finished, 'run')}</Button>
          </div>
          <p className="small muted" style={{ marginTop: 8 }}>The winner’s validation loss is a little lucky, because it was picked for being low. Open its test set once for a fair estimate.</p>
        </Panel>
      </>}
    </Lab>
  );

  function grid() {
    const [a, b] = D!.axes;
    const data = new Float64Array(a.values.length * b.values.length).fill(NaN);
    for (const q of cells) if (q.s) data[b.values.indexOf(q.values[b.param]) * a.values.length + a.values.indexOf(q.values[a.param])] = Math.log10(q.s.mean);
    const ok = [...data].filter(Number.isFinite);
    const at = best && ([b.values.indexOf(best.values[b.param]), a.values.indexOf(best.values[a.param])] as [number, number]);
    return <>
      <p className="small muted">Across: {paramOf(a.param).label.toLowerCase()}. Down: {paramOf(b.param).label.toLowerCase()}. The outlined cell is the best.</p>
      <Heatmap data={data} rows={b.values.length} cols={a.values.length} kind="sequential" min={ok.length ? Math.min(...ok) : 0} max={ok.length ? Math.max(...ok) : 1} maxCell={92} minCell={44} showValues rowLabels colLabels rowName={(i) => valueLabel(paramOf(b.param), b.values[i])} colName={(j) => valueLabel(paramOf(a.param), a.values[j])} format={(v) => (Number.isFinite(v) ? sig(10 ** v) : 'no result')} selected={at ?? null} label="Mean validation loss for each pair of settings" />
      {ok.length > 1 && <ScaleKey kind="sequential" lo={sig(10 ** Math.min(...ok))} hi={`${sig(10 ** Math.max(...ok))}, on a log scale`} />}
      <p className="small muted">{int(finished)} runs finished. A dash marks combinations without a usable result.</p>
    </>;
  }
}
