import { useEffect, useMemo, useRef, useState } from 'react';
import { meanStd } from '../../engine/metrics';
import { differences, recipeKey } from '../../experiments/sweep';
import { CONFIG_FORMAT } from '../../export/ExportDialog';
import { go } from '../../lib/router';
import type { HistoryPoint } from '../../nn/session';
import { checkConfig } from '../../nn/validate';
import { exportJson, useExperiments, type Checkpoint, type Run } from '../../store/experiments';
import { usePlayground } from '../../store/playground';
import { LineChart } from '../../ui/charts';
import { Button, Group, Lab, Modal, Note, Panel, Segmented, Select, download, toast } from '../../ui/controls';
import { duration, fmt, int, pct, plural } from '../../ui/format';
import { Strip } from '../../ui/strip';
import { useColors } from '../../ui/theme';

type Metric = 'val' | 'train' | 'valMetric' | 'trainMetric' | 'gradNorm' | 'lr';
const METRICS: { value: Metric; label: string }[] = [
  { value: 'val', label: 'Validation loss' }, { value: 'train', label: 'Training loss' }, { value: 'valMetric', label: 'Validation accuracy or RMSE' }, { value: 'trainMetric', label: 'Training accuracy or RMSE' }, { value: 'gradNorm', label: 'Gradient norm' }, { value: 'lr', label: 'Learning rate' },
];
type SortKey = 'createdAt' | 'name' | 'params' | 'val' | 'metric' | 'epochs' | 'durationMs' | 'seed';
const value = (r: Run, k: SortKey): number | string => (k === 'val' ? r.final.val : k === 'metric' ? (r.task === 'classification' ? 1 - r.final.valMetric : r.final.valMetric) : r[k]);
export const metricText = (r: Pick<Run, 'task'>, v: number | undefined): string => (v === undefined ? '–' : r.task === 'classification' ? pct(v) : fmt(v));

export function openRun(r: Run, c?: Checkpoint): void {
  const k = c ?? r.checkpoints[r.checkpoints.length - 1];
  usePlayground.getState().configure(structuredClone(r.config), { state: k?.state, history: k && r.history, frozen: k?.frozen, ablated: k?.ablated });
  go('playground');
}

export function Runs({ tabs, group, setGroup }: { tabs: React.ReactNode; group: string | null; setGroup(g: string | null): void }) {
  const { runs, loaded, persistent, save, remove, importJson } = useExperiments();
  const c = useColors();
  const [sel, setSel] = useState<string[]>([]);
  const [find, setFind] = useState('');
  const [sort, setSort] = useState<{ k: SortKey; down: boolean }>({ k: 'createdAt', down: true });
  const [metric, setMetric] = useState<Metric>('val');
  const [axis, setAxis] = useState<'epoch' | 'step'>('epoch');
  const [ask, setAsk] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const file = useRef<HTMLInputElement>(null);

  const groups = [...new Set(runs.map((r) => r.group).filter((g): g is string => !!g))];
  const list = useMemo(() => {
    const q = find.toLowerCase();
    const v = runs.filter((r) => (!group || r.group === group) && (!q || `${r.name} ${r.dataset} ${r.architecture} ${r.group ?? ''} ${r.note ?? ''}`.toLowerCase().includes(q)));
    return v.sort((a, b) => { const x = value(a, sort.k), y = value(b, sort.k); const d = typeof x === 'number' ? (Number.isFinite(x) ? x : 1e300) - (Number.isFinite(y as number) ? (y as number) : 1e300) : x.localeCompare(String(y)); return sort.down ? -d : d; });
  }, [runs, group, find, sort]);
  const chosen = sel.map((id) => runs.find((r) => r.id === id)).filter((r): r is Run => !!r);
  const shown = chosen.slice(0, 6);
  useEffect(() => { if (group) setSel(runs.filter((r) => r.group === group).slice(0, 6).map((r) => r.id)); }, [group]);
  const diff = shown.length > 1 ? differences(shown.map((r) => r.config)) : [];
  const recipes = useMemo(() => {
    const m = new Map<string, Run[]>();
    for (const r of list) { const k = recipeKey(r.config); m.set(k, [...(m.get(k) ?? []), r]); }
    return [...m.values()].filter((v) => v.length > 1);
  }, [list]);

  const take = async (text: string) => {
    setError('');
    try {
      const j = JSON.parse(text) as { format?: string; config?: unknown };
      if (j.format === CONFIG_FORMAT) { usePlayground.getState().configure(checkConfig(j.config)); toast('Configuration loaded.'); go('playground'); return; }
      const n = await importJson(text);
      toast(`Imported ${plural(n, 'run')}.`);
    } catch (e) { setError(e instanceof SyntaxError ? 'This file is not valid JSON.' : (e as Error).message); }
  };
  const examples = async () => {
    setBusy(true);
    try { await take(await (await fetch(`${import.meta.env.BASE_URL}examples/experiments.json`)).text()); } catch { setError('The example file could not be loaded.'); }
    setBusy(false);
  };
  const Head = ({ k, children, n }: { k: SortKey; children: string; n?: boolean }) => (
    <th className={n ? 'n' : ''} aria-sort={sort.k === k ? (sort.down ? 'descending' : 'ascending') : 'none'}><button type="button" className="linkish" onClick={() => setSort({ k, down: sort.k === k ? !sort.down : k === 'createdAt' })}>{children}{sort.k === k ? (sort.down ? ' ↓' : ' ↑') : ''}</button></th>
  );

  return (
    <Lab title="Experiments" lead="Every saved run keeps its full configuration, curves, seed and weights. Everything stays in this browser until you export it."
      controls={<>
        <Group title="Bring in">
          <input ref={file} type="file" accept=".json,application/json" className="sr" aria-label="Import a JSON file" onChange={async (e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) await take(await f.text()); }} />
          <Button icon="up" onClick={() => file.current?.click()}>Import JSON</Button>
          <Button onClick={examples} disabled={busy}>Load example experiments</Button>
          {error && <Note kind="bad">{error}</Note>}
        </Group>
        <Group title="Take out">
          <Button icon="down" disabled={!runs.length} onClick={() => download('neurallab-experiments.json', exportJson(chosen.length ? chosen : list), 'application/json')}>{chosen.length ? `Export ${plural(chosen.length, 'selected run')}` : 'Export all shown'}</Button>
          <Button disabled={!chosen.length} onClick={() => setAsk(true)}>Delete selected</Button>
        </Group>
        <Group title="Find">
          <div className="field"><label htmlFor="find-run">Name, data or network</label><input id="find-run" className="text" value={find} onChange={(e) => setFind(e.target.value)} /></div>
          {groups.length > 0 && <Select label="Group" value={group ?? ''} onChange={(g) => setGroup(g || null)} options={[{ value: '', label: 'All runs' }, ...groups.map((g) => ({ value: g, label: g }))]} />}
        </Group>
      </>}>
      {tabs}
      {!persistent && <Note kind="warn">This browser is blocking local storage, so runs will disappear when you close the page. Export anything you want to keep.</Note>}
      {loaded && runs.length === 0 ? (
        <Panel title="No saved runs yet"><p>Train a network in the playground and press “Save run”, start a sweep, or load the examples to see how comparison works.</p><div className="row tight"><Button variant="primary" onClick={() => go('playground')}>Open the playground</Button><Button onClick={() => go('experiments', 'view=sweep')}>Set up a sweep</Button><Button onClick={examples} disabled={busy}>Load example experiments</Button></div></Panel>
      ) : (
        <Panel title={plural(list.length, 'run')} note="Tick up to six to compare. Click a column to sort." actions={sel.length > 0 && <Button size="sm" onClick={() => setSel([])}>Clear selection</Button>}>
          <div className="scroll-x" style={{ maxHeight: 440, overflowY: 'auto' }}>
            <table className="data runs">
              <thead><tr><th><span className="sr">Compare</span></th><Head k="name">Name</Head><th>Data</th><th>Network</th><Head k="params" n>Parameters</Head><Head k="metric" n>Validation</Head><Head k="val" n>Loss</Head><Head k="epochs" n>Epochs</Head><Head k="durationMs" n>Time</Head><Head k="seed" n>Seed</Head><Head k="createdAt">Saved</Head><th /></tr></thead>
              <tbody>{list.map((r) => (
                <tr key={r.id} aria-selected={sel.includes(r.id)}>
                  <td><input type="checkbox" aria-label={`Compare ${r.name}`} checked={sel.includes(r.id)} onChange={(e) => setSel(e.target.checked ? [...sel, r.id] : sel.filter((q) => q !== r.id))} /></td>
                  <td>{shown.some((q) => q.id === r.id) && <i className="swatch" style={{ background: c.cat[shown.findIndex((q) => q.id === r.id)] }} />}{r.name}{r.testOpenedAt !== null && r.testOpenedAt !== undefined && <span className="muted small"> test opened at epoch {r.testOpenedAt}</span>}</td>
                  <td>{r.dataset}</td><td>{r.architecture}</td><td className="n">{int(r.params)}</td><td className="n">{metricText(r, r.final.valMetric)}</td><td className="n">{fmt(r.final.val)}</td><td className="n">{int(r.epochs)}</td><td className="n">{duration(r.durationMs)}</td><td className="n">{r.seed}</td><td>{new Date(r.createdAt).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}</td>
                  <td><Button size="sm" onClick={() => openRun(r)}>Open</Button></td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </Panel>
      )}
      {shown.length > 0 && <>
        <Panel title="Curves, aligned" note={chosen.length > 6 ? `Showing the first six of ${chosen.length} selected.` : undefined} actions={<div className="row tight"><Select<Metric> label="Metric" hideLabel value={metric} onChange={setMetric} options={METRICS} /><Segmented<'epoch' | 'step'> label="Align by" value={axis} onChange={setAxis} options={[{ value: 'epoch', label: 'Epochs' }, { value: 'step', label: 'Steps' }]} /></div>}>
          <LineChart height={300} logY={metric !== 'valMetric' && metric !== 'trainMetric'} xLabel={axis === 'epoch' ? 'Epoch' : 'Optimizer step'} yLabel={METRICS.find((m) => m.value === metric)!.label}
            series={shown.map((r, i) => ({ name: label(r, shown), color: c.cat[i], x: r.history.map((h) => h[axis]), y: r.history.map((h: HistoryPoint) => h[metric]) }))} />
        </Panel>
        {diff.length > 0 && <Panel title="What differs" w={6}><div className="scroll-x"><table className="data"><thead><tr><th>Setting</th>{shown.map((r, i) => <th key={r.id} className="n"><i className="swatch" style={{ background: c.cat[i] }} />{i + 1}</th>)}</tr></thead><tbody>{diff.map((d) => <tr key={d.path}><td>{d.path}</td>{d.values.map((v, i) => <td key={i} className="n">{v}</td>)}</tr>)}</tbody></table></div></Panel>}
        <Panel title="Outcomes" w={6}><div className="scroll-x"><table className="data"><thead><tr><th>Run</th><th className="n">Training</th><th className="n">Validation</th><th className="n">Test</th><th className="n">Parameters</th></tr></thead><tbody>{shown.map((r, i) => <tr key={r.id}><td><i className="swatch" style={{ background: c.cat[i] }} />{label(r, shown)}</td><td className="n">{metricText(r, r.final.trainMetric)}</td><td className="n">{metricText(r, r.final.valMetric)}</td><td className="n">{r.final.testMetric === undefined ? <span className="muted">sealed</span> : <>{metricText(r, r.final.testMetric)}{(r.testLooks ?? 1) > 1 && <span className="muted"> (look {r.testLooks})</span>}</>}</td><td className="n">{int(r.params)}</td></tr>)}</tbody></table></div></Panel>
        {shown.length === 1 && <Detail run={shown[0]} onNote={(note) => save({ ...shown[0], note })} onName={(name) => save({ ...shown[0], name })} />}
      </>}
      {recipes.length > 0 && <Panel title="Repeated seeds" note="Runs that share every setting except their seeds, grouped. Differences inside a row are pure chance.">
        <Strip axis={recipes.every((r) => r[0].task === 'classification') ? 'Validation error rate' : 'Validation loss'} format={(v) => (recipes.every((r) => r[0].task === 'classification') ? pct(v) : fmt(v))}
          rows={recipes.slice(0, 16).map((rs) => ({ key: rs[0].id, label: rs[0].name.replace(/, seed \d+$/, ''), color: c.cat[0], values: rs.map((r) => (recipes.every((q) => q[0].task === 'classification') ? 1 - r.final.valMetric : r.final.val)) }))} />
        {recipes.length > 16 && <p className="small muted">Showing 16 of {recipes.length} groups. The best mean is {fmt(Math.min(...recipes.map((rs) => meanStd(rs.map((r) => r.final.val)).mean)))}.</p>}
      </Panel>}
      <Modal open={ask} title={`Delete ${plural(chosen.length, 'run')}?`} onClose={() => setAsk(false)}>
        <p>This removes them from this browser, including their saved weights. Export them first if you might need them.</p>
        <div className="row tight"><Button variant="primary" onClick={async () => { await remove(chosen.map((r) => r.id)); setSel([]); setAsk(false); toast('Deleted.'); }}>Delete</Button><Button onClick={() => setAsk(false)}>Keep them</Button></div>
      </Modal>
    </Lab>
  );
}

const label = (r: Run, all: Run[]) => (all.filter((q) => q.name === r.name).length > 1 ? `${all.indexOf(r) + 1}. ${r.name}` : r.name);

function Detail({ run: r, onNote, onName }: { run: Run; onNote(v: string): void; onName(v: string): void }) {
  const [note, setNote] = useState(r.note ?? '');
  const [name, setName] = useState(r.name);
  useEffect(() => { setNote(r.note ?? ''); setName(r.name); }, [r.id]);
  return (
    <Panel title="About this run" w={6}>
      <div className="stack">
        <div className="field"><label htmlFor="run-name">Name</label><input id="run-name" className="text" value={name} onChange={(e) => setName(e.target.value)} onBlur={() => name.trim() && name !== r.name && onName(name.trim())} /></div>
        <div className="field"><label htmlFor="run-note">Notes</label><textarea id="run-note" className="text" rows={3} value={note} onChange={(e) => setNote(e.target.value)} onBlur={() => note !== (r.note ?? '') && onNote(note)} /></div>
        <table className="data"><tbody>
          <tr><td>Engine</td><td>{r.engine}</td></tr><tr><td>Optimizer</td><td>{r.config.train.optimizer.kind}, learning rate {r.config.train.optimizer.lr}, batch {r.config.train.batchSize}</td></tr>
          <tr><td>Seeds</td><td>data {r.config.data.seed}, weights {r.config.seed}, shuffling {r.config.train.seed}</td></tr>{r.message && <tr><td>Ended</td><td>{r.message}</td></tr>}
        </tbody></table>
        {r.checkpoints.length > 0 && <><b className="small">Checkpoints</b>{r.checkpoints.map((k) => <div key={k.id} className="row between"><span>{k.name}, validation loss {fmt(k.val)}</span><Button size="sm" onClick={() => openRun(r, k)}>Open in the playground</Button></div>)}</>}
      </div>
    </Panel>
  );
}
