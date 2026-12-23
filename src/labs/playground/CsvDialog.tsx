import { useMemo, useState } from 'react';
import { guessTask, isNumericColumn, parseCsv, tableToConfig, type Table } from '../../data/csv';
import { defaultData, type Task } from '../../data/tabular';
import { usePlayground } from '../../store/playground';
import { Button, Modal, Note, Segmented, Select } from '../../ui/controls';
import { plural } from '../../ui/format';

export function CsvDialog({ open, onClose }: { open: boolean; onClose(): void }) {
  const patch = usePlayground((s) => s.patch);
  const [table, setTable] = useState<Table | null>(null);
  const [name, setName] = useState('');
  const [target, setTarget] = useState(0);
  const [inputs, setInputs] = useState<number[]>([]);
  const [task, setTask] = useState<Task>('classification');
  const [error, setError] = useState<string | null>(null);
  const numeric = useMemo(() => (table ? table.header.map((_, j) => isNumericColumn(table, j)) : []), [table]);

  const load = (text: string, file: string) => {
    try {
      const t = parseCsv(text);
      if (t.header.length < 2) throw new Error('The file needs at least two columns: one input and one target.');
      if (t.rows.length > 5000) t.rows = t.rows.slice(0, 5000);
      const y = t.header.length - 1;
      setTable(t);
      setName(file);
      setTarget(y);
      setTask(guessTask(t, y));
      setInputs(t.header.map((_, j) => j).filter((j) => j !== y && isNumericColumn(t, j)).slice(0, 12));
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const use = () => {
    try {
      const data = tableToConfig(table!, inputs, target, task, { ...defaultData });
      patch((c) => ({ ...c, data, features: ['x1', 'x2'], scaler: 'standard' }));
      onClose();
    } catch (e) {
      setError((e as Error).message);
    }
  };
  return (
    <Modal open={open} title="Import a CSV file" onClose={onClose}>
      <div className="stack">
        <p className="muted">The file is read inside this browser and is not uploaded anywhere.</p>
        <div
          className="note" style={{ justifyContent: 'center', padding: '1.2rem', border: '1.5px dashed var(--line-strong)' }}
          onDragOver={(e) => e.preventDefault()} onDrop={async (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) load(await f.text(), f.name); }}
        >
          <label className="btn">Choose a file<input type="file" accept=".csv,.tsv,.txt,text/csv" className="sr" onChange={async (e) => { const f = e.target.files?.[0]; if (f) load(await f.text(), f.name); }} /></label>
          <span className="muted">{table ? `${name}: ${plural(table.rows.length, 'row')}, ${plural(table.header.length, 'column')}` : 'or drop one here'}</span>
        </div>
        {table && <>
          <Select label="Predict" value={target} options={table.header.map((h, j) => ({ value: j, label: h }))} onChange={(j) => { setTarget(j); setTask(guessTask(table, j)); setInputs((i) => i.filter((k) => k !== j)); }} />
          <Segmented<Task> label="Task" value={task} onChange={setTask} options={[{ value: 'classification', label: 'As classes' }, { value: 'regression', label: 'As a number' }]} />
          <div className="field">
            <span className="label">From these columns</span>
            <div className="chips">{table.header.map((h, j) => j !== target && (
              <button key={j} type="button" className="chip" disabled={!numeric[j]} style={{ opacity: numeric[j] ? 1 : 0.45 }} title={numeric[j] ? undefined : 'Has empty or non-numeric cells'} aria-pressed={inputs.includes(j)} onClick={() => setInputs((i) => (i.includes(j) ? i.filter((k) => k !== j) : [...i, j]))}>{h}</button>
            ))}</div>
            <span className="hint">Plots show the first two inputs you choose, with the others held at their training mean.</span>
          </div>
          <div className="scroll-x"><table className="data"><thead><tr>{table.header.map((h, j) => <th key={j}>{h}</th>)}</tr></thead><tbody>{table.rows.slice(0, 4).map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j}>{v}</td>)}</tr>)}</tbody></table></div>
        </>}
        {error && <Note kind="bad">{error}</Note>}
        <div className="row"><Button variant="primary" disabled={!table} onClick={use}>Use this data</Button><Button onClick={onClose}>Cancel</Button></div>
      </div>
    </Modal>
  );
}
