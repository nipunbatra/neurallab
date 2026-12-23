import { useEffect, useRef, useState } from 'react';
import { TOLERANCE, BACKENDS, runBackendChecks, type BackendReport } from '../../nn/tf/client';
import type { Group, Outcome } from '../../verify/checks';
import { Button, Icon, Lab, Note, Panel, Stats, download } from '../../ui/controls';
import { duration, fmt, plural, sig } from '../../ui/format';
import './verification.css';

const GROUPS: Record<Group, { title: string; note: string }> = {
  gradients: { title: 'Backpropagation against finite differences', note: 'Every input and parameter is nudged by a tiny amount, and the change in the output is compared with the gradient from backpropagation.' },
  pytorch: { title: 'Against PyTorch', note: 'The same weights and inputs give the same outputs, gradients and updates. PyTorch ran beforehand in 64-bit precision and its answers are stored with the app.' },
  sklearn: { title: 'Classical methods against scikit-learn and NumPy', note: 'Fitted on the same data, compared at points neither has seen.' },
  training: { title: 'Training and data handling', note: 'Real training sessions, run here twice or more and compared.' },
  shapes: { title: 'Shapes and parameter counts', note: 'What the architecture editor announces, compared with the tensors that are really created.' },
};
const COLUMNS: Group[][] = [['gradients', 'shapes'], ['pytorch', 'sklearn', 'training']];

export default function Verification() {
  const [out, setOut] = useState<Outcome[]>([]);
  const [total, setTotal] = useState(0);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [backends, setBackends] = useState<BackendReport[]>([]);
  const [checking, setChecking] = useState(false);
  const [backendError, setBackendError] = useState<string | null>(null);
  const worker = useRef<Worker | null>(null);
  const abort = useRef<AbortController | null>(null);

  const run = () => {
    worker.current?.terminate();
    setOut([]); setError(null); setRunning(true);
    const w = new Worker(new URL('../../workers/verify.worker.ts', import.meta.url), { type: 'module' });
    worker.current = w;
    w.onmessage = (e: MessageEvent<{ total?: number; outcome?: Outcome; done?: boolean }>) => {
      if (e.data.total) setTotal(e.data.total);
      if (e.data.outcome) { const o = e.data.outcome; setOut((v) => [...v, o]); }
      if (e.data.done) { setRunning(false); w.terminate(); }
    };
    w.onerror = (e) => { setRunning(false); setError(e.message || 'The checks could not start.'); };
    w.postMessage(null);
  };
  useEffect(() => { run(); return () => { worker.current?.terminate(); abort.current?.abort(); }; }, []);

  const check = () => {
    abort.current?.abort();
    const a = new AbortController();
    abort.current = a;
    setBackends([]); setBackendError(null); setChecking(true);
    runBackendChecks((r) => setBackends((v) => [...v, r]), a.signal).catch((e: Error) => setBackendError(e.message)).finally(() => { if (abort.current === a) setChecking(false); });
  };

  const failed = out.filter((o) => !o.ok);
  const finished = !running && out.length > 0 && out.length === total;
  const report = () => download('neurallab-verification.json', JSON.stringify({ app: 'NeuralLab', made: new Date().toISOString(), browser: navigator.userAgent, processors: navigator.hardwareConcurrency, checks: out, backends }, null, 2), 'application/json');

  return (
    <Lab title="Verification" lead="The numbers in this app are computed, so they can be checked. These checks run on your device, now."
      toolbar={<><Button size="sm" onClick={report} disabled={!finished}>Download report</Button><Button size="sm" variant="primary" disabled={running} onClick={run}>{running ? 'Checking' : 'Run again'}</Button></>}>
      <Panel title={error ? 'The checks could not run' : failed.length ? `${plural(failed.length, 'check')} failed` : finished ? `All ${total} checks passed` : 'Checking'}>
        {error ? <Note kind="bad">{error}</Note> : <Stats items={[
          { label: 'Checks run', value: `${out.length} of ${total || '…'}` },
          { label: 'Failed', value: String(failed.length) },
          { label: 'Largest gradient error', value: out.length ? sig(Math.max(0, ...out.filter((o) => o.group === 'gradients' && o.error !== null).map((o) => o.error!))) : '–' },
          { label: 'Time', value: duration(out.reduce((s, o) => s + o.ms, 0)) },
        ]} />}
        <p className="small muted" style={{ marginTop: '0.6rem' }}>Errors are the largest absolute difference in any single number, divided by the reference value when that is larger than 1. The project’s test suite runs these same checks and several hundred more.</p>
      </Panel>
      <div className="verify-cols">{COLUMNS.map((col) => <div key={col[0]}>{col.map((id) => { const g = GROUPS[id]; return <Results key={id} title={g.title} note={g.note} rows={out.filter((o) => o.group === id)} />; })}</div>)}</div>
      <Panel title="Accelerated backends on this device" note={`The convolution lab, and image networks in the architecture lab, can train on faster backends with 32-bit numbers. Each one first repeats a small training run of the reference engine, and is refused if any relative error exceeds ${TOLERANCE}.`} actions={<Button size="sm" disabled={checking} onClick={check}>{checking ? 'Checking' : backends.length ? 'Check again' : 'Check the backends'}</Button>}>
        {backendError && <Note kind="bad">{backendError}</Note>}
        {(backends.length > 0 || checking) && <div className="scroll-x"><table className="data">
          <thead><tr><th>Backend</th><th>Runs on</th><th className="n">Outputs</th><th className="n">Gradients</th><th className="n">Three Adam steps</th><th className="n">Time per step</th><th>Verdict</th></tr></thead>
          <tbody>{BACKENDS.map((b) => {
            const r = backends.find((q) => q.name === b.value);
            const done = r?.available;
            return <tr key={b.value}><td>{b.label}</td><td>{!r ? (checking ? 'Checking' : '–') : !done ? '–' : r.renderer ? `${r.renderer}${r.software ? ', emulated on the processor' : ''}` : b.unit}{done && <span className="muted">, {r.precision}</span>}</td>
              <td className="n">{done ? sig(r.forwardError) : '–'}</td><td className="n">{done ? sig(r.gradientError) : '–'}</td><td className="n">{done ? sig(r.updateError) : '–'}</td><td className="n">{done ? `${fmt(r.msPerStep)} ms` : '–'}</td>
              <td>{r && <span className="verdict" data-ok={r.accepted}><Icon name={r.accepted ? 'check' : 'warn'} />{r.accepted ? 'Accepted' : r.reason ?? 'Refused'}</span>}</td></tr>;
          })}</tbody></table></div>}
        <p className="small muted">Results depend on the device. Graphics processors add numbers in a different order and with fewer digits, so long training runs drift apart from the reference even when every single step is right. Compare averages over seeds, not the last digits of one run. The playground, the lessons and most labs use the 64-bit reference engine and repeat exactly.</p>
      </Panel>
      <Panel title="Data and software in this app">
        <ul className="plain-list">
          <li><b>Handwritten digits.</b> 7,000 images chosen from MNIST by Yann LeCun, Corinna Cortes and Christopher Burges, shared under CC BY-SA 3.0.</li>
          <li><b>Household electricity.</b> Hourly means for 2009, computed from “Individual household electric power consumption” by Georges Hebrail and Alice Berard, UCI Machine Learning Repository, CC BY 4.0.</li>
          <li><b>Karate club.</b> The friendship network recorded by Wayne Zachary in 1977.</li>
          <li><b>Practice text and synthetic data.</b> Written or generated for this project.</li>
          <li><b>Software.</b> React, TensorFlow.js (accelerated image networks only), KaTeX, umap-js, Zustand and idb-keyval. The typeface is Atkinson Hyperlegible Next.</li>
        </ul>
      </Panel>
    </Lab>
  );
}

function Results({ title, note, rows }: { title: string; note: string; rows: Outcome[] }) {
  return (
    <Panel title={title} note={note}>
      <table className="data verify">
        <thead><tr><th>Check</th><th className="n">Largest error</th><th><span className="sr">Result</span></th></tr></thead>
        <tbody>{rows.map((o) => (
          <tr key={o.id}><td>{o.name}{o.problem && <span className="muted">. {o.problem}</span>}</td><td className="n" title={o.limit !== null ? `Allowed: ${o.limit}` : undefined}>{o.error === null ? <span className="muted">{o.ok ? 'holds' : 'fails'}</span> : sig(o.error)}</td><td><span className="verdict" data-ok={o.ok}><Icon name={o.ok ? 'check' : 'warn'} /><span className="sr">{o.ok ? 'Passed' : 'Failed'}</span></span></td></tr>
        ))}</tbody>
      </table>
    </Panel>
  );
}
