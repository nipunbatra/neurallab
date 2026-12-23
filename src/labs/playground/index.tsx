import { useEffect, useState, Suspense, lazy } from 'react';
import { decode, diff, encode } from '../../lib/share';
import { useRoute } from '../../lib/router';
import { defaultConfig, type LabConfig } from '../../nn/session';
import { checkConfig } from '../../nn/validate';
import { usePlayground } from '../../store/playground';
import { Button, Level, Modal, Note, Segmented, Stats, download, toast } from '../../ui/controls';
import { duration, fmt, int } from '../../ui/format';
import { usePrefs } from '../../ui/theme';
import { Inspector } from './Inspector';
import { NetworkSection } from './Network';
import { CurvesPanel, PredictionPanel, RunMessage } from './Outputs';
import { Setup } from './Setup';
import { ExportDialog } from '../../export/ExportDialog';

export async function shareLink(c: LabConfig, lesson?: string | null): Promise<string> {
  const d = diff(c, defaultConfig) ?? {};
  return `${location.origin}${location.pathname}#/playground?${lesson ? `lesson=${lesson}&` : ''}c=${await encode(d)}`;
}

// Lessons bring their own experiments along, so they load only when someone arrives from one.
const LessonStrip = lazy(() => import('../../lessons/LessonStrip').then((m) => ({ default: m.LessonStrip })));

export default function Playground() {
  const s = usePlayground();
  const route = useRoute();
  const mode = usePrefs((p) => p.mode);
  const [dialog, setDialog] = useState<'export' | 'checkpoints' | null>(null);
  const shared = route.query.get('c');
  const lesson = route.query.get('lesson');

  useEffect(() => {
    if (!shared) {
      if (!lesson) s.start();
      return;
    }
    decode(shared).then((d) => s.configure(checkConfig(d))).catch(() => {
      toast('That link is damaged, so the default experiment was loaded.');
      s.start();
    });
  }, [shared]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest('input, select, textarea, button, dialog, [role=slider]') || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === ' ') { e.preventDefault(); usePlayground.getState().toggle(); }
      if (e.key === 'b') s.send({ type: 'stepBatch' });
      if (e.key === 'e') s.send({ type: 'stepEpoch' });
      if (e.key === 'r') s.send({ type: 'reset' });
    };
    addEventListener('keydown', onKey);
    return () => removeEventListener('keydown', onKey);
  }, []);

  const snap = s.snap;
  const share = async () => {
    const url = await shareLink(s.config, lesson);
    if (url.length > 8000) return toast('This dataset is too large for a link. Use Export, then JSON configuration.');
    await navigator.clipboard.writeText(url).then(() => toast('Link copied. It rebuilds this exact experiment.'), () => { history.replaceState(null, '', url); toast('The address bar now holds the link to this experiment.'); });
  };
  const tools = <>
    <Level from="advanced"><Button size="sm" disabled={!s.info} onClick={() => setDialog('checkpoints')}>Checkpoints{s.checkpoints.length ? ` (${s.checkpoints.length})` : ''}</Button></Level>
    <Button size="sm" icon="save" disabled={!s.info} onClick={async () => { const r = await s.saveRun(); toast(`Saved "${r.name}" to Experiments.`); }}>Save run</Button>
    <Button size="sm" icon="link" onClick={share}>Copy link</Button>
    <Button size="sm" icon="code" disabled={!s.info} onClick={() => setDialog('export')}>Export</Button>
  </>;
  return (
    <div className="page">
      <h1 className="sr">Playground</h1>
      {lesson && <Suspense fallback={null}><LessonStrip id={lesson} /></Suspense>}
      <div className="transport" role="toolbar" aria-label="Training controls">
        <Button variant="primary" icon={s.running ? 'pause' : 'play'} disabled={!s.info} onClick={s.toggle} style={{ minWidth: '6.4rem' }}>{s.running ? 'Pause' : 'Train'}</Button>
        <span className="row tight">
          <Button icon="step" disabled={!s.info} aria-label="Step one batch (B)" onClick={() => s.send({ type: 'stepBatch' })} />
          <Button icon="epoch" disabled={!s.info} aria-label="Step one epoch (E)" onClick={() => s.send({ type: 'stepEpoch' })} />
          <Button icon="reset" disabled={!s.info} aria-label="Reset weights (R)" onClick={() => s.send({ type: 'reset' })} />
        </span>
        <span className="hide-sm"><Segmented label="Speed" value={s.speed} onChange={s.setSpeed} options={[{ value: 1, label: 'Slow' }, { value: 2, label: 'Normal' }, { value: 3, label: 'Fastest' }]} /></span>
        <Stats items={[
          { label: 'Epoch', value: int(snap?.epoch ?? 0) },
          { label: 'Training loss', value: fmt(snap?.now.train) },
          { label: 'Validation loss', value: fmt(snap?.now.val) },
          ...(mode === 'research' ? [{ label: 'Steps', value: int(snap?.step ?? 0) }, { label: 'Compute time', value: duration(snap?.trainMs ?? 0) }] : []),
        ]} />
        <span className="grow" />
        <span className="row tight hide-sm">{tools}</span>
        {s.error && <div style={{ flexBasis: '100%' }}><Note kind="bad">{s.error}</Note></div>}
      </div>
      <div className="row tight show-sm" style={{ marginBottom: '0.7rem' }}>{tools}</div>
      <RunMessage />
      <div className="bench">
        <Setup />
        <div className="stack" style={{ gap: '0.8rem' }}><NetworkSection /><Inspector /></div>
        <div className="outputs stack" style={{ gap: '0.8rem' }}><PredictionPanel /><CurvesPanel /></div>
      </div>
      <Modal open={dialog === 'checkpoints'} title="Checkpoints" onClose={() => setDialog(null)}><Checkpoints /></Modal>
      <ExportDialog open={dialog === 'export'} onClose={() => setDialog(null)} />
    </div>
  );
}

function Checkpoints() {
  const { checkpoints, checkpoint, restore } = usePlayground();
  return (
    <div className="stack">
      <p className="muted">A checkpoint holds the weights, the optimizer's memory and the random state, so training continues exactly as it would have.</p>
      <div><Button variant="primary" onClick={checkpoint}>Save a checkpoint now</Button></div>
      {checkpoints.length === 0 ? <p className="muted small">None saved for this network yet.</p> : (
        <table className="data">
          <thead><tr><th>Checkpoint</th><th className="n">Validation loss</th><th /></tr></thead>
          <tbody>{checkpoints.map((k) => (
            <tr key={k.id}><td>{k.name}</td><td className="n">{fmt(k.val, 4)}</td><td className="n">
              <Button size="sm" onClick={() => { restore(k); toast(`Restored ${k.name.toLowerCase()}.`); }}>Restore</Button> <Button size="sm" variant="quiet" icon="down" aria-label={`Download ${k.name}`} onClick={() => download(`checkpoint-epoch-${k.epoch}.json`, JSON.stringify(k.state), 'application/json')} />
            </td></tr>
          ))}</tbody>
        </table>
      )}
    </div>
  );
}
