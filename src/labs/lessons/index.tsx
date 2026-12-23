import { useEffect, useRef } from 'react';
import { LESSONS, useProgress } from '../../lessons';
import type { Lesson } from '../../lessons/kit';
import { go, useRoute } from '../../lib/router';
import { usePlayground } from '../../store/playground';
import { Button, Group, Lab, Note, Panel, Progress } from '../../ui/controls';
import { plural } from '../../ui/format';
import './lessons.css';

export default function Lessons() {
  const id = useRoute().query.get('id');
  const lesson = LESSONS.find((l) => l.id === id);
  useEffect(() => { document.querySelector('main')?.scrollTo?.(0, 0); window.scrollTo(0, 0); }, [id]);
  return lesson ? <Page key={lesson.id} lesson={lesson} /> : <Index />;
}

function Index() {
  const { guesses, done, clear } = useProgress();
  const right = done.filter((id) => guesses[id] === LESSONS.find((l) => l.id === id)?.predict.answer).length;
  return (
    <Lab title="Guided lessons" lead="Twelve short experiments. Each one asks you to predict what will happen, then trains real networks in your browser to find out.">
      <Panel title={done.length ? `${done.length} of ${LESSONS.length} finished` : 'Start anywhere'} note={done.length ? `${right} of ${done.length} predictions were right. Wrong ones usually teach more.` : 'They build on each other a little, so the order below is a good one.'} actions={done.length > 0 && <Button size="sm" onClick={clear}>Start over</Button>}>
        <ol className="lesson-list">
          {LESSONS.map((l, i) => (
            <li key={l.id}><a href={`#/lessons?id=${l.id}`}><span className="no" data-done={done.includes(l.id)} aria-hidden>{i + 1}</span><span><b>{l.title}</b><span>{l.about}</span></span>{done.includes(l.id) && <span className="state">Finished</span>}</a></li>
          ))}
        </ol>
      </Panel>
    </Lab>
  );
}

function Page({ lesson: l }: { lesson: Lesson }) {
  const { guesses, guess, finish } = useProgress();
  const x = l.useExperiment();
  const mine = guesses[l.id];
  const at = LESSONS.indexOf(l);
  const next = LESSONS[at + 1];
  const seen = !!x.observed;
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => { if (seen) finish(l.id); }, [seen]);
  const start = () => { x.start(); requestAnimationFrame(() => box.current?.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' })); };
  const open = () => { if (l.open.config) usePlayground.getState().configure(structuredClone(l.open.config)); go(l.open.path, l.open.config ? `lesson=${l.id}` : l.open.query); };
  return (
    <Lab fold title={l.title} lead={l.about} toolbar={<Button size="sm" onClick={() => go('lessons')}>All lessons</Button>}
      controls={<Group title="The experiment">
        {x.controls}
        <p className="small muted">{x.work[0].toUpperCase() + x.work.slice(1)}, computed on this device.</p>
        <Button variant="primary" disabled={x.running} onClick={start}>{x.results ? 'Run it again' : 'Run the experiment'}</Button>
        {x.stale && !x.running && <Note kind="info">You changed the settings. Run it again to see their effect.</Note>}
      </Group>}>
      <Panel w={7} title="The idea"><div className="prose">{l.idea}</div></Panel>
      <Panel w={5} title="Your prediction">
        <fieldset className="lesson-predict"><legend>{l.predict.q}</legend>
          {l.predict.options.map((o, i) => <label key={i} data-state={seen ? (i === l.predict.answer ? 'right' : i === mine ? 'wrong' : '') : ''}><input type="radio" name={`predict-${l.id}`} checked={mine === i} disabled={seen} onChange={() => guess(l.id, i)} /><span>{o}</span></label>)}
        </fieldset>
        {!seen && <p className="small muted">{mine === undefined ? 'Choose an answer, then run the experiment.' : 'Now run the experiment to find out.'}</p>}
        {!x.results && !x.running && <Button variant="primary" onClick={start}>Run the experiment</Button>}
      </Panel>
      <div ref={box} className="lesson-anchor">{x.running && <Progress value={x.progress} label="Running the experiment" onStop={x.stop} />}</div>
      {x.error && <Note kind="bad">{x.error}</Note>}
      {x.results}
      {seen && <>
        <Panel w={6} title="What happened"><div className="prose">{x.observed}{mine === undefined ? <p>{l.predict.because}</p> : mine === l.predict.answer ? <p><b>You predicted this.</b> {l.predict.because}</p> : <p><b>You predicted something else.</b> {l.predict.because}</p>}</div></Panel>
        <Panel w={6} title="Why it happens"><div className="prose">{l.why}</div></Panel>
        <Panel w={6} title="How far this goes"><div className="prose">{l.general}</div></Panel>
        <Panel w={6} title="Keep going"><div className="stack tight"><Button onClick={open}>{l.open.label}</Button>{next ? <Button variant="primary" onClick={() => go('lessons', `id=${next.id}`)}>Next lesson: {next.title}</Button> : <p>That was the last of the {plural(LESSONS.length, 'lesson')}.</p>}</div></Panel>
      </>}
    </Lab>
  );
}
