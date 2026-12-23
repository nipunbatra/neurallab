import { useEffect } from 'react';
import { usePlayground } from '../store/playground';
import { go } from '../lib/router';
import { Button } from '../ui/controls';
import { LESSONS } from './index';

/** Shown in the playground after opening it from a lesson. */
export function LessonStrip({ id }: { id: string }) {
  const l = LESSONS.find((q) => q.id === id);
  // After a reload the store is empty, so rebuild the lesson's experiment.
  useEffect(() => { const p = usePlayground.getState(); if (!p.info) { if (l?.open.config) p.configure(structuredClone(l.open.config)); else p.start(); } }, [id]);
  if (!l) return null;
  return <div className="lesson-strip"><span>Set up for the lesson <b>{l.title}</b>. Change anything you like.</span><Button size="sm" onClick={() => go('lessons', `id=${id}`)}>Back to the lesson</Button></div>;
}
