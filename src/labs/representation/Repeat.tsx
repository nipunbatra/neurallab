/** The same points mapped again and again: first only the seed changes, then only the neighbourhood size. */
import { useEffect, useMemo, useRef, useState } from 'react';
import { poolSize } from '../../lib/jobs';
import { useLoop, type Loop } from '../../lib/loop';
import { classGeometry, rankCorrelation } from '../../repr/metrics';
import type { Fixed, MapRun, MapSnap } from '../../repr/task';
import { Button, Panel, Segmented } from '../../ui/controls';
import { fmt, int } from '../../ui/format';
import { MapPlot, TintChips, defaultTint, type Tint } from './plots';
import { useSettledMap, type WithFixed } from './MapView';
import { maxPerplexity } from '../../repr/config';
import { keepFixed, makeWorker } from './index';

interface Variant { key: string; title: string; run: MapRun }

function variants(base: MapRun, method: 'tsne' | 'umap'): Variant[] {
  const most = maxPerplexity(base.data.n);
  const n = method === 'tsne' ? (most < 60 ? [5, 15, most] : [5, 30, Math.min(100, most)]) : [5, 15, 60];
  const mk = (title: string, seed: number, size: number): Variant => ({
    key: `${method}-${seed}-${size}`, title,
    run: { ...base, method, budget: method === 'tsne' ? 1000 : 400, tsne: { ...base.tsne, init: 'random', seed, perplexity: size }, umap: { ...base.umap, seed, neighbours: size } },
  });
  const word = method === 'tsne' ? 'Perplexity' : 'Neighbours';
  return [...[1, 2, 3].map((s) => mk(`Seed ${s}`, s, n[1])), ...n.map((v) => mk(`${word} ${v}`, 1, v))];
}

const spreadRatio = (v: number[]) => Math.max(...v) / Math.min(...v);

export function Repeat({ base }: { base: MapRun }) {
  const [method, setMethod] = useState<'tsne' | 'umap'>('tsne');
  const list = useMemo(() => variants(base, method), [JSON.stringify(base), method]);
  const [go, setGo] = useState(0);
  const [snaps, setSnaps] = useState<Record<string, { snap: WithFixed<MapSnap>; done: boolean }>>({});
  const [tint, setTint] = useState<Tint | null>(null);
  const [pick, setPick] = useState<number | null>(null);
  const cfg = JSON.stringify(list.map((v) => v.run));
  useEffect(() => { setGo(0); setSnaps({}); setPick(null); setTint(null); }, [cfg]);
  const finished = list.filter((v) => snaps[v.key]?.done).length;
  const active = go ? list.filter((v) => !snaps[v.key]?.done).slice(0, poolSize()).map((v) => v.key) : [];
  const f: Fixed | undefined = Object.values(snaps)[0]?.snap.fixed;
  const input = useMemo(() => (f && f.K > 1 ? classGeometry(f.X, f.d, f.y, f.K) : null), [f]);
  const colors = useMemo(() => tint ?? (f ? defaultTint(f) : []), [tint, f?.K]);
  const card = (v: Variant) => (
    <Card key={`${v.key}${cfg}${go}`} v={v} tint={colors} pick={pick} onPick={setPick} play={active.includes(v.key)} onSnap={(snap, done) => setSnaps((s) => ({ ...s, [v.key]: { snap, done } }))} />
  );
  return (
    <>
      <Panel title="Same points, mapped six times" w={12}>
        <div className="row">
          <Button variant="primary" icon="play" disabled={go > 0 && finished < list.length} onClick={() => { setSnaps({}); setGo(go + 1); }}>{go === 0 ? 'Run all six' : finished < list.length ? 'Running' : 'Run again'}</Button>
          <Segmented label="Method" value={method} onChange={setMethod} options={[{ value: 'tsne', label: 't-SNE' }, { value: 'umap', label: 'UMAP' }]} />
          {f && <TintChips fixed={f} tint={colors} onChange={setTint} />}
        </div>
        <p className="panel-note" style={{ margin: '0.7rem 0 0' }}>All six start from random positions. Anything that changes between them comes from the method, not from the data. Click a point to follow it.</p>
      </Panel>
      <h2 style={{ margin: '0.3rem 0 -0.2rem' }}>Only the seed changes</h2>
      {list.slice(0, 3).map(card)}
      <h2 style={{ margin: '0.3rem 0 -0.2rem' }}>Only the {method === 'tsne' ? 'perplexity' : 'number of neighbours'} changes</h2>
      {list.slice(3).map(card)}
      {f && input && (
        <Panel title="What stayed the same" w={12}>
          <div className="scroll-x">
            <table className="data">
              <thead><tr><th>Map</th><th className="n">Trustworthiness</th><th className="n">Agreement of class gaps with the input</th><th className="n">Widest class over tightest</th></tr></thead>
              <tbody>
                <tr><td className="muted">Input</td><td className="n">1</td><td className="n">1</td><td className="n">{fmt(spreadRatio(input.spread), 1)}</td></tr>
                {list.filter((v) => snaps[v.key]).map((v, i) => { const s = snaps[v.key].snap; const g = classGeometry(s.xy, 2, f.y, f.K); return (
                  <tr key={`${v.key}${i}`}><td>{v.title}</td><td className="n">{fmt(s.scores.map.trust, 3)}</td><td className="n">{fmt(rankCorrelation(input.pairs.map((p) => p.dist), g.pairs.map((p) => p.dist)), 2)}</td><td className="n">{fmt(spreadRatio(g.spread), 1)}</td></tr>
                ); })}
              </tbody>
            </table>
          </div>
          <p className="small muted" style={{ marginTop: 8 }}>{Math.min(...list.map((v) => snaps[v.key]?.snap.scores.map.trust ?? 1)) > 0.9 ? 'Neighbourhoods survive every time; the layout does not have to.' : 'Not every run keeps the neighbourhoods.'} Class gaps agree with the input by rank correlation, where 1 is the same order and 0 is none. {f.K !== 10 && !f.t ? `In the data the widest cluster is ${fmt(spreadRatio(input.spread), 1)} times wider than the tightest; compare that with the last column.` : 'The last column compares the widest and the tightest class.'}</p>
        </Panel>
      )}
    </>
  );
}

function Card({ v, tint, pick, onPick, play, onSnap }: { v: Variant; tint: Tint; pick: number | null; onPick(i: number): void; play: boolean; onSnap(s: WithFixed<MapSnap>, done: boolean): void }) {
  const loop = useLoop<MapSnap>(makeWorker, v.run, { merge: keepFixed }) as Loop<MapSnap>;
  const { snap } = loop;
  useSettledMap(loop);
  const begun = useRef(false);
  useEffect(() => { if (play && snap && !begun.current) { begun.current = true; loop.play(); } }, [play, !!snap]);
  const done = begun.current && loop.done && snap?.scores.step === snap?.step;
  useEffect(() => { if (snap?.fixed && begun.current) onSnap(snap as WithFixed<MapSnap>, done); }, [snap, done]);
  return (
    <Panel w={4} title={v.title} actions={<span className="small muted">{done ? `trust ${fmt(snap!.scores.map.trust, 3)}` : loop.running ? `step ${int(snap?.step ?? 0)}` : loop.error ?? (snap ? 'ready' : 'preparing')}</span>}>
      {snap?.fixed ? <MapPlot fixed={snap.fixed} xy={snap.xy} tint={tint} small aspect={1} selected={pick} onPick={onPick} label={`${v.title}, step ${snap.step}`} /> : <div style={{ aspectRatio: '1' }} />}
    </Panel>
  );
}
