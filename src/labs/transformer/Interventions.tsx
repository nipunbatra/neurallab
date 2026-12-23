import { useEffect, useRef, useState } from 'react';
import { kl } from '../../seq/sampling';
import { showToken } from '../../seq/tokenizer';
import type { TransformerConfig, TransformerSnap } from '../../seq/transformer-lab';
import { Key } from '../../ui/charts';
import { Button, Check, Panel, Select, Stats } from '../../ui/controls';
import { fmt, pct } from '../../ui/format';
import { Heatmap } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import type { ProbeState } from './index';

export function Interventions({ snap, cfg, probe, setProbe, pos: chosen, call, running, clear, built }: {
  snap: TransformerSnap; cfg: TransformerConfig; probe: ProbeState; setProbe(p: Partial<ProbeState>): void; pos: number | null;
  call<T>(name: string, args?: unknown[]): Promise<T>; running: boolean; clear(): void; built: number;
}) {
  const t = snap.trace;
  const c = useColors();
  const pos = Math.min(chosen ?? t.T - 1, t.T - 1);
  const [heldOut, setHeldOut] = useState<number | null>(null);
  const [each, setEach] = useState<{ step: number; base: number; loss: number[] } | null>(null);
  const [measuring, setMeasuring] = useState(false);
  const heads = probe.heads.join(' ');
  // Measurements of a model that no longer exists.
  const now = useRef(built);
  now.current = built;
  useEffect(() => { setEach(null); setHeldOut(null); }, [built]);
  useEffect(() => {
    if (!probe.heads.length) { setHeldOut(null); return; }
    let live = true;
    void call<number>('ablatedLoss', [probe.heads]).then((v) => { if (live) setHeldOut(v); }).catch(() => undefined);
    return () => { live = false; };
  }, [heads, running ? Math.floor(snap.step / 50) : snap.step]);
  const flip = (list: string[], k: string) => (list.includes(k) ? list.filter((q) => q !== k) : [...list, k]);
  const end = t.T - 1;
  const before = t.baseProbs.subarray(end * t.V, (end + 1) * t.V);
  const after = t.probs.subarray(end * t.V, (end + 1) * t.V);
  const order = Array.from({ length: t.V }, (_, i) => i).sort((a, b) => Math.max(before[b], after[b]) - Math.max(before[a], after[a])).slice(0, 7);
  const shift = Float32Array.from({ length: t.T }, (_, i) => kl(t.baseProbs.subarray(i * t.V, (i + 1) * t.V), t.probs.subarray(i * t.V, (i + 1) * t.V)));
  const replace = (id: number) => {
    const next = [...t.tokens];
    next[pos] = id;
    setProbe({ edited: next });
  };
  const stages = ['the embedding', ...Array.from({ length: cfg.layers }, (_, l) => `block ${l + 1}`)];
  const zeroStage = probe.zero?.stage ?? cfg.layers - (cfg.layers > 1 ? 1 : 0);
  return (
    <Panel w={6} title="Change something and see what moves" actions={t.changed ? <Button size="sm" onClick={clear}>Undo all changes</Button> : undefined}>
      <div className="stack">
        <div className="field">
          <span className="label">Heads that are switched on</span>
          {Array.from({ length: cfg.layers }, (_, l) => (
            <div className="row tight" key={l}>
              <span className="small muted" style={{ width: '3.6rem' }}>Block {l + 1}</span>
              {Array.from({ length: cfg.heads }, (_, h) => {
                const on = !probe.heads.includes(`${l}:${h}`);
                return <button key={h} type="button" className="chip" aria-pressed={on} aria-label={`Block ${l + 1}, head ${h + 1}`} onClick={() => setProbe({ heads: flip(probe.heads, `${l}:${h}`) })}>{h + 1}</button>;
              })}
              <Check label="Feed-forward" checked={!probe.ffs.includes(l)} onChange={(v) => setProbe({ ffs: v ? probe.ffs.filter((q) => q !== l) : [...probe.ffs, l] })} />
            </div>
          ))}
        </div>
        <div className="tf-grid" style={{ gridTemplateColumns: '1fr 1fr', gap: '0.6rem 1rem', alignItems: 'start' }}>
          <Select label={`Replace token ${pos + 1}, “${showToken(snap.vocab[t.tokens[pos]])}”, with`} value={t.tokens[pos]} options={snap.vocab.map((v, i) => ({ value: i, label: v === ' ' ? 'space' : v === '\n' ? 'new line' : v }))} onChange={replace} />
          <div className="stack tight">
            <Select label="Erase its vector after" value={zeroStage} options={stages.map((s, i) => ({ value: i, label: s }))} onChange={(stage) => setProbe({ zero: { stage, pos } })} />
            <Check label={probe.zero ? `Erased at token ${probe.zero.pos + 1}` : `Erase token ${pos + 1} there`} checked={!!probe.zero} onChange={(v) => setProbe({ zero: v ? { stage: zeroStage, pos } : null })} />
          </div>
        </div>
        <div>
          <div className="row between" style={{ marginBottom: 6 }}>
            <h3>Next token after the whole prompt</h3>
            {t.changed ? <ul className="legend"><li><Key shape="box" color={c.ink3} />Untouched</li><li><Key shape="box" color={c.cat[2]} />Changed</li></ul> : <span className="small muted">Nothing changed yet</span>}
          </div>
          <div role="list" style={{ display: 'grid', gridTemplateColumns: '1.8rem minmax(0,1fr) 3.4rem', gap: '0.35rem 0.6rem', alignItems: 'center', fontSize: '0.92rem' }}>
            {order.map((k) => (
              <div key={k} role="listitem" style={{ display: 'contents' }}>
                <b>{showToken(snap.vocab[k])}</b>
                <span style={{ display: 'grid', gap: 2 }}>
                  <span style={{ height: 7, width: `${before[k] * 100}%`, minWidth: 1, background: c.ink3, borderRadius: '0 3px 3px 0' }} />
                  {t.changed && <span style={{ height: 7, width: `${after[k] * 100}%`, minWidth: 1, background: c.cat[2], borderRadius: '0 3px 3px 0' }} />}
                </span>
                <span style={{ textAlign: 'right', lineHeight: 1.1 }} className="small">{pct(before[k])}{t.changed && <><br />{pct(after[k])}</>}</span>
              </div>
            ))}
          </div>
        </div>
        {t.changed && <Stats items={[
          { label: 'Shift of this prediction (KL divergence)', value: `${fmt(shift[end])} nats` },
          ...(probe.heads.length ? [{ label: 'Held-out loss with these heads silenced', value: fmt(heldOut), sub: heldOut === null ? '' : `was ${fmt(snap.val.loss)}` }] : []),
        ]} />}
        {t.changed && (
          <div>
            <h3 style={{ marginBottom: 4 }}>Shift at every token</h3>
            <Heatmap data={shift} rows={1} cols={t.T} kind="sequential" label="KL divergence at each token" colLabels colName={(i) => showToken(snap.vocab[t.tokens[i]])} rowName={() => 'after'} maxCell={24} format={(v) => `${fmt(v)} nats`} />
            {cfg.causal && <p className="small muted" style={{ marginTop: 4 }}>Changing a token never affects the predictions before it, because the causal mask hides it from them.</p>}
          </div>
        )}
        <div>
          <div className="row between"><h3>Which heads matter</h3><Button size="sm" disabled={measuring} onClick={() => { setMeasuring(true); call<{ step: number; base: number; loss: number[] }>('headImportance').then((r) => { if (now.current === built) setEach(r); }).finally(() => setMeasuring(false)); }}>{measuring ? 'Measuring' : 'Silence each head in turn'}</Button></div>
          {each ? <>
            <div style={{ marginTop: 8 }}><Heatmap data={each.loss} rows={cfg.layers} cols={cfg.heads} label="Rise in held-out loss when each head is silenced" rowLabels colLabels showValues rowName={(r) => `Block ${r + 1}`} colName={(h) => `${h + 1}`} maxCell={58} format={(v) => fmt(v, 2)} /></div>
            <p className="small muted" style={{ marginTop: 4 }}>Rise in held-out loss from {fmt(each.base)} at step {each.step}, one head at a time. Heads can stand in for each other, so small numbers do not add up.</p>
          </> : <p className="small muted" style={{ marginTop: 4 }}>Measures the held-out loss once per head.</p>}
        </div>
      </div>
    </Panel>
  );
}
