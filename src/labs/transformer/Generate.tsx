import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { showToken } from '../../seq/tokenizer';
import type { Generated, TransformerConfig, TransformerSnap } from '../../seq/transformer-lab';
import { Button, Panel, Slider } from '../../ui/controls';
import { pct } from '../../ui/format';
import { useColors } from '../../ui/theme';

/** Token indices grouped into words, so lines break at spaces rather than inside a word. */
function words(tokens: string[]): number[][] {
  const out: number[][] = [];
  tokens.forEach((t, i) => {
    if (!i || /\s/.test(t) || /\s/.test(tokens[i - 1])) out.push([i]);
    else out[out.length - 1].push(i);
  });
  return out;
}

export function Generate({ snap, cfg, heads, call, built }: { snap: TransformerSnap; cfg: TransformerConfig; heads: string[]; call<T>(name: string, args?: unknown[]): Promise<T>; built: number }) {
  const c = useColors();
  const answer = snap.answerAt !== null;
  const start = cfg.task === 'text' ? (cfg.text.includes('old mara') ? 'old mara ' : snap.prompt.slice(0, 12)) : cfg.task === 'add' ? '3 + 9 =' : `${'31415926535'.slice(0, cfg.length)}|`;
  const [prompt, setPrompt] = useState<string | null>(null);
  const [o, setO] = useState({ temperature: 0.7, topK: 0, topP: 1, n: 200, seed: 1 });
  const [out, setOut] = useState<{ g: Generated; vocab: string[]; step: number; heads: number } | null>(null);
  const [pick, setPick] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const now = useRef(built);
  now.current = built;
  // Text written by a model that no longer exists, and a prompt that may not fit the new vocabulary.
  useEffect(() => { setOut(null); setPick(null); setError(null); }, [built]);
  useEffect(() => setPrompt(null), [cfg.task, cfg.text, cfg.length, cfg.modulus]);
  const set = (p: Partial<typeof o>) => setO({ ...o, ...p });
  const run = async (seed = o.seed) => {
    setBusy(true);
    setError(null);
    try {
      const n = answer ? (cfg.task === 'add' ? 1 : cfg.length) : o.n;
      const g = await call<Generated>('generate', [{ prompt: prompt ?? start, ...o, n, seed, heads }]);
      if (now.current !== built) return;
      setOut({ g, vocab: snap.vocab, step: g.step, heads: heads.length });
      setPick(0);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  // Arrow keys walk through the text, so it is a single stop in the tab order.
  const move = (e: KeyboardEvent<HTMLButtonElement>) => {
    const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
    if (!d || !out) return;
    e.preventDefault();
    const i = Math.max(0, Math.min(out.g.tokens.length - 1, (pick ?? 0) + d));
    setPick(i);
    e.currentTarget.closest('.tf-out')?.querySelector<HTMLElement>(`[data-token="${i}"]`)?.focus();
  };
  const chosen = out && pick !== null ? out.g.tokens[pick] : null;
  const sep = cfg.task === 'add' ? ' ' : '';
  return (
    <Panel w={6} title={answer ? 'Ask it something' : 'Write with the model'} note="Generation repeats one step: predict the next token, choose one, append it, and predict again.">
      <div className="stack">
        <div className="field">
          <label htmlFor="tf-prompt">Start with</label>
          <input id="tf-prompt" className="text" value={prompt ?? start} onChange={(e) => setPrompt(e.target.value)} />
        </div>
        <div className="tf-grid" style={{ gridTemplateColumns: '1fr 1fr', gap: '0.5rem 1.2rem' }}>
          <Slider label="Temperature" value={o.temperature} min={0} max={2} step={0.05} onChange={(temperature) => set({ temperature })} />
          <Slider label="Top-k (0 keeps all)" name="Top-k" value={o.topK} min={0} max={snap.vocab.length} int onChange={(topK) => set({ topK })} />
          <Slider label="Top-p" value={o.topP} min={0.05} max={1} step={0.05} onChange={(topP) => set({ topP })} />
          {answer ? <Slider label="Random seed" value={o.seed} min={0} max={999} int onChange={(seed) => set({ seed })} /> : <Slider label="Tokens to write" value={o.n} min={20} max={600} int onChange={(n) => set({ n })} />}
        </div>
        <div className="row tight">
          <Button variant="primary" disabled={busy} onClick={() => run()}>{busy ? 'Writing' : 'Generate'}</Button>
          <Button disabled={busy} onClick={() => { const seed = (o.seed + 1) % 1000; set({ seed }); void run(seed); }}>Try another seed</Button>
          <span className="small muted">Seed {o.seed}. The same seed and weights always give the same text.</span>
        </div>
        {error && <p className="small" role="alert">{error}</p>}
        {out && <>
          <div className="tf-out" aria-label="Generated text">
            <span className="given">{out.g.prompt.map((i) => out.vocab[i]).join(sep)}{sep}</span>
            {words(out.g.tokens.map((t) => out.vocab[t.id])).map((w) => (
              <span key={w[0]} className="word">{w.map((i) => (
                <button key={i} type="button" data-token={i} tabIndex={i === (pick ?? 0) ? 0 : -1} aria-pressed={i === pick} aria-label={`Token ${i + 1}, ${showToken(out.vocab[out.g.tokens[i].id])}`} onClick={() => setPick(i)} onKeyDown={move}>{out.vocab[out.g.tokens[i].id]}{sep}</button>
              ))}</span>
            ))}
          </div>
          <p className="small muted">Written by the weights at step {out.step}{out.heads ? `, with ${out.heads === 1 ? 'one head' : `${out.heads} heads`} silenced` : ''}. Choose a character to see what else was possible there.</p>
        </>}
        {out && chosen && (
          <div>
            <h3 style={{ marginBottom: 6 }}>Choices for “{showToken(out.vocab[chosen.id])}”: {chosen.kept} of {out.vocab.length} tokens survived the filters</h3>
            <div className="tf-cand">
              {chosen.candidates.map((q) => (
                <div key={q.id} style={{ display: 'contents' }}>
                  <b style={{ textDecoration: q.removedBy ? 'line-through' : undefined }}>{showToken(out.vocab[q.id])}</b>
                  <span className="bar"><i style={{ width: `${(q.removedBy ? q.before : q.after) * 100}%`, background: q.removedBy ? c.lineStrong : q.id === chosen.id ? c.cat[1] : c.cat[0] }} /></span>
                  <span style={{ textAlign: 'right' }}>{pct(q.removedBy ? q.before : q.after)}</span>
                  <span className="small muted">{q.removedBy ? `cut by ${q.removedBy}` : q.id === chosen.id ? 'chosen' : ''}</span>
                </div>
              ))}
            </div>
            <p className="small muted" style={{ marginTop: 6 }}>Survivors are rescaled to add up to 100%. Tokens that were cut show the probability they had before.</p>
          </div>
        )}
      </div>
    </Panel>
  );
}
