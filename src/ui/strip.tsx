import type { ReactNode } from 'react';
import { meanStd } from '../engine/metrics';
import { useWidth } from './controls';
import { tickLabel, ticks } from './format';
import { useColors } from './theme';

export interface StripRow { key: string; label: ReactNode; color: string; values: (number | null)[]; note?: string }

/** One row per condition: a dot for every run, the mean, and a 95% confidence interval for the mean. */
interface StripProps { rows: StripRow[]; format?(v: number): string; axis: string; reference?: { at: number; label: string }; onPick?(row: string, run: number): void; picked?: number; domain?: [number, number] }

export function Strip(p: StripProps) {
  // The plot measures its own width, so it may only mount once there is something to draw.
  if (!p.rows.some((r) => r.values.some((v) => v !== null && Number.isFinite(v)))) return <p className="small muted">Results appear here as runs finish.</p>;
  return <Rows {...p} />;
}

function Rows(p: StripProps) {
  const c = useColors();
  const [ref, W] = useWidth<HTMLDivElement>(420);
  const f = p.format ?? tickLabel;
  const all = p.rows.flatMap((r) => r.values.filter((v): v is number => v !== null && Number.isFinite(v)));
  const m = p.rows.map((r) => { const v = r.values.filter((q): q is number => q !== null && Number.isFinite(q)); return v.length ? { ...meanStd(v), n: v.length } : null; });
  let lo = p.domain?.[0] ?? Math.min(...all, ...m.map((q) => (q && Number.isFinite(q.ci95) ? q.mean - q.ci95 : Infinity)), p.reference?.at ?? Infinity);
  let hi = p.domain?.[1] ?? Math.max(...all, ...m.map((q) => (q && Number.isFinite(q.ci95) ? q.mean + q.ci95 : -Infinity)), p.reference?.at ?? -Infinity);
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.06;
  if (!p.domain) { lo -= pad; hi += pad; }
  const x = (v: number) => 8 + ((v - lo) / (hi - lo)) * (W - 16);
  const T = ticks(lo, hi, W < 300 ? 3 : 5);
  const RH = 30;
  return (
    <div className="strip">
      {p.rows.map((r, i) => {
        const q = m[i];
        return (
          <div key={r.key} className="strip-row">
            <div className="strip-label">{r.label}</div>
            <div>
              <svg width={W} height={RH} className="chart" role="img" aria-label={q ? `mean ${f(q.mean)}${Number.isFinite(q.ci95) ? `, 95% interval ${f(q.mean - q.ci95)} to ${f(q.mean + q.ci95)}` : ''}, ${q.n} runs` : 'no runs yet'}>
                {T.map((t) => <line key={t} x1={x(t)} x2={x(t)} y1={0} y2={RH} stroke={c.line} />)}
                {p.reference && <line x1={x(p.reference.at)} x2={x(p.reference.at)} y1={0} y2={RH} stroke={c.ink3} strokeDasharray="6 4" />}
                {r.values.map((v, k) => v !== null && Number.isFinite(v) && (
                  <circle key={k} cx={x(v)} cy={RH / 2 + (((k * 7) % 5) - 2) * 2.4} r={p.picked === k ? 5.5 : 4} fill={r.color} opacity={p.picked === k ? 1 : 0.42} stroke={p.picked === k ? c.ink : c.panel} strokeWidth={p.picked === k ? 2 : 1} style={{ cursor: p.onPick ? 'pointer' : undefined }} onClick={() => p.onPick?.(r.key, k)}><title>{`Run ${k + 1}: ${f(v)}`}</title></circle>
                ))}
                {q && <>{Number.isFinite(q.ci95) && <line x1={x(q.mean - q.ci95)} x2={x(q.mean + q.ci95)} y1={RH / 2} y2={RH / 2} stroke={c.ink} strokeWidth={2.5} strokeLinecap="round" />}<line x1={x(q.mean)} x2={x(q.mean)} y1={RH / 2 - 9} y2={RH / 2 + 9} stroke={c.ink} strokeWidth={3} strokeLinecap="round" /></>}
              </svg>
            </div>
            <div className="strip-num">{q ? <><b>{f(q.mean)}</b>{Number.isFinite(q.ci95) && <span className="muted"> ± {f(q.ci95)}</span>}</> : '–'}</div>
          </div>
        );
      })}
      <div className="strip-row axis"><div /><div ref={ref}><svg width={W} height={34} className="chart" style={{ overflow: 'visible' }} aria-hidden>{T.map((t) => <text key={t} x={x(t)} y={13} textAnchor="middle">{f(t)}</text>)}<text x={W / 2} y={29} textAnchor="middle">{p.axis}</text></svg></div><div /></div>
      <p className="small muted">Faint dots are single runs. The tall bar is their mean and the line its 95% confidence interval.{p.reference ? ` Dashed: ${p.reference.label}.` : ''}</p>
    </div>
  );
}
