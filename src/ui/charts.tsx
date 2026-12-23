/** SVG charts with one shared look: recessive grid, 2px lines, crosshair tooltips, legends, and a table view. */
import { useMemo, useState, type ReactNode, useId } from 'react';
import { toCsv } from '../data/csv';
import { Button, download, useWidth } from './controls';
import { fmt, tickLabel, ticks } from './format';
import { useColors } from './theme';

export interface Series {
  name: string;
  x: ArrayLike<number>;
  y: ArrayLike<number>;
  color: string;
  dash?: boolean;
  /** Half-width of a shaded band around y, e.g. a confidence interval. */
  band?: ArrayLike<number>;
  points?: boolean;
  hidden?: boolean;
  width?: number;
}
export interface RefLine {
  axis: 'x' | 'y';
  at: number;
  label: string;
}

const PAD = { l: 52, r: 14, t: 10, b: 32 };

const lowerBound = (x: ArrayLike<number>, v: number) => {
  let lo = 0;
  let hi = x.length - 1;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (x[m] < v) lo = m + 1;
    else hi = m;
  }
  return lo > 0 && Math.abs(x[lo - 1] - v) <= Math.abs(x[lo] - v) ? lo - 1 : lo;
};

export function LineChart(p: {
  series: Series[]; xLabel: string; yLabel: string; height?: number; logY?: boolean; logX?: boolean; yDomain?: [number, number]; xDomain?: [number, number];
  refs?: RefLine[]; format?(v: number): string; title?: string; table?: boolean; onPick?(x: number): void;
}) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const H = p.height ?? 200;
  const c = useColors();
  const [hover, setHover] = useState<number | null>(null);
  const [showTable, setShowTable] = useState(false);
  const clip = useId();
  const vis = p.series.filter((s) => !s.hidden && s.x.length > 0);
  const f = p.format ?? ((v: number) => fmt(v));

  const { x0, x1, y0, y1 } = useMemo(() => {
    let a = Infinity, b = -Infinity, lo = Infinity, hi = -Infinity;
    for (const s of vis)
      for (let i = 0; i < s.x.length; i++) {
        const v = s.y[i];
        if (p.logX && !(s.x[i] > 0)) continue;
        a = Math.min(a, s.x[i]);
        b = Math.max(b, s.x[i]);
        if (!Number.isFinite(v) || (p.logY && v <= 0)) continue;
        const e = s.band && Number.isFinite(s.band[i]) ? s.band[i] : 0;
        lo = Math.min(lo, p.logY && v - e <= 0 ? v : v - e);
        hi = Math.max(hi, v + e);
      }
    if (!Number.isFinite(a)) [a, b] = [0, 1];
    if (!Number.isFinite(lo)) [lo, hi] = [0, 1];
    if (a === b) b = a + 1;
    if (p.logY) { lo = Math.log10(lo); hi = Math.log10(hi); if (hi - lo < 0.2) { hi += 0.1; lo -= 0.1; } }
    else {
      if (hi === lo) { if (lo === 0) hi = 1; else { hi += 0.5; lo -= 0.5; } }
      const m = (hi - lo) * 0.06;
      if (lo > 0 && lo < hi * 0.6) lo = 0; else lo -= lo === 0 ? 0 : m;
      hi += m;
    }
    if (p.yDomain) [lo, hi] = p.logY ? p.yDomain.map(Math.log10) : p.yDomain;
    if (p.xDomain) [a, b] = p.xDomain;
    if (p.logX) { a = Math.log10(a); b = Math.log10(b); }
    return { x0: a, x1: b, y0: lo, y1: hi };
  }, [p.series, p.logY, p.logX, p.yDomain?.[0], p.yDomain?.[1], p.xDomain?.[0], p.xDomain?.[1]]);

  const iw = W - PAD.l - PAD.r;
  const ih = H - PAD.t - PAD.b;
  const sx = (v: number) => PAD.l + (((p.logX ? Math.log10(v) : v) - x0) / (x1 - x0)) * iw;
  const sy = (v: number) => {
    const u = p.logY ? Math.log10(Math.max(v, 1e-300)) : v;
    // With a fixed domain the curves are clipped at the frame, so leaving it stays visible as leaving it.
    const m = p.yDomain ? 4 : 0.02;
    return PAD.t + ih - Math.max(-m, Math.min(1 + m, (u - y0) / (y1 - y0))) * ih;
  };
  // Less than about a decade and a half needs marks between the powers of ten, at round values.
  const between = (lo: number, hi: number) => { for (const m of [[1, 2, 5], [1, 2, 3, 4, 5, 6, 8]]) { const v: number[] = []; for (let e = Math.floor(lo); e <= Math.ceil(hi); e++) for (const k of m) { const t = Math.log10(k) + e; if (t >= lo - 1e-9 && t <= hi + 1e-9) v.push(+(k * 10 ** e).toPrecision(3)); } if (v.length >= 2) return v; } return []; };
  const logTicks = (lo: number, hi: number, n: number) => (hi - lo < 1.8 && between(lo, hi).length >= 2) ? between(lo, hi) : ticks(lo, hi, Math.min(n, Math.max(1, Math.ceil(hi - lo)))).filter((v) => hi - lo < 1.5 || Number.isInteger(+v.toFixed(6))).map((v) => 10 ** v);
  const yt = p.logY ? logTicks(y0, y1, 5) : ticks(y0, y1, H < 150 ? 3 : 5);
  // Epochs, layers and counts have no halves, so an axis whose data are all whole numbers only shows whole numbers.
  const whole = p.series.every((s) => { for (let i = 0; i < s.x.length; i += Math.max(1, Math.floor(s.x.length / 50))) if (!Number.isInteger(s.x[i])) return false; return true; });
  const xt = p.logX ? logTicks(x0, x1, 6) : ticks(x0, x1, W < 340 ? 4 : 6).filter((v) => !whole || Number.isInteger(+v.toFixed(6)));

  const path = (s: Series) => {
    const n = s.x.length;
    const every = Math.max(1, Math.floor(n / Math.max(200, iw * 1.5)));
    let d = '';
    let pen = false;
    for (let i = 0; i < n; i += i + every >= n && i !== n - 1 ? n - 1 - i : every) {
      const v = s.y[i];
      if (!Number.isFinite(v) || (p.logY && v <= 0) || (p.logX && !(s.x[i] > 0))) { pen = false; continue; }
      d += `${pen ? 'L' : 'M'}${sx(s.x[i]).toFixed(1)} ${sy(v).toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  const band = (s: Series) => {
    const up: string[] = [];
    const dn: string[] = [];
    for (let i = 0; i < s.x.length; i++) {
      const e = s.band![i];
      if (!Number.isFinite(s.y[i]) || !Number.isFinite(e)) continue;
      up.push(`${sx(s.x[i]).toFixed(1)} ${sy(s.y[i] + e).toFixed(1)}`);
      dn.push(`${sx(s.x[i]).toFixed(1)} ${sy(p.logY ? Math.max(s.y[i] - e, 10 ** y0) : s.y[i] - e).toFixed(1)}`);
    }
    return up.length ? `M${up.join('L')}L${dn.reverse().join('L')}Z` : '';
  };

  const hx = hover === null ? null : p.logX ? 10 ** (x0 + ((hover - PAD.l) / iw) * (x1 - x0)) : x0 + ((hover - PAD.l) / iw) * (x1 - x0);
  const near = hx === null ? [] : vis.map((s) => ({ s, i: lowerBound(s.x, hx) })).filter(({ s, i }) => Number.isFinite(s.y[i]));
  const hxv = near.length ? near[0].s.x[near[0].i] : null;

  const tableRows = () => {
    const xs = [...new Set(vis.flatMap((s) => Array.from(s.x)))].sort((a, b) => a - b);
    const maps = vis.map((s) => new Map(Array.from(s.x, (v, i) => [v, s.y[i]] as const)));
    return xs.map((x) => [x, ...maps.map((m) => m.get(x) ?? NaN)]);
  };

  return (
    <figure className="chart" ref={ref}>
      <div className="row between top" style={{ marginBottom: 2, minHeight: '1.4rem', flexWrap: 'nowrap' }}>
        {p.series.length > 1 ? <Legend items={p.series.filter((s) => !s.hidden)} /> : <span className="small muted">{p.title ?? ''}</span>}
        {p.table !== false && (
          <Button size="sm" variant="quiet" icon="table" aria-label={showTable ? 'Show the chart' : 'Show the data as a table'} pressed={showTable} onClick={() => setShowTable(!showTable)} />
        )}
      </div>
      {showTable ? (
        <DataTable header={[p.xLabel, ...vis.map((s) => s.name)]} rows={tableRows()} height={H} />
      ) : (
        <svg
          width={W} height={H} role="img" aria-label={`${p.yLabel} against ${p.xLabel}: ${vis.map((s) => `${s.name} ends at ${f(s.y[s.y.length - 1])}`).join(', ')}`}
          onPointerMove={(e) => { const x = e.clientX - e.currentTarget.getBoundingClientRect().left; setHover(x >= PAD.l - 4 && x <= W - PAD.r + 4 ? x : null); }}
          onPointerLeave={() => setHover(null)}
          onClick={() => { if (hxv !== null) p.onPick?.(hxv); }}
          style={{ cursor: p.onPick ? 'pointer' : 'crosshair', touchAction: 'pan-y' }}
        >
          {yt.map((v) => <g key={v}><line className="grid" x1={PAD.l} x2={W - PAD.r} y1={sy(v)} y2={sy(v)} /><text x={PAD.l - 6} y={sy(v) + 4} textAnchor="end">{tickLabel(v)}</text></g>)}
          {xt.map((v) => <text key={v} x={sx(v)} y={H - PAD.b + 15} textAnchor="middle">{tickLabel(v)}</text>)}
          <line className="axis" x1={PAD.l} x2={W - PAD.r} y1={PAD.t + ih} y2={PAD.t + ih} />
          <text x={PAD.l + iw / 2} y={H - 2} textAnchor="middle">{p.xLabel}</text>
          <text transform={`translate(11 ${PAD.t + ih / 2}) rotate(-90)`} textAnchor="middle">{p.yLabel}</text>
          <clipPath id={clip}><rect x={PAD.l - 5} y={PAD.t - 5} width={iw + 10} height={ih + 8} /></clipPath>
          <g clipPath={`url(#${clip})`}>{vis.map((s) => s.band && <path key={`b${s.name}`} d={band(s)} fill={s.color} opacity={0.16} />)}</g>
          {p.refs?.map((r) => r.axis === 'y' ? (
            <g key={r.label}><line x1={PAD.l} x2={W - PAD.r} y1={sy(r.at)} y2={sy(r.at)} stroke={c.ink2} strokeWidth={1.5} strokeDasharray="6 4" /><text className="ref-label" x={W - PAD.r} y={sy(r.at) - 4} textAnchor="end">{r.label}</text></g>
          ) : (
            <g key={r.label}><line y1={PAD.t} y2={PAD.t + ih} x1={sx(r.at)} x2={sx(r.at)} stroke={c.ink2} strokeWidth={1.5} strokeDasharray="6 4" /><text className="ref-label" x={sx(r.at) + (sx(r.at) > W * 0.7 ? -5 : 5)} y={PAD.t + 10} textAnchor={sx(r.at) > W * 0.7 ? 'end' : 'start'}>{r.label}</text></g>
          ))}
          <g clipPath={`url(#${clip})`}>
          {vis.map((s) => <path key={s.name} d={path(s)} fill="none" stroke={s.color} strokeWidth={s.width ?? 2} strokeLinejoin="round" strokeLinecap="round" strokeDasharray={s.dash ? '2 5' : undefined} />)}
          {vis.map((s) => (s.points || s.x.length === 1) && Array.from(s.x, (x, i) => Number.isFinite(s.y[i]) && <circle key={`${s.name}${i}`} cx={sx(x)} cy={sy(s.y[i])} r={4} fill={s.color} stroke={c.panel} strokeWidth={2} />))}
          </g>
          {hxv !== null && <line x1={sx(hxv)} x2={sx(hxv)} y1={PAD.t} y2={PAD.t + ih} stroke={c.ink3} strokeWidth={1} />}
          {near.map(({ s, i }) => <circle key={s.name} cx={sx(s.x[i])} cy={sy(s.y[i])} r={4.5} fill={s.color} stroke={c.panel} strokeWidth={2} />)}
        </svg>
      )}
      {!showTable && hxv !== null && near.length > 0 && (
        <div className="tip" style={{ top: 26, left: sx(hxv) > W * 0.55 ? undefined : sx(hxv) + 12, right: sx(hxv) > W * 0.55 ? W - sx(hxv) + 12 : undefined }}>
          <div className="k">{p.xLabel} {fmt(hxv)}</div>
          {near.map(({ s, i }) => <div key={s.name}><Key color={s.color} dash={s.dash} /> {s.name}: <b>{f(s.y[i])}</b>{s.band && Number.isFinite(s.band[i]) ? ` ± ${f(s.band[i])}` : ''}</div>)}
        </div>
      )}
    </figure>
  );
}

export function Key({ color, dash, shape = 'line' }: { color: string; dash?: boolean; shape?: 'line' | 'dot' | 'box' }) {
  return (
    <svg width={shape === 'line' ? 16 : 10} height={10} aria-hidden="true" style={{ display: 'inline-block', verticalAlign: 'middle' }}>
      {shape === 'line' ? <line x1={1} x2={15} y1={5} y2={5} stroke={color} strokeWidth={2.5} strokeLinecap="round" strokeDasharray={dash ? '1 4' : undefined} />
        : shape === 'dot' ? <circle cx={5} cy={5} r={4.5} fill={color} /> : <rect width={10} height={10} rx={2} fill={color} />}
    </svg>
  );
}

export function Legend({ items, shape }: { items: { name: string; color: string; dash?: boolean }[]; shape?: 'line' | 'dot' | 'box' }) {
  return <ul className="legend">{items.map((s) => <li key={s.name}><Key color={s.color} dash={s.dash} shape={shape} />{s.name}</li>)}</ul>;
}

export function DataTable({ header, rows, height = 220, name = 'data' }: { header: string[]; rows: (number | string)[][]; height?: number; name?: string }) {
  const max = 400;
  return (
    <div>
      <div className="scroll-x" style={{ maxHeight: height, overflowY: 'auto' }}>
        <table className="data">
          <thead><tr>{header.map((h, i) => <th key={i} className="n">{h}</th>)}</tr></thead>
          <tbody>{rows.slice(0, max).map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j} className="n">{typeof v === 'number' ? fmt(v, 4) : v}</td>)}</tr>)}</tbody>
        </table>
      </div>
      <div className="row between small muted" style={{ marginTop: 4 }}>
        <span>{rows.length > max ? `First ${max} of ${rows.length} rows` : ''}</span>
        <Button size="sm" variant="quiet" icon="down" onClick={() => download(`${name}.csv`, toCsv(header, rows), 'text/csv')}>Download CSV</Button>
      </div>
    </div>
  );
}

/** Counts per bin with a hover readout. Values are drawn as touching bars separated by the surface. */
export function Histogram(p: { lo: number; hi: number; counts: ArrayLike<number>; label: string; color?: string; height?: number; markers?: { at: number; label: string }[]; overlay?: { lo: number; hi: number; counts: ArrayLike<number>; name: string } }) {
  const [ref, W] = useWidth<HTMLDivElement>(200);
  const c = useColors();
  const [h, setH] = useState<number | null>(null);
  const H = p.height ?? 84;
  const n = p.counts.length;
  const max = Math.max(1e-9, ...Array.from(p.counts));
  const bw = W / n;
  const col = p.color ?? c.cat[0];
  const at = (v: number) => ((v - p.lo) / (p.hi - p.lo)) * W;
  const total = Array.from(p.counts).reduce((a, b) => a + b, 0) || 1;
  return (
    <figure className="chart" ref={ref}>
      <figcaption className="small muted" style={{ minHeight: '1.3rem' }}>
        {h === null ? p.label : `${fmt(p.lo + (h / n) * (p.hi - p.lo))} to ${fmt(p.lo + ((h + 1) / n) * (p.hi - p.lo))}: ${((100 * p.counts[h]) / total).toFixed(1)}%`}
      </figcaption>
      <svg width={W} height={H} role="img" aria-label={`Histogram of ${p.label}, from ${fmt(p.lo)} to ${fmt(p.hi)}`} onPointerMove={(e) => setH(Math.max(0, Math.min(n - 1, Math.floor((e.clientX - e.currentTarget.getBoundingClientRect().left) / bw))))} onPointerLeave={() => setH(null)}>
        {p.lo < 0 && p.hi > 0 && <line className="grid" x1={at(0)} x2={at(0)} y1={0} y2={H - 16} />}
        {Array.from(p.counts, (v, i) => {
          const hh = (v / max) * (H - 20);
          return v > 0 && <rect key={i} x={i * bw + 0.5} width={Math.max(1, bw - 1)} y={H - 16 - hh} height={hh} rx={Math.min(2, bw / 3)} fill={col} opacity={h === null || h === i ? 1 : 0.5} />;
        })}
        {p.markers?.map((m) => m.at >= p.lo && m.at <= p.hi && <g key={m.label}><line x1={at(m.at)} x2={at(m.at)} y1={0} y2={H - 16} stroke={c.ink2} strokeWidth={1.5} strokeDasharray="6 4" /><text x={at(m.at) + 4} y={9}>{m.label}</text></g>)}
        <line className="axis" x1={0} x2={W} y1={H - 16} y2={H - 16} />
        <text x={0} y={H - 3}>{fmt(p.lo, 2)}</text>
        <text x={W} y={H - 3} textAnchor="end">{fmt(p.hi, 2)}</text>
        {p.lo < 0 && p.hi > 0 && at(0) > 40 && at(0) < W - 40 && <text x={at(0)} y={H - 3} textAnchor="middle">0</text>}
      </svg>
    </figure>
  );
}

/** Horizontal bars with the value at the tip. Negative values extend left from a shared baseline. */
export function Bars(p: { items: { label: ReactNode; key: string; value: number; color?: string; note?: string; sd?: number }[]; format?(v: number): string; max?: number; labelWidth?: string; signed?: boolean }) {
  const c = useColors();
  const f = p.format ?? ((v: number) => fmt(v));
  const m = p.max ?? Math.max(1e-12, ...p.items.map((i) => Math.abs(i.value) + (i.sd ?? 0)));
  const neg = p.signed ?? p.items.some((i) => i.value < 0);
  return (
    <div role="list" style={{ display: 'grid', gridTemplateColumns: `${p.labelWidth ?? 'minmax(5rem, max-content)'} minmax(0,1fr) 4.2rem`, gap: '0.3rem 0.6rem', alignItems: 'center', fontSize: '0.92rem' }}>
      {p.items.map((i) => {
        const w = (Math.min(Math.abs(i.value), m) / m) * (neg ? 50 : 100);
        const left = neg ? (i.value < 0 ? 50 - w : 50) : 0;
        return (
          <div key={i.key} role="listitem" style={{ display: 'contents' }} title={i.note}>
            <span style={{ overflowWrap: 'anywhere', lineHeight: 1.25 }}>{i.label}</span>
            <span style={{ position: 'relative', height: 14, background: c.sunk, borderRadius: 3 }}>
              <span style={{ position: 'absolute', left: `${left}%`, width: `${w}%`, top: 0, bottom: 0, background: i.color ?? c.cat[0], borderRadius: i.value < 0 ? '4px 0 0 4px' : '0 4px 4px 0' }} />
              {i.sd ? <span style={{ position: 'absolute', left: `${left + w - (i.sd / m) * (neg ? 50 : 100)}%`, width: `${2 * (i.sd / m) * (neg ? 50 : 100)}%`, top: 6, height: 2, background: c.ink }} /> : null}
            </span>
            <span style={{ textAlign: 'right', fontWeight: 600 }}>{f(i.value)}</span>
          </div>
        );
      })}
    </div>
  );
}
