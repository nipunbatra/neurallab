import {
  useEffect, useId, useLayoutEffect, useRef, useState, type ButtonHTMLAttributes, type CSSProperties, type ReactNode,
} from 'react';
import { fmt } from './format';
import { usePrefs, type Mode } from './theme';

const PATHS: Record<string, ReactNode> = {
  play: <path d="M4 2.6v10.8a.7.7 0 0 0 1.07.6l8.4-5.4a.7.7 0 0 0 0-1.2l-8.4-5.4A.7.7 0 0 0 4 2.6Z" fill="currentColor" />,
  pause: <path d="M3.5 2h3v12h-3zM9.5 2h3v12h-3z" fill="currentColor" />,
  step: <path d="M3 2.8v10.4a.6.6 0 0 0 .95.5L10 9.3V13h2.6V3H10v3.7L3.95 2.3A.6.6 0 0 0 3 2.8Z" fill="currentColor" />,
  epoch: <path d="M2 3v10l5-4v4l5-4v4h2V3h-2v4L7 3v4L2 3Z" fill="currentColor" />,
  reset: <path d="M8 2.5A5.5 5.5 0 1 1 2.9 6M2.5 2.5v4h4" />,
  menu: <path d="M2 4h12M2 8h12M2 12h12" />,
  close: <path d="m3.5 3.5 9 9m0-9-9 9" />,
  check: <path d="m3 8.5 3.3 3.3L13 4.8" />,
  warn: <path d="M8 2.2 14.3 13.4H1.7L8 2.2ZM8 6.5v3.2M8 11.6v.1" />,
  bad: <path d="M8 1.8a6.2 6.2 0 1 0 0 12.4A6.2 6.2 0 0 0 8 1.8ZM8 4.8v4M8 11.1v.1" />,
  info: <path d="M8 1.8a6.2 6.2 0 1 0 0 12.4A6.2 6.2 0 0 0 8 1.8ZM8 7.3v4M8 4.9V5" />,
  sun: <path d="M8 5a3 3 0 1 0 0 6 3 3 0 0 0 0-6ZM8 1v1.6M8 13.4V15M1 8h1.6M13.4 8H15M3 3l1.2 1.2M11.8 11.8 13 13M13 3l-1.2 1.2M4.2 11.8 3 13" />,
  moon: <path d="M13.5 9.6A5.8 5.8 0 0 1 6.4 2.5a5.8 5.8 0 1 0 7.1 7.1Z" />,
  link: <path d="M6.5 9.5 9.5 6.5M7 4.5l1.6-1.6a3.2 3.2 0 0 1 4.5 4.5L11.5 9M9 11.5l-1.6 1.6a3.2 3.2 0 0 1-4.5-4.5L4.500 7" />,
  save: <path d="M3 2.5h8l2.5 2.5v8.500H3zM5.500 2.500V6h4.500V2.500M5 13.500V9.500h6v4" />,
  down: <path d="M8 2v8.500M4.500 7.500 8 11l3.500-3.500M2.500 13.500h11" />,
  up: <path d="M8 11V2.500M4.500 6 8 2.500 11.500 6M2.500 13.500h11" />,
  lock: <path d="M4 7.500h8v6H4zM5.500 7.500V5a2.500 2.500 0 0 1 5 0v2.500" />,
  code: <path d="m5.500 4-4 4 4 4M10.500 4l4 4-4 4" />,
  table: <path d="M2 3h12v10H2zM2 6.500h12M2 9.800h12M6.500 3v10" />,
  trash: <path d="M2.500 4.500h11M6 4.500V2.500h4v2M4 4.500l.7 9h6.600l.7-9M6.700 7v4M9.300 7v4" />,
  pencil: <path d="m2.500 13.500.7-3L10.500 3.200l2.300 2.300-7.300 7.300-3 .7Z" />,
};
export type IconName = keyof typeof PATHS;
export function Icon({ name }: { name: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.600" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {PATHS[name]}
    </svg>
  );
}

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'quiet';
  size?: 'sm';
  icon?: string;
  pressed?: boolean;
}
/** With an icon and no children, pass aria-label. */
export function Button({ variant, size, icon, pressed, children, className = '', ...rest }: ButtonProps) {
  return (
    <button
      type="button" aria-pressed={pressed} title={children ? undefined : rest['aria-label']}
      className={`btn ${variant ?? ''} ${size ?? ''} ${icon && !children ? 'icon' : ''} ${className}`} {...rest}
    >
      {icon && <Icon name={icon} />}
      {children}
    </button>
  );
}

export interface Option<T extends string | number> {
  value: T;
  label: string;
}

export function Segmented<T extends string | number>(p: {
  label: string; value: T; options: Option<NoInfer<T>>[]; onChange(v: NoInfer<T>): void; fill?: boolean; showLabel?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const move = (d: number) => {
    const i = p.options.findIndex((o) => o.value === p.value);
    const n = (i + d + p.options.length) % p.options.length;
    p.onChange(p.options[n].value);
    (ref.current?.children[n] as HTMLElement)?.focus();
  };
  const seg = (
    <div
      ref={ref} role="radiogroup" aria-label={p.label} className={`seg ${p.fill ? 'fill' : ''}`}
      onKeyDown={(e) => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { e.preventDefault(); move(1); }
        if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { e.preventDefault(); move(-1); }
      }}
    >
      {p.options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={o.value === p.value} tabIndex={o.value === p.value ? 0 : -1} onClick={() => p.onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
  return p.showLabel ? <div className="field"><span className="label">{p.label}</span>{seg}</div> : seg;
}

export function Select<T extends string | number>(p: {
  label: string; value: T; options: Option<NoInfer<T>>[]; onChange(v: NoInfer<T>): void; hint?: ReactNode; hideLabel?: boolean; disabled?: boolean;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id} className={p.hideLabel ? 'sr' : ''}>{p.label}</label>
      <select id={id} value={p.value} disabled={p.disabled} onChange={(e) => p.onChange(p.options[e.target.selectedIndex].value)}>
        {p.options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
      {p.hint && <span className="hint">{p.hint}</span>}
    </div>
  );
}

/** A number typed directly; commits on Enter or blur and keeps the last valid value otherwise. */
export function NumberInput(p: { label: string; value: number; onChange(v: number): void; min?: number; max?: number; int?: boolean; wide?: boolean; digits?: number; id?: string }) {
  const show = (v: number) => (p.int ? String(Math.round(v)) : String(+v.toPrecision(p.digits ?? 4)));
  const [text, setText] = useState(show(p.value));
  const editing = useRef(false);
  useEffect(() => { if (!editing.current) setText(show(p.value)); }, [p.value]);
  const commit = () => {
    editing.current = false;
    let v = Number(text.replace('−', '-'));
    if (text.trim() === '' || !Number.isFinite(v)) return setText(show(p.value));
    if (p.int) v = Math.round(v);
    v = Math.min(p.max ?? Infinity, Math.max(p.min ?? -Infinity, v));
    setText(show(v));
    if (v !== p.value) p.onChange(v);
  };
  return (
    <input
      id={p.id} className={`num ${p.wide ? 'wide' : ''}`} inputMode="decimal" aria-label={p.label} value={text}
      onFocus={(e) => { editing.current = true; e.target.select(); }} onChange={(e) => setText(e.target.value)} onBlur={commit}
      onKeyDown={(e) => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); }}
    />
  );
}

export function Slider(p: {
  label: ReactNode; name?: string; value: number; min: number; max: number; step?: number; log?: boolean; int?: boolean;
  onChange(v: number): void; hint?: ReactNode; disabled?: boolean; format?(v: number): string;
}) {
  const id = useId();
  const name = p.name ?? (typeof p.label === 'string' ? p.label : 'value');
  const to = (v: number) => (p.log ? Math.log10(Math.max(v, p.min)) : v);
  const from = (u: number) => {
    const v = p.log ? 10 ** u : u;
    return p.int ? Math.round(v) : p.log ? +v.toPrecision(2) : v;
  };
  const lo = to(p.min);
  const hi = to(p.max);
  const u = Math.min(hi, Math.max(lo, to(p.value)));
  return (
    <div className="field">
      <div className="field-top">
        <label htmlFor={id}>{p.label}</label>
        {p.format ? <span className="num" style={{ width: 'auto', background: 'none' }}>{p.format(p.value)}</span> : <NumberInput label={`${name}, exact value`} value={p.value} min={p.min} max={p.max} int={p.int} onChange={p.onChange} />}
      </div>
      <input
        id={id} type="range" min={lo} max={hi} step={p.log ? (hi - lo) / 200 : p.step ?? (p.int ? 1 : (hi - lo) / 100)} value={u} disabled={p.disabled}
        style={{ '--p': `${((u - lo) / (hi - lo || 1)) * 100}%` } as CSSProperties} aria-valuetext={p.format?.(p.value) ?? fmt(p.value)}
        onChange={(e) => p.onChange(from(Number(e.target.value)))}
      />
      {p.hint && <span className="hint">{p.hint}</span>}
    </div>
  );
}

export function Check(p: { label: ReactNode; checked: boolean; onChange(v: boolean): void; disabled?: boolean }) {
  return (
    <label className="check">
      <input type="checkbox" checked={p.checked} disabled={p.disabled} onChange={(e) => p.onChange(e.target.checked)} />
      <span>{p.label}</span>
    </label>
  );
}

export function Stepper(p: { label: string; value: number; min: number; max: number; onChange(v: number): void }) {
  return (
    <span className="stepper" role="group" aria-label={p.label}>
      <button type="button" aria-label={`Fewer ${p.label}`} disabled={p.value <= p.min} onClick={() => p.onChange(p.value - 1)}>−</button>
      <output aria-live="polite">{p.value}</output>
      <button type="button" aria-label={`More ${p.label}`} disabled={p.value >= p.max} onClick={() => p.onChange(p.value + 1)}>+</button>
    </span>
  );
}

export function Tabs<T extends string>(p: { label: string; value: T; options: Option<NoInfer<T>>[]; onChange(v: NoInfer<T>): void }) {
  return (
    <div className="tabs" role="tablist" aria-label={p.label}>
      {p.options.map((o) => (
        <button key={o.value} type="button" role="tab" aria-selected={o.value === p.value} onClick={() => p.onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  );
}

export function Panel(p: { title?: ReactNode; note?: ReactNode; actions?: ReactNode; children?: ReactNode; className?: string; w?: 3 | 4 | 5 | 6 | 7 | 8 | 9 | 12; id?: string }) {
  return (
    <section id={p.id} className={`panel ${p.w ? `w${p.w}` : ''} ${p.className ?? ''}`}>
      {(p.title || p.actions) && (
        <div className="panel-head">
          {p.title && <h2>{p.title}</h2>}
          {p.actions && <div className="row tight">{p.actions}</div>}
        </div>
      )}
      {p.note && <p className="panel-note">{p.note}</p>}
      {p.children}
    </section>
  );
}

/** A titled, collapsible run of controls inside a side panel. */
export function Group(p: { title: string; open?: boolean; children: ReactNode }) {
  return (
    <details className="group" open={p.open ?? true}>
      <summary>{p.title}</summary>
      <div className="stack">{p.children}</div>
    </details>
  );
}

export function Note({ kind = 'info', children }: { kind?: 'info' | 'good' | 'warn' | 'bad'; children: ReactNode }) {
  return (
    <div className={`note ${kind}`} role={kind === 'bad' ? 'alert' : undefined}>
      <Icon name={kind === 'good' ? 'check' : kind} />
      <div>{children}</div>
    </div>
  );
}

export function Stats({ items }: { items: { label: string; value: ReactNode; sub?: ReactNode }[] }) {
  return (
    <dl className="stats">
      {items.map((s) => (
        <div className="stat" key={s.label}><dt>{s.label}</dt><dd>{s.value} {s.sub && <small>{s.sub}</small>}</dd></div>
      ))}
    </dl>
  );
}

export function Modal(p: { open: boolean; title: string; onClose(): void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current!;
    if (p.open && !d.open) d.showModal();
    if (!p.open && d.open) d.close();
  }, [p.open]);
  return (
    <dialog ref={ref} aria-label={p.title} onClose={p.onClose} onClick={(e) => { if (e.target === ref.current) p.onClose(); }}>
      {p.open && (
        <div className="dialog-body">
          <div className="panel-head"><h2>{p.title}</h2><Button variant="quiet" size="sm" icon="close" aria-label="Close" onClick={p.onClose} /></div>
          {p.children}
        </div>
      )}
    </dialog>
  );
}

/** Standard page for every lab except the playground: heading, optional controls column, panels. */
/**
 * `fold` decides whether the settings fold away on narrow screens. Left out, they fold
 * unless they contain the button that starts the work.
 */
export function Lab(p: { title: string; lead: ReactNode; controls?: ReactNode; toolbar?: ReactNode; fold?: boolean; children: ReactNode }) {
  // Only used on narrow screens, where the settings fold away above the results.
  const [open, setOpen] = useState(false);
  return (
    <div className="page">
      <header className="page-head">
        <div className="grow"><h1>{p.title}</h1><p>{p.lead}</p></div>
        {p.toolbar && <div className="row">{p.toolbar}</div>}
      </header>
      {p.controls ? (
        <div className="lab-grid" data-fold={p.fold}><button type="button" className="side-toggle panel" aria-expanded={open} onClick={() => setOpen(!open)}>Settings<svg viewBox="0 0 12 8" width="12" height="8" aria-hidden><path d={open ? 'M1 7l5-5 5 5' : 'M1 1l5 5 5-5'} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg></button><aside className="side panel" aria-label="Controls" data-open={open}>{p.controls}</aside><div className="panels">{p.children}</div></div>
      ) : <div className="panels">{p.children}</div>}
    </div>
  );
}

const MODE_RANK: Record<Mode, number> = { beginner: 0, presentation: 0, advanced: 1, research: 2 };
/** Renders children only at or above a disclosure level. */
export function Level({ from, children }: { from: 'advanced' | 'research'; children: ReactNode }) {
  const mode = usePrefs((s) => s.mode);
  return MODE_RANK[mode] >= MODE_RANK[from] ? <>{children}</> : null;
}

/** Measured width of an element, for charts that draw in real pixels. */
export function useWidth<T extends HTMLElement>(initial = 320): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(initial);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const o = new ResizeObserver(([e]) => setW(Math.max(40, Math.round(e.contentRect.width))));
    o.observe(el);
    setW(Math.max(40, Math.round(el.getBoundingClientRect().width)));
    return () => o.disconnect();
  }, []);
  return [ref, w];
}

let toastTimer = 0;
export function toast(message: string): void {
  let el = document.querySelector<HTMLElement>('.toast');
  if (!el) {
    el = document.createElement('div');
    el.className = 'toast';
    el.setAttribute('role', 'status');
    document.body.append(el);
  }
  el.textContent = message;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => el!.remove(), 3500);
}

export function download(name: string, content: string | Blob, type = 'text/plain'): void {
  const url = URL.createObjectURL(content instanceof Blob ? content : new Blob([content], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Shared start, pause, step and reset controls for labs that train in a worker. */
export function RunBar(p: {
  running: boolean; onToggle(): void; onStep?(): void; onReset(): void; busy?: string | null; stepLabel?: string; disabled?: boolean;
  stats?: { label: string; value: ReactNode; sub?: ReactNode }[]; children?: ReactNode; engine?: string; verb?: string;
}) {
  const more = (p.engine || p.children) && <>{p.engine && <span className="engine-chip" title="The engine that is computing right now">{p.engine}</span>}{p.children && <span className="row tight">{p.children}</span>}</>;
  return (
    <>
    <div className="transport" role="toolbar" aria-label="Training controls" style={{ gridColumn: '1 / -1', marginBottom: 0 }}>
      <Button variant="primary" icon={p.running ? 'pause' : 'play'} disabled={p.disabled || !!p.busy} onClick={p.onToggle} style={{ minWidth: '6.4rem' }}>{p.running ? 'Pause' : p.verb ?? 'Train'}</Button>
      <span className="row tight">
        {p.onStep && <Button icon="step" aria-label={p.stepLabel ?? 'Take one step'} disabled={p.disabled || !!p.busy} onClick={p.onStep} />}
        <Button icon="reset" aria-label="Reset" disabled={!!p.busy} onClick={p.onReset} />
      </span>
      {p.stats && <Stats items={p.stats} />}
      {p.busy && <span className="muted small" role="status">{p.busy}…</span>}
      <span className="grow" />
      {more && <span className="row hide-sm">{more}</span>}
    </div>
    {more && <div className="row show-sm">{more}</div>}
    </>
  );
}

/** Progress of a batch of runs, with a stop button. */
export function Progress({ value, label, onStop }: { value: number; label: string; onStop?(): void }) {
  return (
    <div className="row" role="status" style={{ flexWrap: 'nowrap' }}>
      <div style={{ flex: 1, height: 6, background: 'var(--sunk)', borderRadius: 3, overflow: 'hidden' }}><div style={{ width: `${Math.round(value * 100)}%`, height: '100%', background: 'var(--c0)' }} /></div>
      <span className="small muted">{label}</span>
      {onStop && <Button size="sm" onClick={onStop}>Stop</Button>}
    </div>
  );
}
