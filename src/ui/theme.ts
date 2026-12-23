/** Theme state and colour maths. CSS custom properties are the only source of colour; canvases read them from here. */
import { useMemo } from 'react';
import { create } from 'zustand';
import { persist } from 'zustand/middleware';

export type Mode = 'beginner' | 'advanced' | 'research' | 'presentation';
export type Theme = 'light' | 'dark';

interface Prefs {
  mode: Mode;
  theme: Theme;
  setMode(m: Mode): void;
  setTheme(t: Theme): void;
}

const system: Theme = typeof matchMedia !== 'undefined' && matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';

export const usePrefs = create<Prefs>()(
  persist(
    (set) => ({ mode: 'beginner', theme: system, setMode: (mode) => set({ mode }), setTheme: (theme) => set({ theme }) }),
    { name: 'neurallab-prefs' },
  ),
);

const RANK: Record<Mode, number> = { beginner: 0, presentation: 0, advanced: 1, research: 2 };
/** True when the current mode shows controls meant for `level` and above. */
export const useLevel = (level: 'advanced' | 'research'): boolean => usePrefs((s) => RANK[s.mode] >= RANK[level]);

export function applyPrefs(p: Pick<Prefs, 'mode' | 'theme'>): void {
  document.documentElement.dataset.theme = p.theme;
  document.documentElement.dataset.mode = p.mode;
}

export type RGB = [number, number, number];

export interface Colors {
  ink: string; ink2: string; ink3: string; line: string; lineStrong: string; panel: string; sunk: string; mid: string; depth: string;
  focus: string; bad: string; good: string; warn: string;
  /** Categorical order for classes and series; fixed, never cycled. */
  cat: string[];
  catRgb: RGB[];
  panelRgb: RGB;
  midRgb: RGB;
  /** 257 steps from negative (class A teal) through neutral to positive (class B amber). */
  diverging: Uint8ClampedArray;
  /** 256 steps from the panel surface to deep teal. */
  sequential: Uint8ClampedArray;
}

const cache = new Map<string, Colors>();

export function readColors(theme: Theme): Colors {
  const hit = cache.get(theme);
  if (hit) return hit;
  const css = getComputedStyle(document.documentElement);
  const v = (n: string) => css.getPropertyValue(`--${n}`).trim();
  const cat = [0, 1, 2, 3, 4, 5].map((i) => v(`c${i}`));
  const c: Colors = {
    ink: v('ink'), ink2: v('ink-2'), ink3: v('ink-3'), line: v('line'), lineStrong: v('line-strong'), panel: v('panel'), sunk: v('sunk'),
    mid: v('mid'), depth: v('depth'), focus: v('focus'), bad: v('bad'), good: v('good'), warn: v('warn'),
    cat, catRgb: cat.map(hexToRgb), panelRgb: hexToRgb(v('panel')), midRgb: hexToRgb(v('mid')),
    diverging: ramp([cat[0], v('mid'), cat[1]], 257),
    sequential: ramp([theme === 'light' ? '#f4f8f7' : '#16303a', theme === 'light' ? '#54b3a9' : '#15807a', theme === 'light' ? '#0a4048' : '#c8f2ec'], 256),
  };
  cache.set(theme, c);
  return c;
}

export function useColors(): Colors {
  const theme = usePrefs((s) => s.theme);
  return useMemo(() => {
    applyPrefs(usePrefs.getState());
    return readColors(theme);
  }, [theme]);
}

export function hexToRgb(h: string): RGB {
  const s = h.replace('#', '');
  return [parseInt(s.slice(0, 2), 16), parseInt(s.slice(2, 4), 16), parseInt(s.slice(4, 6), 16)];
}

// OKLab interpolation keeps ramps even in lightness.
const lin = (u: number) => ((u /= 255) <= 0.04045 ? u / 12.92 : ((u + 0.055) / 1.055) ** 2.4);
const gam = (u: number) => 255 * (u <= 0.0031308 ? 12.92 * u : 1.055 * u ** (1 / 2.4) - 0.055);
function toOklab([r, g, b]: RGB): RGB {
  const R = lin(r), G = lin(g), B = lin(b);
  const l = Math.cbrt(0.4122214708 * R + 0.5363325363 * G + 0.0514459929 * B);
  const m = Math.cbrt(0.2119034982 * R + 0.6806995451 * G + 0.1073969566 * B);
  const s = Math.cbrt(0.0883024619 * R + 0.2817188376 * G + 0.6299787005 * B);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
function fromOklab([L, a, b]: RGB): RGB {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [gam(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s), gam(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s), gam(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s)];
}
export function mixRgb(a: RGB, b: RGB, t: number): RGB {
  const x = toOklab(a), y = toOklab(b);
  return fromOklab([x[0] + (y[0] - x[0]) * t, x[1] + (y[1] - x[1]) * t, x[2] + (y[2] - x[2]) * t]);
}
function ramp(stops: string[], n: number): Uint8ClampedArray {
  const s = stops.map(hexToRgb);
  const out = new Uint8ClampedArray(n * 3);
  for (let i = 0; i < n; i++) {
    const u = (i / (n - 1)) * (s.length - 1);
    const k = Math.min(s.length - 2, Math.floor(u));
    out.set(mixRgb(s[k], s[k + 1], u - k), i * 3);
  }
  return out;
}

/** Colour for v in [−1, 1] on the diverging ramp. */
export function divergingCss(c: Colors, v: number): string {
  const i = Math.round((Math.max(-1, Math.min(1, v)) + 1) * 128) * 3;
  return `rgb(${c.diverging[i]} ${c.diverging[i + 1]} ${c.diverging[i + 2]})`;
}
export function sequentialCss(c: Colors, v: number): string {
  const i = Math.round(Math.max(0, Math.min(1, v)) * 255) * 3;
  return `rgb(${c.sequential[i]} ${c.sequential[i + 1]} ${c.sequential[i + 2]})`;
}
/** Black or white, whichever contrasts more with an rgb() string. The better one always reaches 4.5 to 1. */
export function textOn(css: string): string {
  const [r, g, b] = css.match(/[\d.]+/g)!.map(Number);
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b) > 0.179 ? '#000000' : '#ffffff';
}
