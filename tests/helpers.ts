import { readFileSync } from 'node:fs';
import { expect } from 'vitest';
import { Tensor } from '../src/engine/tensor';

export interface Arr { shape: number[]; data: number[] }
export const fixture = (name: string) => JSON.parse(readFileSync(new URL(`./fixtures/${name}.json`, import.meta.url), 'utf8'));
export const T = (a: Arr, grad = false) => new Tensor(Float64Array.from(a.data), a.shape, grad);

/** Largest absolute difference, scaled by max(1, |expected|). */
export function maxError(a: ArrayLike<number>, b: ArrayLike<number>): number {
  expect(a.length).toBe(b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]) / Math.max(1, Math.abs(b[i])));
  return m;
}
export const close = (a: ArrayLike<number>, b: ArrayLike<number>, tol = 1e-9) => expect(maxError(a, b)).toBeLessThan(tol);
