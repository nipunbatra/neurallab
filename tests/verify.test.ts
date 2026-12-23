import { describe, expect, it } from 'vitest';
import { CHECKS, gap, runCheck } from '../src/verify/checks';

describe('the checks shown on the verification page', () => {
  it.each(CHECKS.map((c) => [`${c.group}: ${c.name}`, c] as const))('%s', (_, c) => {
    const r = runCheck(c);
    expect(r.problem).toBeUndefined();
    expect(r.ok, `error ${r.error}, limit ${r.limit}`).toBe(true);
  });
  it('fail when they should', () => {
    expect(gap([1, 2], [1])).toBe(Infinity);
    expect(gap([NaN], [1])).toBe(Infinity);
    expect(gap([1, 5], [1, 4])).toBeCloseTo(0.25);
    expect(runCheck({ id: 'a', group: 'training', name: '', limit: 1e-3, run: () => 0.1 }).ok).toBe(false);
    expect(runCheck({ id: 'a', group: 'training', name: '', limit: 1e-3, run: () => NaN }).ok).toBe(false);
    expect(runCheck({ id: 'a', group: 'training', name: '', limit: null, run: () => { throw new Error('x'); } })).toMatchObject({ ok: false, problem: 'x' });
  });
  it('have unique ids', () => expect(new Set(CHECKS.map((c) => c.id)).size).toBe(CHECKS.length));
});
