/** Two-sample measurements, computed the same way for every generative model. */

function meanDistance(A: ArrayLike<number>, B: ArrayLike<number>): number {
  const n = A.length / 2;
  const m = B.length / 2;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const x = A[2 * i];
    const y = A[2 * i + 1];
    for (let j = 0; j < m; j++) {
      const dx = x - B[2 * j];
      const dy = y - B[2 * j + 1];
      s += Math.sqrt(dx * dx + dy * dy);
    }
  }
  return s / (n * m);
}

/**
 * Energy distance 2E|X−Y| − E|X−X′| − E|Y−Y′| (Székely and Rizzo), estimated from two samples.
 * It is zero only when the distributions agree, but a finite sample of the true distribution
 * still scores a little above zero: compare against that floor, not against zero.
 */
export function energyDistance(A: ArrayLike<number>, B: ArrayLike<number>, selfB?: number): number {
  return 2 * meanDistance(A, B) - meanDistance(A, A) - (selfB ?? meanDistance(B, B));
}
export const selfDistance = (A: ArrayLike<number>): number => meanDistance(A, A);

/** Squared distance from every point to its k-th nearest other point in the same set. */
function kthDistance(A: ArrayLike<number>, k: number): Float64Array {
  const n = A.length / 2;
  const out = new Float64Array(n);
  const best = new Float64Array(k);
  for (let i = 0; i < n; i++) {
    best.fill(Infinity);
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const d = (A[2 * i] - A[2 * j]) ** 2 + (A[2 * i + 1] - A[2 * j + 1]) ** 2;
      if (d >= best[k - 1]) continue;
      let q = k - 1;
      while (q > 0 && best[q - 1] > d) { best[q] = best[q - 1]; q--; }
      best[q] = d;
    }
    out[i] = best[k - 1];
  }
  return out;
}

/**
 * Precision: share of generated points inside the k-neighbour ball of some real point.
 * Coverage: share of real points whose own k-neighbour ball contains a generated point.
 * Low precision means implausible samples; low coverage means missing parts of the data.
 */
export function precisionCoverage(real: ArrayLike<number>, fake: ArrayLike<number>, k = 5): { precision: number; coverage: number } {
  const r2 = kthDistance(real, k);
  const n = r2.length;
  const m = fake.length / 2;
  const hit = new Uint8Array(n);
  let ok = 0;
  for (let j = 0; j < m; j++) {
    let inside = false;
    for (let i = 0; i < n; i++)
      if ((real[2 * i] - fake[2 * j]) ** 2 + (real[2 * i + 1] - fake[2 * j + 1]) ** 2 <= r2[i]) { hit[i] = 1; inside = true; }
    if (inside) ok++;
  }
  let c = 0;
  for (const h of hit) c += h;
  return { precision: ok / m, coverage: c / n };
}

/** Share of generated points nearest each mode and within `radius` of it. */
export function modeShares(fake: ArrayLike<number>, modes: number[][], radius: number): { shares: number[]; stray: number } {
  const shares = modes.map(() => 0);
  const m = fake.length / 2;
  let stray = 0;
  for (let j = 0; j < m; j++) {
    let b = -1;
    let bd = radius * radius;
    modes.forEach(([x, y], k) => {
      const d = (fake[2 * j] - x) ** 2 + (fake[2 * j + 1] - y) ** 2;
      if (d < bd) { bd = d; b = k; }
    });
    if (b < 0) stray += 1 / m;
    else shares[b] += 1 / m;
  }
  return { shares, stray };
}
