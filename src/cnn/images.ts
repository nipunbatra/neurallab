/** Small image operations on single-channel images stored row by row. */

/** Bilinear sample with zero outside the image; coordinates are in pixels, with centres at .5. */
function sample(px: ArrayLike<number>, size: number, y: number, x: number): number {
  const fy = y - 0.5;
  const fx = x - 0.5;
  const r = Math.floor(fy);
  const c = Math.floor(fx);
  const a = fy - r;
  const b = fx - c;
  const at = (i: number, j: number) => (i < 0 || j < 0 || i >= size || j >= size ? 0 : px[i * size + j]);
  return (1 - a) * ((1 - b) * at(r, c) + b * at(r, c + 1)) + a * ((1 - b) * at(r + 1, c) + b * at(r + 1, c + 1));
}

/**
 * Prepares a drawing the way MNIST was prepared: scale the ink to fit a 20-pixel box,
 * then move its centre of mass to the middle of the image. Returns null for an empty drawing.
 */
export function centreDigit(px: ArrayLike<number>, size = 28): Float32Array | null {
  let r0 = size, r1 = -1, c0 = size, c1 = -1, mass = 0, my = 0, mx = 0;
  for (let r = 0; r < size; r++)
    for (let c = 0; c < size; c++) {
      const v = px[r * size + c];
      mass += v;
      my += v * (r + 0.5);
      mx += v * (c + 0.5);
      if (v > 0.1) { r0 = Math.min(r0, r); r1 = Math.max(r1, r); c0 = Math.min(c0, c); c1 = Math.max(c1, c); }
    }
  if (r1 < 0) return null;
  my /= mass;
  mx /= mass;
  const scale = ((20 / 28) * size) / Math.max(r1 - r0 + 1, c1 - c0 + 1);
  const out = new Float32Array(size * size);
  const S = 4; // sub-samples per axis, so shrinking does not skip thin strokes
  let peak = 0;
  for (let r = 0; r < size; r++)
    for (let c = 0; c < size; c++) {
      let v = 0;
      for (let i = 0; i < S; i++)
        for (let j = 0; j < S; j++)
          v += sample(px, size, my + (r + (i + 0.5) / S - size / 2) / scale, mx + (c + (j + 0.5) / S - size / 2) / scale);
      out[r * size + c] = v / (S * S);
      peak = Math.max(peak, v / (S * S));
    }
  if (peak > 0) for (let i = 0; i < out.length; i++) out[i] = Math.min(1, out[i] / peak);
  return out;
}

/** Moves an image by whole pixels; what leaves is lost and what enters is empty. */
export function shiftImage(px: ArrayLike<number>, size: number, dx: number, dy: number, out = new Float32Array(size * size), at = 0, from = 0): Float32Array {
  for (let r = 0; r < size; r++)
    for (let c = 0; c < size; c++) {
      const y = r - dy;
      const x = c - dx;
      out[at + r * size + c] = y >= 0 && y < size && x >= 0 && x < size ? px[from + y * size + x] : 0;
    }
  return out;
}

/** Adds a soft round dab of ink, or removes it when `erase` is set. Returns a new image. */
export function dab(px: Float32Array, size: number, y: number, x: number, radius: number, erase = false): Float32Array {
  const out = px.slice();
  for (let r = Math.max(0, Math.floor(y - radius - 1)); r < Math.min(size, y + radius + 1); r++)
    for (let c = Math.max(0, Math.floor(x - radius - 1)); c < Math.min(size, x + radius + 1); c++) {
      const d = Math.hypot(r + 0.5 - y, c + 0.5 - x);
      const v = Math.max(0, Math.min(1, radius + 0.5 - d));
      const i = r * size + c;
      out[i] = erase ? Math.min(out[i], 1 - v) : Math.max(out[i], v);
    }
  return out;
}

/** Slides a k×k filter over the image without flipping it (cross-correlation, as convolutional layers do), with zeros outside. */
export function filterImage(px: ArrayLike<number>, size: number, w: ArrayLike<number>, k: number): Float32Array {
  const out = new Float32Array(size * size);
  const p = (k - 1) >> 1;
  for (let r = 0; r < size; r++)
    for (let c = 0; c < size; c++) {
      let s = 0;
      for (let u = 0; u < k; u++)
        for (let v = 0; v < k; v++) {
          const y = r + u - p;
          const x = c + v - p;
          if (y >= 0 && y < size && x >= 0 && x < size) s += px[y * size + x] * w[u * k + v];
        }
      out[r * size + c] = s;
    }
  return out;
}

export const FILTERS: { id: string; label: string; about: string; w: number[] }[] = [
  { id: 'identity', label: 'Identity', about: 'Copies the image.', w: [0, 0, 0, 0, 1, 0, 0, 0, 0] },
  { id: 'blur', label: 'Blur', about: 'Averages each pixel with its neighbours.', w: [1, 2, 1, 2, 4, 2, 1, 2, 1].map((v) => v / 16) },
  { id: 'sharpen', label: 'Sharpen', about: 'Exaggerates the difference from the neighbours.', w: [0, -1, 0, -1, 5, -1, 0, -1, 0] },
  { id: 'sobelx', label: 'Sobel, left to right', about: 'Responds to vertical edges: positive where ink begins, negative where it ends.', w: [-1, 0, 1, -2, 0, 2, -1, 0, 1] },
  { id: 'sobely', label: 'Sobel, top to bottom', about: 'Responds to horizontal edges.', w: [-1, -2, -1, 0, 0, 0, 1, 2, 1] },
  { id: 'laplacian', label: 'Laplacian', about: 'Responds to edges and thin lines in any direction. Flat areas give zero.', w: [0, 1, 0, 1, -4, 1, 0, 1, 0] },
  { id: 'emboss', label: 'Emboss', about: 'Lights the image from one corner.', w: [-2, -1, 0, -1, 1, 1, 0, 1, 2] },
];

/** Places a 3×3 filter in the middle of a k×k one, or cuts out the middle. */
export function resizeFilter(w: ArrayLike<number>, from: number, to: number): number[] {
  const o = (to - from) / 2;
  return Array.from({ length: to * to }, (_, i) => {
    const r = Math.floor(i / to) - o;
    const c = (i % to) - o;
    return r >= 0 && r < from && c >= 0 && c < from && Number.isInteger(r) && Number.isInteger(c) ? w[r * from + c] : 0;
  });
}
