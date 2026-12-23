/** The bundled subset of MNIST: 6000 training and 1000 test images, balanced across the ten digits. */
export interface Digits {
  size: 28;
  /** Pixels in [0, 1], row by row, dark = 0. */
  trainX: Float32Array;
  trainY: Uint8Array;
  testX: Float32Array;
  testY: Uint8Array;
}

const N_TRAIN = 6000;
const N_TEST = 1000;
const P = 784;

export async function gunzip(buf: ArrayBuffer): Promise<Uint8Array> {
  const b = new Uint8Array(buf);
  // Some hosts decompress .gz responses themselves, so look at the bytes instead of the headers.
  if (b[0] !== 0x1f || b[1] !== 0x8b) return b;
  return new Uint8Array(await new Response(new Blob([b as BlobPart]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}

export function parseDigits(raw: Uint8Array): Digits {
  const n = N_TRAIN + N_TEST;
  if (raw.length !== n * (P + 1)) throw new Error('The digit file is incomplete. Reload the page to download it again.');
  const px = Float32Array.from(raw.subarray(0, n * P), (v) => v / 255);
  return {
    size: 28, trainX: px.subarray(0, N_TRAIN * P), testX: px.subarray(N_TRAIN * P),
    trainY: raw.slice(n * P, n * P + N_TRAIN), testY: raw.slice(n * P + N_TRAIN),
  };
}

let cache: Promise<Digits> | null = null;
/** `base` is needed inside workers, whose own URL is the script's. Pass `document.baseURI` from the page. */
export function loadDigits(base = typeof document !== 'undefined' ? document.baseURI : self.location.href): Promise<Digits> {
  cache ??= fetch(new URL('data/digits.bin', base))
    .then((r) => { if (!r.ok) throw new Error(`The digit file could not be loaded (${r.status}).`); return r.arrayBuffer(); })
    .then(gunzip).then(parseDigits)
    .catch((e) => { cache = null; throw e; });
  return cache;
}

/** Shrinks square images by averaging k×k blocks, for example 28 → 14 with k = 2. */
export function poolImages(X: Float32Array, size: number, k: number): Float32Array {
  const s = size / k;
  const n = X.length / (size * size);
  const out = new Float32Array(n * s * s);
  for (let i = 0; i < n; i++)
    for (let r = 0; r < size; r++)
      for (let c = 0; c < size; c++) out[i * s * s + ((r / k) | 0) * s + ((c / k) | 0)] += X[i * size * size + r * size + c] / (k * k);
  return out;
}
