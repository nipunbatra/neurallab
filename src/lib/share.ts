/** Compact, dependency-free links: the difference from the defaults, deflated and base64url-encoded. */
export function diff(value: unknown, base: unknown): unknown {
  if (JSON.stringify(value) === JSON.stringify(base)) return undefined;
  if (Array.isArray(value) || typeof value !== 'object' || value === null || typeof base !== 'object' || base === null) return value;
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(value)) {
    const d = diff(v, (base as Record<string, unknown>)[k]);
    if (d !== undefined) out[k] = d;
  }
  return out;
}

export function merge<T>(base: T, patch: unknown): T {
  if (patch === undefined) return base;
  if (Array.isArray(patch) || typeof patch !== 'object' || patch === null || typeof base !== 'object' || base === null || Array.isArray(base)) return patch as T;
  const out: Record<string, unknown> = { ...(base as Record<string, unknown>) };
  // Links are untrusted input: never let one reach a prototype.
  for (const [k, v] of Object.entries(patch)) if (k !== '__proto__' && k !== 'constructor' && k !== 'prototype') out[k] = merge(out[k], v);
  return out as T;
}

const pipe = async (bytes: Uint8Array, t: CompressionStream | DecompressionStream): Promise<Uint8Array> =>
  new Uint8Array(await new Response(new Blob([bytes as BlobPart]).stream().pipeThrough(t as unknown as ReadableWritablePair<Uint8Array, Uint8Array>)).arrayBuffer());

export async function encode(value: unknown): Promise<string> {
  const z = await pipe(new TextEncoder().encode(JSON.stringify(value)), new CompressionStream('deflate-raw'));
  let s = '';
  for (const b of z) s += String.fromCharCode(b);
  return btoa(s).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/, '');
}

export async function decode(text: string): Promise<unknown> {
  const raw = atob(text.replaceAll('-', '+').replaceAll('_', '/'));
  const out = await pipe(Uint8Array.from(raw, (c) => c.charCodeAt(0)), new DecompressionStream('deflate-raw'));
  return JSON.parse(new TextDecoder().decode(out));
}
