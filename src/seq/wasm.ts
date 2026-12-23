/**
 * One hand-written WebAssembly routine: C += A·B in 32-bit floats, four columns at a
 * time with SIMD. The bytes are assembled here so the source of every instruction is
 * readable, and no compiled binary is shipped.
 *
 * gemm(a, rsA, csA, b, ldb, c, ldc, n, k, m) with every stride in bytes.
 * A is addressed by a row and a column stride, so passing them swapped multiplies by Aᵀ.
 */
const leb = (v: number): number[] => {
  const out: number[] = [];
  do {
    let b = v & 127;
    v >>>= 7;
    if (v) b |= 128;
    out.push(b);
  } while (v);
  return out;
};
const sleb = (v: number): number[] => {
  const out: number[] = [];
  for (;;) {
    const b = v & 127;
    v >>= 7;
    if ((v === 0 && !(b & 64)) || (v === -1 && b & 64)) return [...out, b];
    out.push(b | 128);
  }
};

function assemble(): Uint8Array {
  const I32 = 0x7f;
  const F32 = 0x7d;
  const V128 = 0x7b;
  const P = { a: 0, rsA: 1, csA: 2, b: 3, ldb: 4, c: 5, ldc: 6, n: 7, k: 8, m: 9 };
  // Locals, after the ten parameters.
  const L = { i: 10, p: 11, j: 12, ap: 13, b0: 14, b1: 15, b2: 16, b3: 17, k4: 18, m4: 19, m16: 20, s0: 21, s1: 22, s2: 23, s3: 24, v0: 25, v1: 26, v2: 27, v3: 28 };
  const get = (x: number) => [0x20, x];
  const set = (x: number) => [0x21, x];
  const con = (v: number) => [0x41, ...sleb(v)];
  const add = [0x6a];
  const and = [0x71];
  const shl2 = [...con(2), 0x74];
  const block = [0x02, 0x40];
  const loop = [0x03, 0x40];
  const end = [0x0b];
  const br = (d: number) => [0x0c, d];
  const brIf = (d: number) => [0x0d, d];
  const geS = [0x4e];
  const inc = (x: number, by: number[]) => [...get(x), ...by, ...add, ...set(x)];
  const at = (base: number) => [...get(base), ...get(L.j), ...add];
  const fload = [0x2a, 2, 0];
  const fstore = [0x38, 2, 0];
  const fmul = [0x94];
  const fadd = [0x92];
  const vload = (o = 0) => [0xfd, 0x00, 2, ...leb(o)];
  const vstore = (o = 0) => [0xfd, 0x0b, 2, ...leb(o)];
  const splat = [0xfd, 0x13];
  const vadd = [0xfd, 0xe4, 0x01];
  const vmul = [0xfd, 0xe6, 0x01];
  const while_ = (exit: number[], body: number[]) => [...block, ...loop, ...exit, ...brIf(1), ...body, ...br(0), ...end, ...end];

  /** c[j] += Σ s_r · b_r[j] for the given number of rows of B, j in bytes. */
  const row = (rows: number): number[] => {
    const v = [L.v0, L.v1, L.v2, L.v3].slice(0, rows);
    const s = [L.s0, L.s1, L.s2, L.s3].slice(0, rows);
    const b = [L.b0, L.b1, L.b2, L.b3].slice(0, rows);
    const wide = (o: number) => [
      ...at(P.c), ...at(P.c), ...vload(o),
      ...v.flatMap((vr, r) => [...get(vr), ...at(b[r]), ...vload(o), ...vmul, ...vadd]),
      ...vstore(o),
    ];
    return [
      ...con(0), ...set(L.j),
      ...while_([...get(L.j), ...get(L.m16), ...geS], [...wide(0), ...wide(16), ...wide(32), ...wide(48), ...inc(L.j, con(64))]),
      ...while_([...get(L.j), ...get(L.m4), ...geS], [...wide(0), ...inc(L.j, con(16))]),
      ...while_([...get(L.j), ...get(P.m), ...geS], [
        ...at(P.c), ...at(P.c), ...fload,
        ...s.flatMap((sr, r) => [...get(sr), ...at(b[r]), ...fload, ...fmul, ...fadd]),
        ...fstore, ...inc(L.j, con(4)),
      ]),
    ];
  };
  const loadScalar = (s: number, v: number) => [...get(L.ap), ...fload, ...set(s), ...get(s), ...splat, ...set(v), ...inc(L.ap, get(P.csA))];

  const body = [
    // m becomes a byte count; m16 and m4 are its multiples of 64 and 16 bytes.
    ...get(P.m), ...shl2, ...set(P.m),
    ...get(P.m), ...con(-64), ...and, ...set(L.m16),
    ...get(P.m), ...con(-16), ...and, ...set(L.m4),
    ...get(P.k), ...con(-4), ...and, ...set(L.k4),
    ...con(0), ...set(L.i),
    ...while_([...get(L.i), ...get(P.n), ...geS], [
      ...con(0), ...set(L.p), ...get(P.a), ...set(L.ap), ...get(P.b), ...set(L.b0),
      ...while_([...get(L.p), ...get(L.k4), ...geS], [
        ...loadScalar(L.s0, L.v0), ...loadScalar(L.s1, L.v1), ...loadScalar(L.s2, L.v2), ...loadScalar(L.s3, L.v3),
        ...get(L.b0), ...get(P.ldb), ...add, ...set(L.b1),
        ...get(L.b1), ...get(P.ldb), ...add, ...set(L.b2),
        ...get(L.b2), ...get(P.ldb), ...add, ...set(L.b3),
        ...row(4),
        ...get(L.b3), ...get(P.ldb), ...add, ...set(L.b0),
        ...inc(L.p, con(4)),
      ]),
      ...while_([...get(L.p), ...get(P.k), ...geS], [
        ...loadScalar(L.s0, L.v0), ...row(1), ...inc(L.b0, get(P.ldb)), ...inc(L.p, con(1)),
      ]),
      ...inc(P.a, get(P.rsA)), ...inc(P.c, get(P.ldc)), ...inc(L.i, con(1)),
    ]),
    ...end,
  ];
  const section = (id: number, content: number[]) => [id, ...leb(content.length), ...content];
  const str = (s: string) => [s.length, ...[...s].map((c) => c.charCodeAt(0))];
  const locals = [3, ...leb(11), I32, ...leb(4), F32, ...leb(4), V128];
  const code = [...locals, ...body];
  return Uint8Array.from([
    0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, [1, 0x60, 10, ...new Array(10).fill(I32), 0]),
    ...section(2, [1, ...str('e'), ...str('m'), 2, 0, 1]), // import memory e.m, at least one page
    ...section(3, [1, 0]),
    ...section(7, [1, ...str('gemm'), 0, 0]),
    ...section(10, [1, ...leb(code.length), ...code]),
  ]);
}

export type Gemm = (a: number, rsA: number, csA: number, b: number, ldb: number, c: number, ldc: number, n: number, k: number, m: number) => void;

let compiled: WebAssembly.Module | null | undefined;

/** Memory with room for `floats` numbers plus the multiply routine, or null where WebAssembly SIMD is missing. */
export function makeKernel(floats: number): { gemm: Gemm; f32: Float32Array } | null {
  try {
    compiled ??= new WebAssembly.Module(assemble() as BufferSource);
    const memory = new WebAssembly.Memory({ initial: Math.ceil((floats * 4) / 65536) + 1 });
    const gemm = new WebAssembly.Instance(compiled, { e: { m: memory } }).exports.gemm as Gemm;
    return { gemm, f32: new Float32Array(memory.buffer) };
  } catch {
    compiled = null;
    return null;
  }
}
