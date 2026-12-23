/**
 * Loads TensorFlow.js backends on demand and accepts one only after its numbers
 * have been checked, on this device, against the reference engine.
 */
import * as tf from '@tensorflow/tfjs-core';
import { RNG } from '../../engine/rng';
import { makeNode, type GraphSpec } from '../layers';
import { Model } from '../model';
import { defaultTrain, Trainer, type TrainConfig } from '../trainer';
import { TfTrainer } from './trainer';
import { BACKENDS, TOLERANCE, type BackendName, type BackendReport } from './types';

const SOFTWARE = /swiftshader|llvmpipe|softpipe|software|basic render|lavapipe/i;

interface Probe { ok: boolean; reason: string | null; renderer: string; software: boolean }

/** Asks the browser what it offers before TensorFlow.js tries, so a missing device is an answer and not an error. */
async function probe(name: BackendName): Promise<Probe> {
  const no = (reason: string): Probe => ({ ok: false, reason, renderer: '', software: false });
  if (name === 'webgpu') {
    const gpu = typeof navigator !== 'undefined' ? navigator.gpu : undefined;
    if (!gpu) return no('This browser does not offer WebGPU here.');
    const a = await gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null);
    if (!a) return no('The browser has WebGPU but found no usable adapter.');
    const i = a.info as (GPUAdapterInfo & { isFallbackAdapter?: boolean }) | undefined;
    const renderer = i?.description || [i?.vendor, i?.architecture].filter(Boolean).join(' ');
    return { ok: true, reason: null, renderer, software: !!i?.isFallbackAdapter || SOFTWARE.test(`${renderer} ${i?.device ?? ''}`) };
  }
  if (name === 'webgl') {
    if (typeof OffscreenCanvas === 'undefined') return no('This browser cannot use WebGL inside a worker.');
    const gl = new OffscreenCanvas(1, 1).getContext('webgl2');
    if (!gl) return no('The browser could not create a WebGL 2 context.');
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const raw = String(ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    // Chrome reports "ANGLE (Vendor, Device, Driver)"; the middle part names the hardware.
    const device = /^ANGLE \(([^,]*),\s*(.*?)(?:,\s*[^,]*)?\)$/.exec(raw)?.[2].replace(/^ANGLE (Metal )?Renderer:\s*/i, '') ?? raw;
    return { ok: true, reason: null, renderer: device, software: SOFTWARE.test(raw) };
  }
  if (name === 'wasm' && typeof WebAssembly === 'undefined') return no('This browser has WebAssembly turned off.');
  return { ok: true, reason: null, renderer: '', software: false };
}

let wasmReady = false;
async function load(name: BackendName): Promise<void> {
  switch (name) {
    case 'webgpu': await import('@tensorflow/tfjs-backend-webgpu'); break;
    case 'webgl': await import('@tensorflow/tfjs-backend-webgl'); break;
    case 'cpu': await import('@tensorflow/tfjs-backend-cpu'); break;
    case 'wasm': {
      const wasm = await import('@tensorflow/tfjs-backend-wasm');
      if (wasmReady || typeof location === 'undefined') break;
      const [plain, simd] = await Promise.all([
        import('@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm.wasm?url'), import('@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-simd.wasm?url'),
      ]);
      const at = (u: string) => new URL(u, import.meta.url).href;
      // Threads need cross-origin isolation, which static hosts such as GitHub Pages do not provide.
      tf.env().set('WASM_HAS_MULTITHREAD_SUPPORT', false);
      wasm.setWasmPaths({ 'tfjs-backend-wasm.wasm': at(plain.default), 'tfjs-backend-wasm-simd.wasm': at(simd.default), 'tfjs-backend-wasm-threaded-simd.wasm': at(simd.default) });
      wasmReady = true;
    }
  }
}

/** Exercises every operation the convolutional lab needs, including strides, both paddings and windows of negative values. */
const CHECK: GraphSpec = {
  output: 'o', nodes: [
    makeNode('input', 'x', [], { shape: [9, 9, 2] }), makeNode('conv2d', 'c1', ['x'], { filters: 4, activation: 'tanh' }), makeNode('maxpool', 'p1', ['c1']),
    makeNode('conv2d', 'c2', ['p1'], { filters: 6, kernel: 2, activation: 'linear', useBias: false }), makeNode('batchnorm', 'n', ['c2']), makeNode('activation', 'r', ['n'], { activation: 'relu' }),
    makeNode('avgpool', 'p2', ['r'], { size: 3, stride: 2, padding: 'same' }), makeNode('conv2d', 'c3', ['p2'], { filters: 5, kernel: 2, stride: 1, padding: 'valid', activation: 'leakyRelu' }),
    makeNode('flatten', 'f', ['c3']), makeNode('dense', 'o', ['f'], { units: 4, activation: 'linear' }),
  ],
};
const SPEED: GraphSpec = {
  output: 'o', nodes: [
    makeNode('input', 'x', [], { shape: [14, 14, 1] }), makeNode('conv2d', 'c1', ['x'], { filters: 8 }), makeNode('maxpool', 'p1', ['c1']),
    makeNode('conv2d', 'c2', ['p1'], { filters: 16 }), makeNode('maxpool', 'p2', ['c2']), makeNode('flatten', 'f', ['p2']), makeNode('dense', 'o', ['f'], { units: 10, activation: 'linear' }),
  ],
};

const scaled = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
  let d = 0;
  let m = 0;
  for (let i = 0; i < b.length; i++) {
    const e = Math.abs(a[i] - b[i]);
    d = Number.isFinite(e) ? Math.max(d, e) : Infinity;
    m = Math.max(m, Math.abs(b[i]));
  }
  return m === 0 ? d : d / m;
};

function problem(g: GraphSpec, n: number, K: number, cfg: Partial<TrainConfig>) {
  const r = new RNG(11);
  const shape = g.nodes[0].shape!;
  const size = shape.reduce((a, b) => a * b, 1);
  const X = Float64Array.from({ length: n * size }, () => r.normal());
  const y = Float64Array.from({ length: n }, () => r.int(K));
  return { X, y, n, shape, cfg: { ...defaultTrain, batchSize: 16, ...cfg } };
}

/** Largest relative errors of the active backend. Leaves no tensors behind. */
export async function measureErrors(): Promise<Pick<BackendReport, 'forwardError' | 'gradientError' | 'updateError'>> {
  const { X, y, n, shape, cfg } = problem(CHECK, 24, 4, {});
  const ref = new Trainer(new Model(CHECK, 2), 'crossEntropy', { X, y, n, shape }, cfg);
  const fast = new TfTrainer(CHECK, 2, 'crossEntropy', { X: Float32Array.from(X), y, n, shape }, cfg);
  try {
    const forwardError = scaled(await fast.predict(Float32Array.from(X)), ref.predict(X));
    const rows = Int32Array.from({ length: n }, (_, i) => i);
    const start = ref.model.flatten();
    ref.computeGradients(rows);
    const { grads } = await fast.gradients(rows);
    let gradientError = 0;
    for (const [k, g] of grads) gradientError = Math.max(gradientError, scaled(g, ref.model.params.get(k)!.tensor.grad!));
    // The gradient check moved the reference engine's running averages; start both from the same place.
    for (const [k, b] of ref.model.buffers) b.fill(k.endsWith('var') ? 1 : 0);
    for (let i = 0; i < 3; i++) { ref.stepBatch(); fast.stepBatch(); }
    const host = await fast.sync();
    const delta = (w: Float64Array) => w.map((v, i) => v - start[i]);
    let updateError = scaled(delta(host.flatten()), delta(ref.model.flatten()));
    for (const [k, b] of host.buffers) updateError = Math.max(updateError, scaled(b, ref.model.buffers.get(k)!));
    return { forwardError, gradientError, updateError };
  } finally {
    fast.dispose();
  }
}

async function measureSpeed(): Promise<number> {
  const { X, y, n, shape, cfg } = problem(SPEED, 64, 10, { batchSize: 32 });
  const t = new TfTrainer(SPEED, 1, 'crossEntropy', { X: Float32Array.from(X), y, n, shape }, cfg);
  for (let i = 0; i < 3; i++) t.stepBatch(); // compile shaders before timing
  await t.settle();
  const ms: number[] = [];
  for (let k = 0; k < 5; k++) {
    const t0 = performance.now();
    for (let i = 0; i < 4; i++) t.stepBatch();
    await t.settle();
    ms.push((performance.now() - t0) / 4);
  }
  t.dispose();
  return ms.sort((a, b) => a - b)[2];
}

const blank = (name: BackendName): BackendReport => ({
  name, label: BACKENDS.find((b) => b.value === name)!.label, available: false, reason: null, forwardError: NaN, gradientError: NaN, updateError: NaN,
  accepted: false, msPerStep: NaN, renderer: '', software: false, gpu: false, precision: '32-bit floats',
});

/** Activates one backend and checks it. On success it stays active. */
export async function verifyBackend(name: BackendName, timing = false): Promise<BackendReport> {
  const r = blank(name);
  try {
    const p = await probe(name);
    r.renderer = p.renderer;
    r.software = p.software;
    if (!p.ok) return { ...r, reason: p.reason };
    await load(name);
    if (!(await tf.setBackend(name)) || tf.getBackend() !== name) return { ...r, reason: 'TensorFlow.js could not start this backend.' };
    await tf.ready();
    r.available = true;
    r.gpu = (name === 'webgpu' || name === 'webgl') && !p.software;
    if (name === 'webgl' && !tf.env().getBool('WEBGL_RENDER_FLOAT32_ENABLED')) r.precision = '16-bit floats';
    Object.assign(r, await measureErrors());
    const worst = Math.max(r.forwardError, r.gradientError, r.updateError);
    r.accepted = worst < TOLERANCE;
    if (!r.accepted) r.reason = `Its results differ from the reference engine by ${(worst * 100).toPrecision(2)}%, more than the ${TOLERANCE * 100}% allowed.`;
    if (timing) r.msPerStep = await measureSpeed();
    return r;
  } catch (e) {
    return { ...r, accepted: false, reason: (e as Error)?.message || 'This backend stopped with an error.' };
  }
}

/** Checks all four backends, one after another. */
export async function verifyAllBackends(onReport?: (r: BackendReport) => void): Promise<BackendReport[]> {
  const out: BackendReport[] = [];
  for (const b of BACKENDS) {
    const r = await verifyBackend(b.value, true);
    out.push(r);
    onReport?.(r);
  }
  return out;
}

const known = new Map<BackendName, BackendReport>();

/**
 * Activates the first acceptable backend: WebGPU, WebGL, WebAssembly, plain JavaScript.
 * In automatic mode an emulated graphics device is passed over, because WebAssembly is faster on the same processor.
 */
export async function chooseBackend(want: BackendName | 'auto' = 'auto'): Promise<{ active: BackendReport; tried: BackendReport[] }> {
  const tried: BackendReport[] = [];
  const order = want === 'auto' ? BACKENDS.map((b) => b.value) : [want, ...BACKENDS.map((b) => b.value).filter((b) => b !== want && (b === 'wasm' || b === 'cpu'))];
  for (const name of order) {
    if (want === 'auto') {
      const p = await probe(name);
      if (p.software) {
        tried.push({ ...blank(name), renderer: p.renderer, software: true, reason: 'It is emulated on the processor, so WebAssembly is the better choice.' });
        continue;
      }
    }
    let r = known.get(name);
    if (!r) known.set(name, (r = await verifyBackend(name)));
    else if (r.accepted) await tf.setBackend(name);
    tried.push(r);
    if (r.accepted) return { active: { ...r, name: tf.getBackend() as BackendName }, tried };
  }
  throw new Error(`No TensorFlow.js backend passed its check. ${tried.map((t) => `${t.label}: ${t.reason}`).join(' ')}`);
}
