/** Shared by the page and the workers. No TensorFlow.js import here, so the page stays small. */
export type BackendName = 'webgpu' | 'webgl' | 'wasm' | 'cpu';

export const BACKENDS: { value: BackendName; label: string; unit: string }[] = [
  { value: 'webgpu', label: 'WebGPU', unit: 'graphics processor' },
  { value: 'webgl', label: 'WebGL', unit: 'graphics processor' },
  { value: 'wasm', label: 'WebAssembly', unit: 'processor, vector instructions' },
  { value: 'cpu', label: 'JavaScript', unit: 'processor' },
];

/** A backend is used only if every relative error against the 64-bit reference engine stays below this. */
export const TOLERANCE = 1e-3;

export interface BackendReport {
  name: BackendName;
  label: string;
  available: boolean;
  /** Why it is unavailable, or why it was rejected. */
  reason: string | null;
  /** Largest error divided by the largest reference value, for a small convolutional network. */
  forwardError: number;
  gradientError: number;
  /** Error in the total weight change after three Adam steps. */
  updateError: number;
  accepted: boolean;
  /** Median milliseconds per training step of a small CNN on 32 images of 14×14 pixels. */
  msPerStep: number;
  /** What the browser says is doing the work. Empty when it will not say. */
  renderer: string;
  /** True when a "graphics" backend is really emulated on the processor. */
  software: boolean;
  /** True only for a graphics backend that is not emulated. */
  gpu: boolean;
  precision: string;
}

/** Sentence for the engine chip. Never calls an emulated graphics device a GPU. */
export function describeBackend(r: BackendReport): string {
  if (r.name === 'webgpu' || r.name === 'webgl')
    return (r.software ? `${r.label}, emulated on the processor` : `${r.label} on ${r.renderer || 'the graphics processor'}`) + (r.precision.startsWith('16') ? ', 16-bit floats' : '');
  return r.name === 'wasm' ? 'WebAssembly on the processor' : 'JavaScript on the processor';
}
