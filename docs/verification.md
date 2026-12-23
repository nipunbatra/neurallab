# Numerical verification

The app claims that every number on screen is computed. This page says how that is checked and where the limits are.

## What is compared with what

| Area | Reference | Agreement |
| --- | --- | --- |
| Backpropagation, every tensor operation and layer | central finite differences | relative error below 1e-6 |
| Layers, losses, recurrent cells, attention, a Transformer block | PyTorch, 64-bit | around 1e-14 |
| SGD, momentum, Nesterov, RMSProp, Adam and AdamW with weight decay | PyTorch, eight updates each | around 1e-16 |
| Classical methods and metrics | scikit-learn, NumPy | 1e-8 or better |
| Probabilistic models, t-SNE and other maps | SciPy, scikit-learn, umap-learn, or closed forms | stated in each test |
| Exported PyTorch scripts (24 cases) | the browser's own session | 2e-15 with the same weights, 8.1e-14 after full-batch training |
| Exported Keras scripts | the browser's own session | 6e-16 to 7.4e-5 after training, apart from the known differences below |
| Exported TypeScript | the browser's own session | six decimals, including dropout and early stopping |
| Defects found in review | a test each, in `tests/regressions.test.ts` and `e2e/regressions.spec.ts` | must not return |
| Accelerated image engine | reference engine, on the reader's device | rejected above 1e-3 |

The Verification page repeats 64 of these checks in the reader's browser. One of them deliberately breaks a gradient and passes only if the comparison notices.

## Running the checks

```bash
npm test
```

```bash
npx playwright install chromium && npm run build && npm run test:e2e
```

The fixtures in `tests/fixtures/` are committed, so Python is not needed for the tests. To rebuild them, or to run exported scripts in their own frameworks, create an environment with `torch`, `keras`, `tensorflow`, `scikit-learn`, `scipy` and `umap-learn`:

```bash
python reference/generate_fixtures.py
```

```bash
node scripts/dump-exports.mjs /tmp/exports && python reference/check_exports.py /tmp/exports
```

## Differences that depend on hardware

- The reference engine uses 64-bit floats and the same operations in the same order everywhere. The same seed repeats bit for bit in one browser. `Math.exp`, `Math.tanh` and similar functions may differ in the last bit between browser engines, and training amplifies that over thousands of steps.
- The accelerated engine and the Transformer lab use 32-bit floats. Graphics processors also add numbers in a different order. Individual steps agree to about 1e-6, but long runs drift apart. Compare averages over several seeds, not the last digits of one run.
- On the development machine (Apple silicon, Chromium) WebGPU, WebGL, WebAssembly and plain JavaScript were all accepted, with errors up to 5e-6. WebAssembly was faster than WebGL for these small networks there. The order of preference was kept because that depends on the device.
- Timings are measured and shown, never estimated, and will differ between runs.

## TensorFlow.js 4.22 defects worked around

These appeared while comparing backends with the reference engine. The workarounds are in `src/nn/tf/`.

- The WebAssembly backend has no gradient for convolution filters.
- The WebAssembly max-pooling gradient is wrong for windows in which every value is negative.
- The average-pooling gradient with `same` padding is wrong at the borders.

## Known differences in exported Keras code

- Keras updates the running variance of batch normalization with the biased estimate. PyTorch and this app use the unbiased one, so predictions differ slightly after training.
- With gradient clipping and L2 weight decay together, Keras clips the decay term along with the gradient.

Each exported script lists the differences that apply to it.

## Known limits

- The language model overfits its short text after about 1,300 steps. The held-out loss shows it.
- UMAP uses the published JavaScript port, which starts from random positions, so its layouts differ from umap-learn.
- Matching the hidden units of two networks is a local search and may miss the best permutation.
- Hamiltonian Monte Carlo on the banana-shaped density needs more than 1,000 draws for stable estimates.
- The plain JavaScript backend for image networks is slow. It is the last resort.
- The generative models work on two-dimensional data. Each one lists what it leaves out.
