# How the code is organized

```
src/
  engine/       64-bit tensors with reverse-mode autodiff, linear algebra, metrics, seeded random numbers
  nn/           layers, models as graphs, optimizers, trainer, playground session
  nn/tf/        the accelerated engine for image networks, and the checks it must pass
  data/         synthetic datasets, splits, scaling, distribution shift, CSV import, digits
  classical/    regression, kNN, naive Bayes, trees, SVM, kernels, Gaussian processes, k-means, PCA, LDA, GMM
  autodiff/     expression parser and the step-by-step graph of the backpropagation lab
  optim/ generalize/ eval/ experiments/ cnn/ seq/ prob/ gen/ repr/ weights/ architecture/
                the computations behind each lab, without any interface code
  labs/         one folder per lab: interface only
  lessons/      the twelve guided lessons and their experiments
  export/       PyTorch, Keras and TypeScript writers
  verify/       the checks shared by the Verification page and the test suite
  workers/      one Web Worker per kind of computation
  ui/           shared controls, charts and field plots
tests/          unit tests, and fixtures produced by PyTorch, scikit-learn and NumPy
e2e/            browser tests of the production build
reference/      Python scripts that produce the fixtures and check exported code
```

## Decisions

**Two engines.** The reference engine is written here in TypeScript: row-major `Float64Array` tensors with reverse-mode differentiation. It is small enough to read, it repeats exactly for a given seed, and it exposes every intermediate value the interface shows. It trains everything except image networks. Those need more speed, so `src/nn/tf/` runs the same model description on TensorFlow.js with 32-bit floats. The Transformer lab has a third implementation, in WebAssembly SIMD, which is compared with the reference on its first batch.

**A backend must earn its place.** Before the accelerated engine uses WebGPU, WebGL or WebAssembly, it repeats a small training run and compares outputs, gradients and three Adam updates with the reference engine. A relative error above 0.001 rejects the backend. A browser that emulates a graphics processor in software is skipped. The label in the interface is read from the backend that is computing, so it cannot claim a graphics processor that is not in use. The order is WebGPU, WebGL, WebAssembly, plain JavaScript.

**Computation lives in workers.** The interface sends a configuration and receives snapshots. It never invents or interpolates a number. `workers/loop.ts` holds the protocol: the worker handles messages and training slices strictly in turn, so nothing changes halfway through a step, and the page acknowledges each snapshot, so a slow device skips frames instead of queueing them. Sweeps and repeated seeds share a pool of at most six workers.

**One description of a model.** The playground, the architecture editor, the accelerated engine and the exporters all read the same graph description. Shapes and parameter counts are inferred from it before any tensor exists, and tests compare them with the tensors that are then created.

**The test set stays sealed.** In the playground, the evaluation page, the convolutional lab and the forecasting lab, test scores are computed only after the reader opens the test set. The generalization lab scores on fresh test data by design, because the test error is what it studies. Splits are made first, scaling is fitted on training rows, and early stopping watches the validation set.

**Seeds.** Data, initial weights and shuffling have separate seeds, each with its own random stream. Changing the validation share does not change which points exist. For drawn and imported data the test rows depend only on the number of rows, so trying several seeds never leaks test rows into training.

**Conventions follow PyTorch** for optimizers, gradient clipping, GRU and LSTM gates, and batch normalization. Exported Keras code compensates for, or lists, the places where Keras differs.

**Static hosting.** All asset paths are relative and routes live after the `#`, so one build works at a domain root, under a repository path, or from a local static server. There are no requests to other servers. Imported files stay in the browser, and saved experiments go to IndexedDB.

## Adding a lab

1. Put the computation in its own folder under `src/`, with no React imports, and test it in `tests/`.
2. If it can take more than a few milliseconds, add a worker using `serve()` from `workers/loop.ts` and read it with `useLoop()`.
3. Build the page with `Lab`, `Panel` and `RunBar` from `ui/controls.tsx`, and the charts in `ui/`.
4. Register it in `labs/registry.ts`. The browser tests list the labs in `e2e/labs.spec.ts`; add it there too.
