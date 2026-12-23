# NeuralLab

A laboratory for machine learning and deep learning that runs entirely in your browser. Train networks, open them up, change a weight by hand and see what happens. Every number on screen comes from a computation on your own device. There is no server, no account and nothing to install.

**Open it: <https://nipunbatra.github.io/neurallab/>**

![The playground: data settings, a trained network drawn layer by layer, its decision boundary and learning curves](docs/images/playground.png)

## What is inside

- **A playground for dense networks** with live activations, gradients and hidden representations for every unit. Edit weights, silence units, freeze layers, step one batch at a time.
- **Seventeen connected labs**, from backpropagation and optimization to convolutional networks, Transformers, probabilistic models and generative models. The [lab guide](docs/labs.md) lists them all.
- **Twelve guided lessons** that ask for your prediction before running the experiment.
- **Classical methods next to networks**, fitted to identical data.
- **Experiment tracking** in the browser, with sweeps, repeated seeds and aligned comparisons.
- **Export** to PyTorch, Keras and TypeScript, plus JSON, weights and CSV metrics. The exported scripts are tested against the app.

| Convolutional networks | Generative models |
| --- | --- |
| ![A convolutional and a dense network reading the same digit](docs/images/cnn.png) | ![Samples from a flow-matching model and its velocity field](docs/images/generative.png) |

## Run it locally

You need Node.js 22.18 or later.

```bash
npm ci
```

```bash
npm run dev
```

`npm run build` writes a static site to `dist/`. It uses relative paths, so any static host will do. Pushing to `main` runs the tests and publishes to GitHub Pages; in the repository settings, set the Pages source to “GitHub Actions” once.

## Can you trust the numbers?

The engine is written from scratch and checked against finite differences, PyTorch, scikit-learn and NumPy. More than 550 unit tests cover it, and the Verification page repeats 64 of the checks in your own browser. [docs/verification.md](docs/verification.md) gives the agreement reached, the differences to expect between devices, and the known limits.

Image networks can use WebGPU, WebGL or WebAssembly through TensorFlow.js. A backend is used only after it reproduces the reference engine on your device, and the interface names the one that is computing.

## Documentation

- [Lab guide](docs/labs.md)
- [How the code is organized](docs/architecture.md)
- [Numerical verification](docs/verification.md)
- [Data and third-party software](docs/data.md)
- [Contributing](CONTRIBUTING.md)

## Licence

The code is under the [MIT licence](LICENSE). Bundled datasets keep their own terms, listed in [docs/data.md](docs/data.md).
