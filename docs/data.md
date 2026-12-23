# Data and third-party software

The MIT licence in [`LICENSE`](../LICENSE) covers the source code. The files below keep their own terms.

| File | Contents | Source and terms |
| --- | --- | --- |
| `public/data/digits.bin` | 6,000 training images (600 per digit) and 1,000 test images (100 per digit), 28 × 28 greyscale, with labels | MNIST, by Yann LeCun, Corinna Cortes and Christopher Burges. Shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The subset is shared under the same licence. |
| `public/data/power.json` | Hourly mean active power of one household in 2009, in kW | Georges Hebrail and Alice Berard, [Individual household electric power consumption](https://doi.org/10.24432/C58K54), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed: one year selected, minute values averaged by hour. |
| `src/seq/graph.ts` | 34 people and 78 ties | Wayne W. Zachary, “An information flow model for conflict and fission in small groups”, *Journal of Anthropological Research*, 1977. |
| `src/seq/corpus.ts` | Practice text for the language model | Written for this project, MIT. |
| `public/examples/experiments.json` | Example experiments | Produced by the app's own trainer with `scripts/make-examples.mjs`. |

`reference/build_data.py` builds the first two files from the original downloads.

Everything else is generated in the browser from a seed.

## Software in the build

React, KaTeX, umap-js and Zustand are MIT. TensorFlow.js and idb-keyval are Apache-2.0. The typeface, Atkinson Hyperlegible Next, is under the SIL Open Font License 1.1.
