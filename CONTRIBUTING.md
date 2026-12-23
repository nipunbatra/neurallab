# Contributing

```bash
npm ci
```

```bash
npm run dev
```

Before opening a pull request, run `npm run typecheck`, `npm test`, and `npm run build && npm run test:e2e`.

- **Numbers must be real.** The interface shows only values returned by a computation. Do not interpolate, smooth or hard-code a result. If a lesson states a conclusion, a test must confirm it.
- **Check new mathematics twice**: gradients against finite differences, and results against an established library or a closed form. Add the script that produced a fixture to `reference/`.
- **Keep the test set sealed.** Nothing may use it for fitting, selecting or stopping.
- **State what is simplified** next to the thing that simplifies it.
- **Text** is in sentence case, plain and active. Colours come from the variables in `src/ui/styles.css`, and no information may depend on colour alone.

[docs/architecture.md](docs/architecture.md) explains the layout of the code and how to add a lab.
