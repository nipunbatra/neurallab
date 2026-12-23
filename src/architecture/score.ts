/** Scores for raw network outputs: one column means a logit for class 1, more columns mean one score per class. */
export function rowAccuracy(out: ArrayLike<number>, y: ArrayLike<number>, n: number): number {
  const K = out.length / n;
  let ok = 0;
  for (let i = 0; i < n; i++) {
    let best = 0;
    if (K === 1) best = out[i] > 0 ? 1 : 0;
    else for (let k = 1; k < K; k++) if (out[i * K + k] > out[i * K + best]) best = k;
    if (best === y[i]) ok++;
  }
  return ok / n;
}

/** Uses the first output column, which is the mean when a network also predicts its variance. */
export function rmse(out: ArrayLike<number>, y: ArrayLike<number>, n: number): number {
  const K = out.length / n;
  let s = 0;
  for (let i = 0; i < n; i++) s += (out[i * K] - y[i]) ** 2;
  return Math.sqrt(s / n);
}
