/** Dense linear algebra on row-major Float64Array matrices. */

export type Vec = Float64Array;

export function gram(A: Vec, n: number, d: number): Vec {
  const G = new Float64Array(d * d);
  for (let r = 0; r < n; r++)
    for (let i = 0; i < d; i++) {
      const x = A[r * d + i];
      if (x !== 0) for (let j = i; j < d; j++) G[i * d + j] += x * A[r * d + j];
    }
  for (let i = 0; i < d; i++) for (let j = 0; j < i; j++) G[i * d + j] = G[j * d + i];
  return G;
}

export function matVec(A: Vec, n: number, d: number, x: ArrayLike<number>): Vec {
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < d; j++) s += A[i * d + j] * x[j];
    y[i] = s;
  }
  return y;
}
export function matTVec(A: Vec, n: number, d: number, x: ArrayLike<number>): Vec {
  const y = new Float64Array(d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) y[j] += A[i * d + j] * x[i];
  return y;
}
export function matMul(A: Vec, B: Vec, n: number, k: number, m: number): Vec {
  const C = new Float64Array(n * m);
  for (let i = 0; i < n; i++)
    for (let p = 0; p < k; p++) {
      const x = A[i * k + p];
      if (x !== 0) for (let j = 0; j < m; j++) C[i * m + j] += x * B[p * m + j];
    }
  return C;
}
export function transposeM(A: Vec, n: number, m: number): Vec {
  const T = new Float64Array(n * m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) T[j * n + i] = A[i * m + j];
  return T;
}
export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Lower Cholesky factor. Adds growing jitter to the diagonal if the matrix is not numerically positive definite. */
export function cholesky(A: Vec, n: number): { L: Vec; jitter: number } {
  let trace = 0;
  for (let i = 0; i < n; i++) trace += A[i * n + i];
  for (let jitter = 0; ; jitter = jitter === 0 ? (1e-12 * trace) / n : jitter * 10) {
    const L = new Float64Array(n * n);
    let ok = true;
    for (let i = 0; i < n && ok; i++)
      for (let j = 0; j <= i; j++) {
        let s = A[i * n + j] + (i === j ? jitter : 0);
        for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
        if (i === j) {
          if (!(s > 0)) {
            ok = false;
            break;
          }
          L[i * n + i] = Math.sqrt(s);
        } else L[i * n + j] = s / L[j * n + j];
      }
    if (ok) return { L, jitter };
    if (!(jitter < trace)) throw new Error('Cholesky failed: the matrix is not positive definite');
  }
}

/** Solves L·x = b. */
export function forwardSub(L: Vec, n: number, b: ArrayLike<number>): Vec {
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i * n + k] * x[k];
    x[i] = s / L[i * n + i];
  }
  return x;
}
/** Solves Lᵀ·x = b. */
export function backSub(L: Vec, n: number, b: ArrayLike<number>): Vec {
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k];
    x[i] = s / L[i * n + i];
  }
  return x;
}
export const cholSolve = (L: Vec, n: number, b: ArrayLike<number>): Vec => backSub(L, n, forwardSub(L, n, b));

export function cholLogDet(L: Vec, n: number): number {
  let s = 0;
  for (let i = 0; i < n; i++) s += Math.log(L[i * n + i]);
  return 2 * s;
}

export function inverseSPD(A: Vec, n: number): Vec {
  const { L } = cholesky(A, n);
  const inv = new Float64Array(n * n);
  const e = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    e.fill(0);
    e[j] = 1;
    const x = cholSolve(L, n, e);
    for (let i = 0; i < n; i++) inv[i * n + j] = x[i];
  }
  return inv;
}

/** Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations; eigenvalues in descending order, eigenvectors in columns. */
export function eigSym(Ain: Vec, n: number): { values: Vec; vectors: Vec } {
  const A = Ain.slice();
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    let diag = 0;
    for (let i = 0; i < n; i++) {
      diag += A[i * n + i] ** 2;
      for (let j = i + 1; j < n; j++) off += A[i * n + j] ** 2;
    }
    if (off <= 1e-24 * (diag + off) || off === 0) break;
    for (let p = 0; p < n - 1; p++)
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (apq === 0) continue;
        const th = (A[q * n + q] - A[p * n + p]) / (2 * apq);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const a = A[k * n + p];
          const b = A[k * n + q];
          A[k * n + p] = c * a - s * b;
          A[k * n + q] = s * a + c * b;
        }
        for (let k = 0; k < n; k++) {
          const a = A[p * n + k];
          const b = A[q * n + k];
          A[p * n + k] = c * a - s * b;
          A[q * n + k] = s * a + c * b;
        }
        for (let k = 0; k < n; k++) {
          const a = V[k * n + p];
          const b = V[k * n + q];
          V[k * n + p] = c * a - s * b;
          V[k * n + q] = s * a + c * b;
        }
      }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => A[j * n + j] - A[i * n + i]);
  const values = new Float64Array(n);
  const vectors = new Float64Array(n * n);
  order.forEach((o, k) => {
    values[k] = A[o * n + o];
    // Fix the sign so the largest component is positive: projections then stay put between runs.
    let mx = 0;
    for (let i = 0; i < n; i++) if (Math.abs(V[i * n + o]) > Math.abs(mx)) mx = V[i * n + o];
    const sg = mx < 0 ? -1 : 1;
    for (let i = 0; i < n; i++) vectors[i * n + k] = sg * V[i * n + o];
  });
  return { values, vectors };
}

/** Thin SVD by one-sided Jacobi. A is n×m; returns U (n×r), S (r), V (m×r) with r = min(n, m). */
export function svd(A: Vec, n: number, m: number): { U: Vec; S: Vec; V: Vec; r: number } {
  if (n < m) {
    const t = svd(transposeM(A, n, m), m, n);
    return { U: t.V, S: t.S, V: t.U, r: t.r };
  }
  const W = A.slice();
  const V = new Float64Array(m * m);
  for (let i = 0; i < m; i++) V[i * m + i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let changed = false;
    for (let p = 0; p < m - 1; p++)
      for (let q = p + 1; q < m; q++) {
        let a = 0;
        let b = 0;
        let c = 0;
        for (let i = 0; i < n; i++) {
          const x = W[i * m + p];
          const y = W[i * m + q];
          a += x * x;
          b += y * y;
          c += x * y;
        }
        if (Math.abs(c) <= 1e-15 * Math.sqrt(a * b) || c === 0) continue;
        changed = true;
        const z = (b - a) / (2 * c);
        const t = Math.sign(z || 1) / (Math.abs(z) + Math.sqrt(1 + z * z));
        const cs = 1 / Math.sqrt(1 + t * t);
        const sn = cs * t;
        for (let i = 0; i < n; i++) {
          const x = W[i * m + p];
          W[i * m + p] = cs * x - sn * W[i * m + q];
          W[i * m + q] = sn * x + cs * W[i * m + q];
        }
        for (let i = 0; i < m; i++) {
          const x = V[i * m + p];
          V[i * m + p] = cs * x - sn * V[i * m + q];
          V[i * m + q] = sn * x + cs * V[i * m + q];
        }
      }
    if (!changed) break;
  }
  const s = new Float64Array(m);
  for (let j = 0; j < m; j++) {
    let t = 0;
    for (let i = 0; i < n; i++) t += W[i * m + j] ** 2;
    s[j] = Math.sqrt(t);
  }
  const order = Array.from({ length: m }, (_, i) => i).sort((i, j) => s[j] - s[i]);
  const U = new Float64Array(n * m);
  const S = new Float64Array(m);
  const Vo = new Float64Array(m * m);
  order.forEach((o, k) => {
    S[k] = s[o];
    for (let i = 0; i < n; i++) U[i * m + k] = s[o] > 1e-300 ? W[i * m + o] / s[o] : 0;
    for (let i = 0; i < m; i++) Vo[i * m + k] = V[i * m + o];
  });
  return { U, S, V: Vo, r: m };
}

export function covariance(X: Vec, n: number, d: number, ddof = 0): { mean: Vec; cov: Vec } {
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] += X[i * d + j] / n;
  const C = new Float64Array(X.length);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) C[i * d + j] = X[i * d + j] - mean[j];
  const cov = gram(C, n, d);
  for (let i = 0; i < cov.length; i++) cov[i] /= n - ddof;
  return { mean, cov };
}

export function sqDist(A: ArrayLike<number>, i: number, B: ArrayLike<number>, j: number, d: number): number {
  let s = 0;
  for (let k = 0; k < d; k++) {
    const t = A[i * d + k] - B[j * d + k];
    s += t * t;
  }
  return s;
}
