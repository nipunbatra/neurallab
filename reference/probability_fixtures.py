"""Generates tests/fixtures/prob-*.json from SciPy, scikit-learn and independent NumPy code.

Run with:  uv run --with scikit-learn python reference/probability_fixtures.py
"""
import json, pathlib
import numpy as np
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, ExpSineSquared, RationalQuadratic, DotProduct, ConstantKernel as C, WhiteKernel
from sklearn.mixture import GaussianMixture

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures"
rng = np.random.default_rng(1)
L = lambda a: np.asarray(a, dtype=float).reshape(-1).tolist()
save = lambda n, o: ((OUT / f"{n}.json").write_text(json.dumps(o)), print(n, "ok"))

# ---- conjugate families ----------------------------------------------------
beta = []
for a, b in [(1, 1), (2, 5), (0.5, 0.5), (30.5, 12), (400, 390)]:
    x = np.array([0.01, 0.2, 0.5, 0.77, 0.99]); d = stats.beta(a, b)
    beta.append({"a": a, "b": b, "x": L(x), "logpdf": L(d.logpdf(x)), "cdf": L(d.cdf(x)), "q": L(d.ppf([0.025, 0.5, 0.975]))})
y = rng.normal(1.2, 0.7, size=9)
cov = 0.7**2 * np.eye(9) + 1.5**2
save("prob-conjugate", {"beta": beta, "mean": {"m0": -0.4, "s0": 1.5, "sigma": 0.7, "y": L(y), "logEvidence": float(stats.multivariate_normal(np.full(9, -0.4), cov).logpdf(y))}})

# ---- Bayesian linear regression from the joint Gaussian, not from the precision form ----
x = np.sort(rng.uniform(-3, 3, 14)); yb = np.sin(x) + rng.normal(0, 0.2, 14); z = np.linspace(-4, 4, 9)
s, a = 0.25, 1.4
blr = []
for name, phi in {
    "line": lambda t: np.stack([np.ones_like(t), t], 1),
    "poly": lambda t: np.stack([(t / 4) ** k for k in range(6)], 1),
    "rbf": lambda t: np.stack([np.ones_like(t)] + [np.exp(-(t - c) ** 2 / (2 * 0.9**2)) for c in np.linspace(-4, 4, 7)], 1),
}.items():
    P, Q = phi(x), phi(z)
    K = a * a * P @ P.T + s * s * np.eye(14); Ks = a * a * Q @ P.T; Ki = np.linalg.inv(K)
    blr.append({"kind": name, "mean": L(Ks @ Ki @ yb), "var": L(np.diag(a * a * Q @ Q.T - Ks @ Ki @ Ks.T)), "w": L(a * a * P.T @ Ki @ yb),
                "logEvidence": float(stats.multivariate_normal(np.zeros(14), K).logpdf(yb))})
save("prob-blr", {"x": L(x), "y": L(yb), "z": L(z), "sigma": s, "priorSd": a, "cases": blr})

# ---- Gaussian processes: predictions, evidence and its gradient -------------
lin = lambda v, l: C(v) * DotProduct(sigma_0=1.0)
gps = []
def case(name, spec, k, noise, scale=1.0):
    kern = k + WhiteKernel(noise**2)
    X = (x / scale)[:, None]
    g = GaussianProcessRegressor(kern, optimizer=None, alpha=0).fit(X, yb)
    m, sd = g.predict((z / scale)[:, None], return_std=True)
    v, gr = g.log_marginal_likelihood(kern.theta, eval_gradient=True)
    gps.append({"name": name, "spec": spec, "mean": L(m), "totalVar": L(sd**2), "lml": float(v), "grad": L(gr), "params": [h.name for h in kern.hyperparameters]})
p = lambda kind, l=1.0, v=1.0, q=2.0: {"kind": kind, "length": l, "variance": v, "period": q}
none = p("rbf")
case("rbf", {"a": p("rbf", 0.8, 1.7), "op": "none", "b": none, "noise": 0.3}, C(1.7) * RBF(0.8), 0.3)
case("matern32", {"a": p("matern32", 1.3, 0.6), "op": "none", "b": none, "noise": 0.2}, C(0.6) * Matern(1.3, nu=1.5), 0.2)
case("matern52", {"a": p("matern52", 1.3, 0.6), "op": "none", "b": none, "noise": 0.2}, C(0.6) * Matern(1.3, nu=2.5), 0.2)
case("periodic", {"a": p("periodic", 1.1, 0.9, 2.7), "op": "none", "b": none, "noise": 0.4}, C(0.9) * ExpSineSquared(1.1, 2.7), 0.4)
case("rq", {"a": p("rq", 0.9, 1.2), "op": "none", "b": none, "noise": 0.25}, C(1.2) * RationalQuadratic(0.9, 1.0, alpha_bounds="fixed"), 0.25)
case("add", {"a": p("rbf", 2.0, 0.8), "op": "add", "b": p("periodic", 1.2, 0.5, 1.7), "noise": 0.2}, C(0.8) * RBF(2.0) + C(0.5) * ExpSineSquared(1.2, 1.7), 0.2)
case("mul", {"a": p("matern52", 2.0, 0.8), "op": "mul", "b": p("periodic", 1.2, 1.0, 1.7), "noise": 0.2}, C(0.8) * Matern(2.0, nu=2.5) * ExpSineSquared(1.2, 1.7), 0.2)
case("linear", {"a": p("linear", 1.6, 0.7), "op": "none", "b": none, "noise": 0.3}, C(0.7) * DotProduct(1.0, sigma_0_bounds="fixed"), 0.3, scale=1.6)
best = GaussianProcessRegressor(C(1.0) * RBF(1.0) + WhiteKernel(0.09), alpha=0, n_restarts_optimizer=8, random_state=0).fit(x[:, None], yb)
save("prob-gp", {"x": L(x), "y": L(yb), "z": L(z), "cases": gps, "best": float(best.log_marginal_likelihood_value_)})

# ---- greedy placement by explicit conditional variances ---------------------
g = np.linspace(-2, 2, 5); V = np.array([[a_, b_] for a_ in g for b_ in g]); n2 = 0.2**2
kf = lambda A, B: 1.3 * np.exp(-((A[:, None] - B[None]) ** 2).sum(-1) / (2 * 1.1**2))
def cvar(i, S):
    if len(S) == 0: return 1.3
    Ks = kf(V[[i]], V[S]); return (1.3 - Ks @ np.linalg.solve(kf(V[S], V[S]) + n2 * np.eye(len(S)), Ks.T)).item()
order = {}
for rule in ("variance", "mutual"):
    A = []
    for _ in range(5):
        sc = [-np.inf if i in A else (cvar(i, A) if rule == "variance" else 0.5 * np.log((cvar(i, A) + n2) / (cvar(i, [j for j in range(25) if j not in A and j != i]) + n2))) for i in range(25)]
        A.append(int(np.argmax(np.round(sc, 10))))
    order[rule] = {"order": A, "last": max(sc)}
save("prob-sensors", {"cand": L(V), "length": 1.1, "variance": 1.3, "noise": 0.2, "rules": order})

# ---- mixture BIC ------------------------------------------------------------
X = np.concatenate([rng.normal(-2, 0.6, (60, 2)), rng.normal(1.5, 0.9, (40, 2))])
gm = GaussianMixture(2, tol=1e-10, max_iter=500, n_init=5, reg_covar=1e-6, random_state=0).fit(X)
save("prob-mixture", {"X": L(X), "bic": float(gm.bic(X)), "score": float(gm.score(X)), "weights": L(sorted(gm.weights_))})

# ---- chain diagnostics, written separately with FFT autocovariances ----------
def ess_rhat(ch):
    M, N = ch.shape; h = N // 2
    ch = np.concatenate([ch[:, :h], ch[:, N - h:]]); m, n = ch.shape
    c = ch - ch.mean(1, keepdims=True); f = np.fft.rfft(c, 2 * n); ac = np.fft.irfft(f * np.conj(f), 2 * n)[:, :n] / n
    W = (ac[:, 0] * n / (n - 1)).mean(); B = ch.mean(1).var(ddof=1); vp = W * (n - 1) / n + B
    rho = 1 - (W - ac.mean(0) * n / (n - 1)) / vp; rho[0] = 1
    P = []
    for t in range(0, n - 1, 2):
        q = rho[t] + rho[t + 1]
        if q <= 0: break
        P.append(min(q, P[-1]) if P else q)
    return m * n / (-1 + 2 * sum(P)), np.sqrt(vp / W)
def ar(phi, n, off=0.0):
    v = np.zeros(n); v[0] = rng.normal() / np.sqrt(1 - phi**2)
    for i in range(1, n): v[i] = phi * v[i - 1] + rng.normal()
    return np.round(v + off, 4)
diag = []
for phi, off in [(0.0, 0), (0.8, 0), (-0.4, 0), (0.6, 1.5)]:
    ch = np.stack([ar(phi, 300, off * i) for i in range(3)]); e, r = ess_rhat(ch)
    diag.append({"chains": [L(c) for c in ch], "ess": float(e), "rhat": float(r)})
save("prob-chains", diag)

# ---- assignment --------------------------------------------------------------
As = []
for n in (1, 5, 12, 24):
    M = np.round(rng.normal(size=(n, n)), 4); r, c = linear_sum_assignment(M); As.append({"n": n, "cost": L(M), "best": float(M[r, c].sum())})
save("weights-assignment", As)
