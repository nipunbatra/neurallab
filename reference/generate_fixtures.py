"""Generates tests/fixtures/*.json from PyTorch and scikit-learn.

The TypeScript tests compare NeuralLab's from-scratch implementations with
these numbers. Run with:  uv run --with torch --with scikit-learn python reference/generate_fixtures.py
"""
import json, math, pathlib
import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def a(x):
    x = x.detach().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return {"shape": list(x.shape), "data": [float(v) for v in x.reshape(-1)]}


def T(*shape, scale=1.0):
    return torch.tensor(rng.normal(size=shape) * scale, requires_grad=True)


def save(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj))
    print(name, "ok")


# ---- unary activations -----------------------------------------------------
z = torch.tensor(np.concatenate([np.linspace(-6, 6, 49), [1e-3, -1e-3, 30.0, -30.0]]), requires_grad=True)
acts = {
    "relu": F.relu, "leakyRelu": lambda t: F.leaky_relu(t, 0.01), "elu": F.elu, "gelu": F.gelu, "silu": F.silu,
    "tanh": torch.tanh, "sigmoid": torch.sigmoid, "softplus": F.softplus, "sin": torch.sin,
}
res = {}
for k, f in acts.items():
    z.grad = None
    y = f(z)
    y.sum().backward()
    res[k] = {"y": a(y), "g": a(z.grad)}
save("activations", {"x": a(z), "f": res})

# ---- losses ----------------------------------------------------------------
logits = T(6, 4, scale=2)
t = torch.tensor([0, 3, 1, 1, 2, 0])
L = {}
l = F.cross_entropy(logits, t); l.backward()
L["crossEntropy"] = {"x": a(logits), "y": t.tolist(), "loss": l.item(), "g": a(logits.grad)}
b = T(7, 1, scale=3); tb = torch.tensor([0., 1, 1, 0, 1, 0, 1])
l = F.binary_cross_entropy_with_logits(b[:, 0], tb); l.backward()
L["binaryCrossEntropy"] = {"x": a(b), "y": tb.tolist(), "loss": l.item(), "g": a(b.grad)}
p = T(7, 1); ty = torch.tensor(rng.normal(size=7) * 2)
l = F.mse_loss(p[:, 0], ty); l.backward()
L["mse"] = {"x": a(p), "y": ty.tolist(), "loss": l.item(), "g": a(p.grad)}
p = T(7, 1); l = F.huber_loss(p[:, 0], ty); l.backward()
L["huber"] = {"x": a(p), "y": ty.tolist(), "loss": l.item(), "g": a(p.grad)}
p = T(7, 2)
l = F.gaussian_nll_loss(p[:, 0], ty, p[:, 1].exp(), full=True, eps=0); l.backward()
L["gaussianNLL"] = {"x": a(p), "y": ty.tolist(), "loss": l.item(), "g": a(p.grad)}
save("losses", L)

# ---- MLP, training three Adam steps ----------------------------------------
X = torch.tensor(rng.normal(size=(12, 2))); y = torch.tensor(rng.integers(0, 3, 12))
W = [T(2, 5), T(5), T(5, 4), T(4), T(4, 3), T(3)]
init = [a(w) for w in W]
def mlp(X):
    h = torch.tanh(X @ W[0] + W[1]); h = F.relu(h @ W[2] + W[3]); return h @ W[4] + W[5]
out0 = mlp(X); l0 = F.cross_entropy(out0, y); l0.backward()
grads = [a(w.grad) for w in W]
opt = torch.optim.Adam(W, lr=0.05)
losses = []
for _ in range(3):
    opt.zero_grad(); l = F.cross_entropy(mlp(X), y); l.backward(); opt.step(); losses.append(l.item())
save("mlp", {"X": a(X), "y": y.tolist(), "init": init, "out": a(out0), "loss": l0.item(), "grads": grads,
             "adamLosses": losses, "final": [a(w) for w in W]})

# ---- optimizers on a fixed gradient sequence -------------------------------
w0 = rng.normal(size=6); G = rng.normal(size=(8, 6))
def run(make):
    w = torch.tensor(w0.copy(), requires_grad=True); o = make([w]); tr = []
    for g in G:
        w.grad = torch.tensor(g.copy()); o.step(); tr.append(w.detach().numpy().copy())
    return a(np.stack(tr))
O = torch.optim
save("optimizers", {"w0": a(w0), "G": a(G), "traj": {
    "sgd": run(lambda p: O.SGD(p, lr=0.1, weight_decay=0.03)),
    "momentum": run(lambda p: O.SGD(p, lr=0.1, momentum=0.9, weight_decay=0.03)),
    "nesterov": run(lambda p: O.SGD(p, lr=0.1, momentum=0.9, nesterov=True, weight_decay=0.03)),
    "rmsprop": run(lambda p: O.RMSprop(p, lr=0.1, alpha=0.99, eps=1e-8, weight_decay=0.03)),
    "adam": run(lambda p: O.Adam(p, lr=0.1, betas=(0.9, 0.99), weight_decay=0.03)),
    "adamw": run(lambda p: O.AdamW(p, lr=0.1, betas=(0.9, 0.99), weight_decay=0.03)),
}})

# ---- convolution and pooling (compared in NHWC) ----------------------------
conv = []
for (H, Wd, k, s, pad) in [(7, 7, 3, 1, "same"), (8, 6, 3, 1, "valid"), (9, 9, 5, 2, "valid"), (7, 7, 3, 2, "same"), (8, 8, 2, 2, "same")]:
    x = T(2, H, Wd, 3); w = T(k, k, 3, 4)
    xc = x.permute(0, 3, 1, 2); wc = w.permute(3, 2, 0, 1)
    if pad == "same":  # TensorFlow's asymmetric SAME padding
        def pd(n):
            o = math.ceil(n / s); tot = max((o - 1) * s + k - n, 0); return tot // 2, tot - tot // 2
        t0, t1 = pd(H); l0_, l1_ = pd(Wd); xc = F.pad(xc, (l0_, l1_, t0, t1))
    y = F.conv2d(xc, wc, stride=s).permute(0, 2, 3, 1); (y * y).sum().backward()
    conv.append({"k": k, "s": s, "pad": pad, "x": a(x), "w": a(w), "y": a(y), "gx": a(x.grad), "gw": a(w.grad)})
x = T(2, 6, 6, 3)
mp = F.max_pool2d(x.permute(0, 3, 1, 2), 2, 2).permute(0, 2, 3, 1); (mp ** 2).sum().backward()
pool = {"x": a(x), "max": a(mp), "gmax": a(x.grad)}
x.grad = None
ap = F.avg_pool2d(x.permute(0, 3, 1, 2), 3, 1).permute(0, 2, 3, 1); (ap ** 2).sum().backward()
pool |= {"avg": a(ap), "gavg": a(x.grad)}
save("conv", {"conv": conv, "pool": pool})

# ---- normalization ---------------------------------------------------------
x = T(8, 5, scale=2); g = T(5); be = T(5)
y = F.layer_norm(x, (5,), g, be, 1e-5); (y ** 3).sum().backward()
ln = {"x": a(x), "g": a(g), "b": a(be), "y": a(y), "gx": a(x.grad), "gg": a(g.grad), "gb": a(be.grad)}
bn = torch.nn.BatchNorm1d(5); x = T(8, 5, scale=2)
with torch.no_grad(): bn.weight.copy_(g); bn.bias.copy_(be)
y = bn(x); (y ** 3).sum().backward()
bnr = {"x": a(x), "g": a(g), "b": a(be), "y": a(y), "gx": a(x.grad), "gg": a(bn.weight.grad), "mean": a(bn.running_mean), "var": a(bn.running_var)}
bn.eval(); bnr["yeval"] = a(bn(x))
save("norm", {"ln": ln, "bn": bnr})

# ---- recurrent cells -------------------------------------------------------
rec = {}
for kind, cls, gates in [("rnn", torch.nn.RNN, 1), ("gru", torch.nn.GRU, 3), ("lstm", torch.nn.LSTM, 4)]:
    m = cls(3, 4, batch_first=True); x = T(2, 6, 3)
    o, _ = m(x); (o[:, -1] ** 2).sum().backward()
    rec[kind] = {"x": a(x), "W": a(m.weight_ih_l0.T), "U": a(m.weight_hh_l0.T), "b": a(m.bias_ih_l0), "c": a(m.bias_hh_l0),
                 "seq": a(o), "gx": a(x.grad), "gW": a(m.weight_ih_l0.grad.T), "gU": a(m.weight_hh_l0.grad.T)}
save("recurrent", rec)

# ---- multi-head attention and a pre-norm transformer block -----------------
D, H = 6, 2
mha = torch.nn.MultiheadAttention(D, H, batch_first=True); x = T(2, 5, D)
mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), 1)
o, attn = mha(x, x, x, attn_mask=mask, average_attn_weights=False); (o ** 2).sum().backward()
q, k, v = mha.in_proj_weight.chunk(3); bq, bk, bv = mha.in_proj_bias.chunk(3)
save("attention", {"x": a(x), "y": a(o), "attn": a(attn), "gx": a(x.grad),
    "Wq": a(q.T), "Wk": a(k.T), "Wv": a(v.T), "Wo": a(mha.out_proj.weight.T), "bq": a(bq), "bk": a(bk), "bv": a(bv), "bo": a(mha.out_proj.bias)})
enc = torch.nn.TransformerEncoderLayer(D, H, 10, 0.0, "gelu", batch_first=True, norm_first=True)
x = T(2, 5, D); o = enc(x, src_mask=mask, is_causal=True); (o ** 2).sum().backward()
q, k, v = enc.self_attn.in_proj_weight.chunk(3); bq, bk, bv = enc.self_attn.in_proj_bias.chunk(3)
save("transformer", {"x": a(x), "y": a(o), "gx": a(x.grad), "p": {
    "Wq": a(q.T), "Wk": a(k.T), "Wv": a(v.T), "Wo": a(enc.self_attn.out_proj.weight.T), "bq": a(bq), "bk": a(bk), "bv": a(bv), "bo": a(enc.self_attn.out_proj.bias),
    "gamma1": a(enc.norm1.weight), "beta1": a(enc.norm1.bias), "gamma2": a(enc.norm2.weight), "beta2": a(enc.norm2.bias),
    "W1": a(enc.linear1.weight.T), "b1": a(enc.linear1.bias), "W2": a(enc.linear2.weight.T), "b2": a(enc.linear2.bias)}})

# ---- classical methods -----------------------------------------------------
from sklearn import metrics as M
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, Matern, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

n = 90
yc = np.repeat([0, 1, 2], n // 3)
Xc = rng.normal(size=(n, 2)) * [1.0, 0.7] + np.array([[0, 0], [2, 1], [-1, 2.2]])[yc]
b = yc < 2; Xb, yb = Xc[b], yc[b]
Q = rng.uniform(-3, 4, size=(25, 2))
x1 = np.sort(rng.uniform(-3, 3, 30))[:, None]; y1 = np.sin(1.5 * x1[:, 0]) + 0.2 * rng.normal(size=30)
q1 = np.linspace(-4, 4, 17)[:, None]
l2 = 1e-2
out = {"X": a(Xc), "y": yc.tolist(), "Q": a(Q), "x1": a(x1), "y1": y1.tolist(), "q1": a(q1)}
out["poly"] = np.polyval(np.polyfit(x1[:, 0], y1, 5), q1[:, 0]).tolist()
# sklearn minimizes C·Σloss + ½‖w‖², ours is Σloss + ½·l2·n·‖w‖²; inputs are divided by max |x|.
s = np.abs(Xb).max()
lr = LogisticRegression(C=1 / (l2 * len(yb)), tol=1e-12, max_iter=5000).fit(Xb / s, yb); out["logisticBinary"] = a(lr.predict_proba(Q / s))
s3 = np.abs(Xc).max()
lr = LogisticRegression(C=1 / (l2 * n), tol=1e-12, max_iter=5000).fit(Xc / s3, yc); out["logisticMulti"] = a(lr.predict_proba(Q / s3))
out["gnb"] = a(GaussianNB().fit(Xc, yc).predict_proba(Q))
out["knn"] = a(KNeighborsClassifier(5).fit(Xc, yc).predict_proba(Q))
tr = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xc, yc); out["tree"] = {"p": a(tr.predict_proba(Q)), "leaves": int(tr.get_n_leaves()), "train": float(tr.score(Xc, yc))}
tr = DecisionTreeRegressor(max_depth=3, random_state=0).fit(x1, y1); out["treeReg"] = tr.predict(q1).tolist()
for name, kw in [("svmLinear", dict(kernel="linear")), ("svmRbf", dict(kernel="rbf", gamma=0.5))]:
    sv = SVC(C=1.5, tol=1e-8, **kw).fit(Xb, yb)
    out[name] = {"f": sv.decision_function(Q).tolist(), "nsv": int(sv.n_support_.sum()), "b": float(sv.intercept_[0])}
ym = y1 - y1.mean()
out["kernelRidge"] = (KernelRidge(alpha=0.1, kernel="rbf", gamma=1 / (2 * 0.8 ** 2)).fit(x1, ym).predict(q1) + y1.mean()).tolist()
for name, kern in [("gpRbf", C(1.7) * RBF(0.9)), ("gpMatern", C(1.7) * Matern(0.9, nu=2.5))]:
    gp = GaussianProcessRegressor(kern + WhiteKernel(0.04), optimizer=None).fit(x1, ym)
    m, sd = gp.predict(q1, return_std=True)
    out[name] = {"mean": (m + y1.mean()).tolist(), "sd": sd.tolist(), "lml": float(gp.log_marginal_likelihood_value_)}
gc = GaussianProcessClassifier(C(2.0) * RBF(1.1), optimizer=None).fit(Xb, yb)
out["gpc"] = {"lml": float(gc.log_marginal_likelihood_value_), "p": gc.predict_proba(Q)[:, 1].tolist()}
pc = PCA().fit(Xc); out["pca"] = {"var": pc.explained_variance_.tolist(), "ratio": pc.explained_variance_ratio_.tolist(), "comp": a(np.abs(pc.components_))}
ld = LinearDiscriminantAnalysis().fit(Xc, yc); out["lda"] = a(ld.predict_proba(Q))
gm = GaussianMixture(3, tol=1e-12, max_iter=5000, means_init=[[0, 0], [2, 1], [-1, 2.2]], reg_covar=1e-6).fit(Xc)
out["gmm"] = {"ll": float(gm.score(Xc)), "w": sorted(gm.weights_.tolist())}
out["kmeans"] = float(KMeans(3, n_init=50, random_state=0).fit(Xc).inertia_)

P = rng.dirichlet([1.2, 1, 1], 60); P = np.round(P, 2); P[:, 2] = 1 - P[:, 0] - P[:, 1]; yt = rng.integers(0, 3, 60); pr = P.argmax(1)
prf = M.precision_recall_fscore_support(yt, pr, zero_division=0)
s1 = P[:, 1]; yr = (yt == 1).astype(int)
out["metrics"] = {"P": a(P), "y": yt.tolist(), "acc": float(M.accuracy_score(yt, pr)), "bal": float(M.balanced_accuracy_score(yt, pr)),
    "prec": prf[0].tolist(), "rec": prf[1].tolist(), "f1": prf[2].tolist(), "nll": float(M.log_loss(yt, P)), "auc1": float(M.roc_auc_score(yr, s1)),
    "ap1": float(M.average_precision_score(yr, s1)), "cm": M.confusion_matrix(yt, pr).tolist(),
    "r2": float(M.r2_score(y1, y1 * 0.8 + 0.1)), "mae": float(M.mean_absolute_error(y1, y1 * 0.8 + 0.1)), "rmse": float(np.sqrt(M.mean_squared_error(y1, y1 * 0.8 + 0.1)))}
A = rng.normal(size=(7, 4)); out["svd"] = {"A": a(A), "S": np.linalg.svd(A, compute_uv=False).tolist()}
save("classical", out)
