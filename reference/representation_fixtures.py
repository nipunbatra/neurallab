"""Generates tests/fixtures/repr-*.json from scikit-learn.

Run with:  uv run --with scikit-learn python reference/representation_fixtures.py
"""
import json, pathlib
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE, trustworthiness
from sklearn.manifold._t_sne import _gradient_descent, _joint_probabilities, _kl_divergence
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures"
rng = np.random.default_rng(4)
L = lambda a: np.asarray(a, dtype=float).reshape(-1).tolist()
save = lambda n, o: ((OUT / f"{n}.json").write_text(json.dumps(o)), print(n, "ok"))

# ---- scores ----------------------------------------------------------------
n, d = 90, 6
y = np.arange(n) % 3
X = rng.normal(size=(n, d)) + 1.6 * np.eye(3, d)[y] * np.array([1, 2, 1.5])[y][:, None]
Z = X[:, :2] @ np.array([[1.0, 0.3], [-0.2, 0.8]]) + 0.3 * rng.normal(size=(n, 2))
other = KMeans(3, n_init=5, random_state=0).fit_predict(Z)
near = NearestNeighbors(n_neighbors=10).fit(Z).kneighbors(return_distance=False)
save("repr-metrics", {
    "n": n, "d": d, "X": L(X), "Z": L(Z), "y": y.tolist(), "other": other.tolist(),
    "silhouetteX": silhouette_score(X, y), "silhouetteZ": silhouette_score(Z, y),
    "nmi": normalized_mutual_info_score(y, other), "ari": adjusted_rand_score(y, other),
    "trust5": trustworthiness(X, Z, n_neighbors=5), "trust10": trustworthiness(X, Z, n_neighbors=10),
    "continuity10": trustworthiness(Z, X, n_neighbors=10),
    "precision10": float((y[near] == y[:, None]).mean()),
    "knn5": float((KNeighborsClassifier(5).fit(Z, y).predict(None) == y).mean()),
})

# ---- exact t-SNE -----------------------------------------------------------
D = squareform(pdist(X, "sqeuclidean")).astype(np.float32)
Y = rng.normal(size=(n, 2))
tsne = {"perplexity": 15, "Y": L(Y)}
P = _joint_probabilities(D, 15, 0)
kl, grad = _kl_divergence(Y.ravel().astype(np.float64), P, 1.0, n, 2)
tsne.update(P=L(squareform(P)), kl=float(kl), grad=L(grad))
# Sixty optimizer steps from a given start, in double precision, so the update rule can be compared directly.
path, _, _ = _gradient_descent(
    _kl_divergence, Y.ravel().astype(np.float64), it=0, max_iter=60, n_iter_check=60, momentum=0.8,
    learning_rate=50.0, args=[P, 1.0, n, 2], kwargs={},
)
tsne["after60"] = L(path)
finals = []
for init in ["pca", "random"]:
    for seed in range(8):
        m = TSNE(perplexity=15, init=init, method="exact", max_iter=1000, random_state=seed).fit(X)
        finals.append({"init": init, "kl": float(m.kl_divergence_)})
tsne["finals"] = finals
save("repr-tsne", tsne)
