"""How wrong is the affordance map, and where? Learned from training objects whose map was predicted by networks that never saw them."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.special import logsumexp

from .model import JIT, matern

LAM, ELL, NU = (0.1, 0.3, 1.0, 3.0), (0.004, 0.008, 0.016, 0.032), (0.02, 0.2, 0.5, 0.8)
CELLS = [(a, b, c) for a in LAM for b in ELL for c in NU]


def node_features(mean, sd, height, step=0.003):
    """What the error model sees at every node: the prediction, its spread, its surroundings and the measured height."""
    mean, sd, height = (np.asarray(a, float) for a in (mean, sd, height))
    g = np.hypot(*np.gradient(mean, step)) * 0.01
    top = height.max()
    cols = [mean, sd, gaussian_filter(mean, 2), gaussian_filter(mean, 5), maximum_filter(mean, 5), minimum_filter(mean, 5), g,
            gaussian_filter(sd, 2), height / top, gaussian_filter(height, 3) / top, np.full(mean.shape, top / 0.1),
            np.full(mean.shape, mean.max()), np.full(mean.shape, (mean > 0.2).mean())]
    return np.stack(cols, -1).reshape(-1, len(cols))


def fit_error_model(objects, seed=0, per_object=1500):
    """objects: list of (features, true score). Returns two regressors: calibrated mean, and squared error of that mean.

    The squared error is measured on objects left out of the first regressor.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor as GB

    r = np.random.default_rng(seed)
    take = [r.choice(len(y), min(per_object, len(y)), replace=False) for _, y in objects]
    X, Y = [o[0][t] for o, t in zip(objects, take)], [o[1][t] for o, t in zip(objects, take)]
    new = lambda: GB(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=300, l2_regularization=1.0, random_state=seed)
    E, fold = [None] * len(X), np.arange(len(X)) % 5
    for k in range(5):
        A = new().fit(np.vstack([x for x, f in zip(X, fold) if f != k]), np.concatenate([y for y, f in zip(Y, fold) if f != k]))
        for i in np.flatnonzero(fold == k):
            E[i] = (Y[i] - np.clip(A.predict(X[i]), 0, 1)) ** 2
    return new().fit(np.vstack(X), np.concatenate(Y)), new().fit(np.vstack(X), np.concatenate(E))


def apply_error_model(models, feats, shape):
    a, b = models
    m = np.clip(a.predict(feats), 0, 1).reshape(shape)
    s = np.sqrt(np.clip(b.predict(feats), 1e-6, None)).reshape(shape)
    m[m < 0.004] = 0.0
    return m, s


def log_evidence(m, s, y, D):
    """Log evidence of every cell for scores y at nodes with map m, scale s and distances D (no offset: training knows it)."""
    out = np.empty(len(CELLS))
    for k, (lam, ell, nu) in enumerate(CELLS):
        R = (1 - nu) * matern(D, ell)
        R[np.arange(len(y)), np.arange(len(y))] = 1.0
        L = np.linalg.cholesky(lam * s[:, None] * R * s[None] + JIT * np.eye(len(y)))
        e = np.linalg.solve(L, y - m)
        out[k] = -0.5 * e @ e - np.log(np.diag(L)).sum()
    return out


def em(LE, iterations=400, pseudo=0.02):
    """Weights of the cells that maximise the evidence of the training episodes."""
    w = np.full(LE.shape[1], 1 / LE.shape[1])
    for _ in range(iterations):
        q = LE + np.log(w)
        q = np.exp(q - logsumexp(q, axis=1)[:, None])
        w = (q.sum(0) + pseudo) / (q.sum() + pseudo * len(w))
    return w
