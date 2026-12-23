"""How wrong is the affordance map, and where? Learned from training objects whose map was predicted by networks that never saw them."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, minimum_filter
from scipy.special import logsumexp

from .model import JIT, matern

LAM, ELL, NU = (0.3, 1.0, 3.0), (0.004, 0.008, 0.016, 0.032), (0.02, 0.2, 0.5, 0.8)
CELLS = [(e, a, b, c) for e in (0, 1) for a in LAM for b in ELL for c in NU]


def shape_features(height, u, v, half):
    """What every node knows without the network: measured heights around it and its place in the bounding box."""
    H = np.asarray(height, float)
    top, step = H.max(), u[1] - u[0]
    H = H / top
    gu, gv = np.gradient(gaussian_filter(H, 1.5))
    U, V = np.meshgrid(np.abs(u) / half[0], np.abs(v) / half[1], indexing="ij")
    k = 13                                                                                        # width of the open fingers, 39 mm each side
    along = maximum_filter(H, (1, 2 * k + 1)) - H, minimum_filter(H, (1, 2 * k + 1))
    across = maximum_filter(H, (2 * k + 1, 1)) - H, minimum_filter(H, (2 * k + 1, 1))
    cols = [H, *(gaussian_filter(H, q) for q in (1, 3, 6)), np.abs(gu) / step * 0.01, np.abs(gv) / step * 0.01, U, V, *along, *across,
            *(np.full(H.shape, q) for q in (top / 0.1, half[0] / 0.05, half[1] / 0.05, (H > 0.1).mean()))]
    return np.stack(cols, -1).reshape(-1, len(cols))


def node_features(mean, sd, shape):
    """The same, plus the prediction of the network, its spread and its surroundings."""
    mean, sd = np.asarray(mean, float), np.asarray(sd, float)
    cols = [mean, sd, gaussian_filter(mean, 2), gaussian_filter(mean, 5), maximum_filter(mean, 5), minimum_filter(mean, 5),
            np.hypot(*np.gradient(mean)), gaussian_filter(sd, 2), np.full(mean.shape, mean.max()), np.full(mean.shape, (mean > 0.2).mean())]
    return np.c_[np.stack(cols, -1).reshape(-1, len(cols)), shape]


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


def episode(F, m, s, inside, step, rng, n=26):
    """Training trials like those of a session: well spread and good commands, read off the lattice by the same fraction of a cell.

    m, s: (experts, n0, n1). Returns nodes, scores, and prior mean and scale of every expert at the nodes."""
    p = m[0].ravel()[inside] + 0.02
    i = np.unique(np.r_[rng.choice(inside, n // 3), rng.choice(inside, n - n // 3, replace=False, p=p / p.sum())])
    at = np.stack(np.unravel_index(i, F.shape))
    y = map_coordinates(F, at + rng.uniform(-0.5, 0.5, 2)[:, None], order=1, mode="nearest")
    return at.T * step, y, m.reshape(len(m), -1)[:, i], np.maximum(s.reshape(len(s), -1)[:, i], 1e-3)


def log_evidence(P, y, m, s):
    """Log evidence of every cell for one training episode."""
    out, D, R = np.empty(len(CELLS)), np.linalg.norm(P[:, None] - P[None], axis=-1), {}
    for k, (e, lam, ell, nu) in enumerate(CELLS):
        if (ell, nu) not in R:
            R[ell, nu] = (1 - nu) * matern(D, ell) + nu * np.eye(len(y))
        L = np.linalg.cholesky(lam * s[e][:, None] * R[ell, nu] * s[e][None] + JIT * np.eye(len(y)))
        r = np.linalg.solve(L, y - m[e])
        out[k] = -0.5 * r @ r - np.log(np.diag(L)).sum()
    return out


def em(LE, iterations=400, pseudo=0.02):
    """Weights of the cells that maximise the evidence of the training episodes."""
    w = np.full(LE.shape[1], 1 / LE.shape[1])
    for _ in range(iterations):
        q = LE + np.log(w)
        q = np.exp(q - logsumexp(q, axis=1)[:, None])
        w = (q.sum(0) + pseudo) / (q.sum() + pseudo * len(w))
    return w
