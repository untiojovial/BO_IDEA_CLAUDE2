"""Perceptual affordance map: a deep ensemble that predicts the grasp score from the overhead depth image.

The regressor sees a window of the height map aligned with the gripper, with sensor noise added, never the simulator.
"""
import numpy as np
from scipy.ndimage import map_coordinates

DU = np.arange(-72, 73, 8) * 1e-3
DV = np.array([-0.012, 0.0, 0.012])
OFF = np.stack(np.meshgrid(DU, DV, indexing="ij"), -1).reshape(-1, 2)
DEPTH_NOISE = 0.002


def height_map(mesh, u, v, seed=0, n=400000):
    """Highest surface point in every cell of the bank grid; zero where the table is visible."""
    import trimesh

    pts = trimesh.sample.sample_surface(mesh, n, seed=seed)[0]
    step = u[1] - u[0]
    i, j = np.round((pts[:, 0] - u[0]) / step).astype(int), np.round((pts[:, 1] - v[0]) / step).astype(int)
    ok = (i >= 0) & (i < len(u)) & (j >= 0) & (j < len(v))
    H = np.zeros((len(u), len(v)))
    np.maximum.at(H, (i[ok], j[ok]), pts[ok, 2])
    return H


def features(H, u, v, rng):
    """Window of heights relative to the fingertip plane for every grid point, plus the object height."""
    noisy = np.where(H > 0, H + rng.normal(0, DEPTH_NOISE, H.shape), 0.0)
    top, step = H.max(), u[1] - u[0]
    P = np.stack(np.meshgrid(u, v, indexing="ij"), -1).reshape(-1, 2)
    Q = P[:, None] + OFF[None]
    c = [(Q[..., 0] - u[0]) / step, (Q[..., 1] - v[0]) / step]
    W = map_coordinates(noisy, c, order=1, mode="constant", cval=0.0)
    tip = max(0.004, top - 0.040)
    return np.c_[(W - tip) / 0.04, np.full(len(P), top / 0.1)]


def fit_ensemble(data, seeds, per_object=1200, cap=1.0):
    """data: list of (features, scores). Each member sees a bootstrap of objects and mirrored windows."""
    from sklearn.neural_network import MLPRegressor

    out, nu = [], len(DU)
    for s in seeds:
        r = np.random.default_rng([s, 5])
        X, Y = [], []
        for k in r.choice(len(data), len(data), replace=True):
            F, y = data[k]
            pos = np.flatnonzero(y > 0)
            neg = np.flatnonzero(y <= 0)
            take = np.r_[r.choice(pos, min(len(pos), per_object // 2), replace=False) if len(pos) else [],
                         r.choice(neg, min(len(neg), per_object // 2), replace=False)].astype(int)
            G = F[take]
            W = G[:, :-1].reshape(len(G), nu, len(DV))
            for a in (W, W[:, ::-1], W[:, :, ::-1]):
                X.append(np.c_[a.reshape(len(G), -1), G[:, -1]])
                Y.append(y[take])
        X, Y = np.vstack(X), np.concatenate(Y)
        out.append(MLPRegressor(hidden_layer_sizes=(96, 48), alpha=1e-3, max_iter=60, early_stopping=True, random_state=s).fit(X, Y))
    return out


def predict(models, F):
    p = np.clip(np.stack([m.predict(F) for m in models]), 0, 1)
    return p.mean(0), p.std(0)
