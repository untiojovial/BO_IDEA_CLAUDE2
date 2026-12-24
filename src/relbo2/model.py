"""Grasp optimisation in the frame of the object, with a learned model of the error of the affordance map.

f(z) = m_e(z) + s_e(z) sqrt(lam) u(z),   u ~ GP(0, (1 - nu) Matern52(l) + nu white)

m_e and s_e (a map and its expected error) are tables on the 3 mm lattice of the object. Expert e = 0 trusts the affordance network;
e = 1 only knows the shape, for objects on which the network is wrong. (e, lam, l, nu) has a discrete prior fitted on training objects. The shared offset b of the session is a hypothesis on the same lattice, so x + b always falls on a node.
Trials:      y = f(x + b)      or, in the jitter case, y = f(x + e) with e fresh, through its exact first two moments.
Deployment:  W(x) = E f(x + b'), with b' | b ~ N(rho b, (1 - rho^2) s2);  b = b' = 0 plus N(0, s2) in rehearsal.
"""
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.linalg import solve_triangular
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp

JIT = 0.02 ** 2                                   # resolution of the score
MARGIN = 12                                       # the tables extend 36 mm beyond the commands (experiments/build_banks.py)


def matern(r, ell):
    a = np.sqrt(5.0) * r / ell
    return (1 + a + a * a / 3) * np.exp(-a)


@dataclass(frozen=True)
class Config:
    register: bool = True                         # infer the offset of the session
    j_kg: int = 12                                # joint hypotheses (hyper-parameters, offset) carried by the knowledge gradient
    n_cand: int = 40
    n_top: int = 250                              # commands that can become the recommendation inside the knowledge gradient
    keep: int = 300                               # joint hypotheses averaged in the value
    nodes: int = 5
    temper: float = 1.0
    j_dec: int = 24                               # joint hypotheses in the uncertainty of the promised gain


@dataclass
class Prior:
    """hyper: list of ((expert, lam, ell, nu), weight)."""
    hyper: list = field(default_factory=lambda: [((0, 1.0, 0.016, 0.3), 1.0)])


def smooth(F, k):
    return gaussian_filter(F, k, mode="constant", truncate=4) if k > 0 else F


def gain(wj, T, mu, sd2, C, c):
    """Knowledge gradient of every candidate. wj: weight of each hypothesis; T (J, top): deployment values; mu, sd2 (J, cand): predictive
    moments; C (J, cand, top): covariance between outcome and deployment value. The outcome also re-weights the hypotheses."""
    z, wz = hermegauss(c.nodes)
    wz = wz / wz.sum()
    base, out, sd = (wj @ T).max(), np.zeros(mu.shape[1]), np.sqrt(sd2)
    for a in range(len(wj)):                                                                     # truth: hypothesis a
        for zz, ww in zip(z, wz):
            r = mu[a] + sd[a] * zz - mu
            lp = np.log(wj)[:, None] + c.temper * (-np.log(sd) - 0.5 * (r / sd) ** 2)
            p = np.exp(lp - lp.max(0))
            p /= p.sum(0)
            new = p.T @ T
            for b in range(len(wj)):
                new += (p[b] * r[b] / sd2[b])[:, None] * C[b]
            out += wj[a] * ww * (new.max(1) - base)
    return out


def promise(learner, i, home):
    """Mean and standard deviation, for the learner, of what command i gains over command home at deployment. Call it after fit()."""
    if i == home:
        return 0.0, 0.0
    w, M, C = learner.moments(np.array([home, i]))
    d, v = M[:, 1] - M[:, 0], C[:, 0, 0] + C[:, 1, 1] - 2 * C[:, 0, 1]
    return float(w @ d), float(np.sqrt(max(w @ (v + d ** 2) - (w @ d) ** 2, 0)))


def resample(w, k, rng):
    """Systematic resampling: k draws from w, as distinct indices and their weights."""
    pick = np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(k)) / k), len(w) - 1)
    J, n = np.unique(pick, return_counts=True)
    return J, n / n.sum()


class ObjectFrameLearner:
    def __init__(self, bank_axes, commands, m, s, scenario, sigma, prior, config=Config(), rng=None, field=None):
        """field: AveragedField with the blur of the deployment, needed by moments() when that blur is not zero."""
        u, v = bank_axes
        self.h = float(u[1] - u[0])
        self.cfg, self.rng = config, rng or np.random.default_rng(0)
        assert scenario != "jitter", "use JitterLearner"
        self.rho = {"same": 1.0, "fresh": 0.0}.get(scenario, scenario if isinstance(scenario, float) else None)
        self.B, self.lb0 = np.zeros((1, 2), int), np.zeros(1)
        if self.rho is None:                                                                     # no shared offset
            var = 1.0
        elif config.register:
            (self.B, self.lb0), var = self._offsets(sigma), 1 - self.rho ** 2
        else:
            var = 2 * (1 - self.rho)                                                             # Theorem 1: law of the relative error
        self.shift = np.zeros_like(self.B) if self.rho is None else np.round(self.rho * self.B).astype(int)
        self.blur = np.sqrt(var) * sigma / self.h
        self.M = int(np.abs(self.B).max())
        pad = max(0, self.M - MARGIN) + 1
        self.m = [np.pad(a, pad).astype(np.float32) for a in stack(m)]                                              # one table per expert
        self.s = [np.pad(np.maximum(a, 1e-3), pad, constant_values=1e-3).astype(np.float32) for a in stack(s)]
        self.shape = self.m[0].shape
        self.X = np.asarray(commands)
        self.ix = np.round((self.X - [u[0], v[0]]) / self.h).astype(int) + pad                    # commands as lattice nodes
        self.rows, self.cols = np.unique(self.ix[:, 0]), np.unique(self.ix[:, 1])                 # the commands are a product grid
        assert len(self.rows) * len(self.cols) == len(self.X)
        self.cells = [c for c, w in prior.hyper if w > 1e-3]
        self.lc0 = np.log([w for _, w in prior.hyper if w > 1e-3])
        self.idx, self.y, self._tab, self._win, self._ops = [], [], {}, {}, {}
        self.field = field

    def _offsets(self, sigma):
        step = max(1, int(np.ceil(2.6 * sigma / self.h / 8.7)))                                  # about 240 hypotheses at most
        n = int(np.ceil(2.6 * sigma / self.h / step))
        a = np.arange(-n, n + 1) * step
        B = np.stack(np.meshgrid(a, a, indexing="ij"), -1).reshape(-1, 2)
        r2 = (B ** 2).sum(1) * self.h ** 2 / sigma ** 2
        B, r2 = B[r2 <= 2.6 ** 2 + 1e-9], r2[r2 <= 2.6 ** 2 + 1e-9]
        return B, -0.5 * r2 - logsumexp(-0.5 * r2)

    # ---- tables
    def table(self, c):
        """Correlation of the error field for every lattice difference."""
        c = (0, 0, *c[2:])                                                                       # shared by experts and scales
        if c not in self._tab:
            _, _, ell, nu = c
            a, b = [np.arange(-(n - 1 + self.M), n + self.M) * self.h for n in self.shape]
            K = (1 - nu) * matern(np.hypot(a[:, None], b[None]), ell)
            K[len(a) // 2, len(b) // 2] += nu
            self._tab[c] = K
        return self._tab[c]

    def corr(self, c, P, Q):
        t = self.table(c)
        return t[P[:, None, 0] - Q[None, :, 0] + t.shape[0] // 2, P[:, None, 1] - Q[None, :, 1] + t.shape[1] // 2]

    def _slice(self, c, p, wide):
        """Correlations between every node (plus a border of M nodes if wide) and node p."""
        t, e, (n0, n1) = self.table(c), self.M if wide else 0, self.shape
        i, j = t.shape[0] // 2 - p[0] - e, t.shape[1] // 2 - p[1] - e
        return t[i:i + n0 + 2 * e, j:j + n1 + 2 * e]

    def windows(self, c):
        """(nodes + border, trials) correlations with the commanded nodes; an offset only moves the window."""
        c = (0, 0, *c[2:])
        W = self._win.setdefault(c, np.empty((self.shape[0] + 2 * self.M, self.shape[1] + 2 * self.M, 0), np.float32))
        if W.shape[2] < len(self.idx):
            new = [self._slice(c, self.ix[i], True)[..., None].astype(np.float32) for i in self.idx[W.shape[2]:]]
            W = self._win[c] = np.concatenate([W, *new], 2)
        return W

    def _view(self, c, j):
        (a, b), M, (n0, n1) = self.B[j], self.M, self.shape
        return self.windows(c)[M - a:M - a + n0, M - b:M - b + n1]

    def _deploy(self, F, shift):
        """Average of F (n0, n1, ...) over the deployment error, at every command displaced by shift."""
        key = tuple(shift)
        if key not in self._ops:
            ops = []
            for nodes, n, d in ((self.rows, self.shape[0], shift[0]), (self.cols, self.shape[1], shift[1])):
                r = (nodes + d)[:, None] - np.arange(n)[None]
                G = np.exp(-0.5 * (r / self.blur) ** 2) if self.blur > 0 else (r == 0).astype(float)
                full = np.exp(-0.5 * (np.arange(-60, 61) / self.blur) ** 2).sum() if self.blur > 0 else 1.0
                ops.append((G / full).astype(np.float32))
            self._ops[key] = ops
        A, B = self._ops[key]
        T = np.tensordot(A, F, (1, 0))                                                           # (rows, n1, ...)
        return np.moveaxis(np.tensordot(B, T, (1, 1)), 0, 1).reshape((-1,) + F.shape[2:])

    def tell(self, i, y):
        self.idx.append(int(i))
        self.y.append(float(y))

    # ---- posterior over (hyper-parameters, offset)
    def _at(self, table, P):
        return table[P[..., 0], P[..., 1]].astype(float)

    def fit(self):
        y, n = np.array(self.y), len(self.y)
        self.fits, self.lm = [], np.zeros((len(self.cells), len(self.B)))
        if n:
            P0 = self.ix[self.idx]
            P = P0[None] + self.B[:, None]                                                       # (B, n, 2)
            looked = [(self._at(m, P), self._at(s, P)) for m, s in zip(self.m, self.s)]
            for a, c in enumerate(self.cells):
                m, s = looked[c[0]]
                R = self.corr(c, P0, P0)                                                          # the same for every offset
                S = np.sqrt(c[1]) * s
                K = S[:, :, None] * R[None] * S[:, None]
                K[:, np.arange(n), np.arange(n)] += JIT
                L = np.linalg.cholesky(K)
                r = (y[None] - m)[..., None]
                A = np.linalg.solve(K, r)[..., 0]
                self.lm[a] = -0.5 * (r[..., 0] * A).sum(1) - np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1)
                self.fits.append((L, A, S))
        lw = self.cfg.temper * self.lm + self.lc0[:, None] + self.lb0[None]
        w = np.exp(lw - lw.max())
        self.w = w / w.sum()

    def mean_table(self, a, j):
        """Posterior mean of f under hypothesis (a, j)."""
        c = self.cells[a]
        if not self.idx:
            return self.m[c[0]]
        _, A, S = self.fits[a]
        return self.m[c[0]] + np.float32(np.sqrt(c[1])) * self.s[c[0]] * (self._view(c, j) @ (S[j] * A[j]).astype(np.float32))

    def value(self):
        """Posterior mean of the deployment value of every command."""
        flat = self.w.ravel()
        top = np.argsort(-flat)
        if self.idx:                                                                             # without data every table is free
            top = top[:self.cfg.keep][flat[top[:self.cfg.keep]] > 1e-3 * flat[top[0]]]
        pooled = {}
        for k in top:
            a, j = np.unravel_index(k, self.w.shape)
            key = tuple(self.shift[j])
            pooled[key] = pooled.get(key, 0) + np.float32(flat[k]) * self.mean_table(a, j)
        return sum(self._deploy(F, np.array(k)) for k, F in pooled.items()) / flat[top].sum()

    def recommend(self):
        self.fit()
        return int(np.argmax(self.value()))

    def moments(self, top):
        """(weights, means, covariances) of the deployment values of some commands under a few joint hypotheses."""
        J, w = resample(self.w.ravel(), self.cfg.j_dec, np.random.default_rng(len(self.idx)))
        M, C = [], []
        for a, j in (np.unravel_index(k, self.w.shape) for k in J):
            c, d = self.cells[a], self.shift[j]
            M.append(self._deploy(self.mean_table(a, j), d)[top])
            if self.field is not None:                                                           # the averages do not depend on the offset
                G = c[1] * self.field.G[c[0], c[2], c[3]][np.ix_(top, top)]
            else:
                P = self.ix[top] + d
                S = np.sqrt(c[1]) * self._at(self.s[c[0]], P)
                G = S[:, None] * self.corr(c, P, P) * S
            if self.idx:
                L, _, Sx = self.fits[a]
                X = (self._view(c, j) * Sx[j].astype(np.float32)) * (np.float32(np.sqrt(c[1])) * self.s[c[0]])[..., None]
                U = solve_triangular(L[j], self._deploy(X, d)[top].T.astype(float), lower=True, check_finite=False)
                G = G - U.T @ U
            C.append(G)
        return w, np.stack(M), np.stack(C)

    # ---- knowledge gradient of the best deployment value
    def ask(self):
        self.fit()
        W, c, ix = self.value(), self.cfg, self.ix
        J, wj = resample(self.w.ravel(), c.j_kg, self.rng)
        J = [np.unravel_index(k, self.w.shape) for k in J]
        free = np.ones(len(self.X), bool)
        free[self.idx] = False                                                                   # the outcome would be the same
        # candidates: random with probability proportional to the uncertainty of their outcome, and the best command
        Q = [ix + self.B[j] for _, j in J]
        mean = [self._at(self.m[self.cells[a][0]], q) for (a, _), q in zip(J, Q)]
        spread = sum(p * (self.cells[a][1] * self._at(self.s[self.cells[a][0]], q) ** 2 + e ** 2) for (a, _), p, q, e in zip(J, wj, Q, mean))
        spread = np.sqrt(np.maximum(spread - sum(p * e for p, e in zip(wj, mean)) ** 2, 1e-8)) * free
        cand = self.rng.choice(len(self.X), min(c.n_cand, int(free.sum())), replace=False, p=spread / spread.sum())
        cand = np.unique(np.r_[cand, int(np.argmax(np.where(free, W, -1)))])
        top = np.argsort(-W)[:c.n_top]
        T, mu, sd2, C = [], [], [], []
        for a, j in J:
            cell, F = self.cells[a], self.mean_table(a, j)
            q, root, field_s = ix[cand] + self.B[j], np.sqrt(cell[1]), self.s[cell[0]]
            S = root * self._at(field_s, q)
            K = np.empty(self.shape + (len(q),), np.float32)                                      # (n0, n1, cand), times field below
            for k, p in enumerate(q):
                K[..., k] = self._slice(cell, p, False) * S[k]
            var = S ** 2 + JIT
            if self.idx:
                L, _, Sx = self.fits[a]
                Kx = Sx[j][:, None] * self.corr(cell, ix[self.idx], ix[cand]) * S
                V = solve_triangular(L[j], Kx, lower=True, check_finite=False)
                var = np.maximum(var - (V ** 2).sum(0), 1e-6)
                K -= self._view(cell, j) @ (Sx[j][:, None] * solve_triangular(L[j], V, lower=True, trans=1, check_finite=False)).astype(np.float32)
            T.append(self._deploy(F, self.shift[j])[top])
            C.append(self._deploy(K * (np.float32(root) * field_s)[..., None], self.shift[j])[top].T)         # (cand, top)
            mu.append(self._at(F, q))
            sd2.append(var)
        return int(cand[np.argmax(gain(wj, np.stack(T), np.stack(mu), np.stack(sd2), np.stack(C), c))])


def stack(a):
    a = np.asarray(a, float)
    return a[None] if a.ndim == 2 else a


class AveragedField:
    """Exact first two moments of g(x) = E f(x + e), e ~ N(0, sigma^2), at the commands, and of a trial y = f(x + e)."""

    def __init__(self, bank_axes, commands, m, s, sigma, prior):
        u, v = bank_axes
        h, X = float(u[1] - u[0]), np.asarray(commands)
        ga = np.exp(-0.5 * ((X[:, 0][:, None] - u[None]) / sigma) ** 2) * h / np.sqrt(2 * np.pi) / sigma
        gb = np.exp(-0.5 * ((X[:, 1][:, None] - v[None]) / sigma) ** 2) * h / np.sqrt(2 * np.pi) / sigma
        n0, n1 = len(u), len(v)
        shape = (2 * n0, 2 * n1)
        a, b = np.minimum(np.arange(2 * n0), 2 * n0 - np.arange(2 * n0)) * h, np.minimum(np.arange(2 * n1), 2 * n1 - np.arange(2 * n1)) * h
        r = np.hypot(a[:, None], b[None])
        avg = lambda F: np.einsum("ca,cb,ab->c", ga, gb, F, optimize=True)
        self.mean, self.map_var, self.s2, self.G = [], [], [], {}
        for e, (m, s) in enumerate(zip(stack(m), stack(s))):
            s = np.maximum(s, 1e-3)
            self.mean.append(avg(m)), self.map_var.append(np.maximum(avg(m ** 2) - avg(m) ** 2, 0)), self.s2.append(avg(s ** 2))
            A = (ga[:, :, None] * gb[:, None] * s[None]).reshape(len(X), -1)                      # (commands, nodes)
            fa, part, white = np.fft.rfft2(A.reshape(-1, n0, n1), shape).astype(np.complex64), {}, A @ A.T
            for (_, _, ell, nu) in {(e, 0, *c[2:]) for c, _ in prior.hyper if c[0] == e}:
                if ell not in part:
                    conv = np.fft.irfft2(fa * np.fft.rfft2(matern(r, ell))[None], shape)[:, :n0, :n1].reshape(len(X), -1)
                    part[ell] = A @ conv.T
                G = (1 - nu) * part[ell] + nu * white
                self.G[e, ell, nu] = 0.5 * (G + G.T)

    def of(self, c):
        """Prior mean, covariance of the averaged field and variance of one trial around it, for a cell."""
        G = c[1] * self.G[c[0], c[2], c[3]]
        return self.mean[c[0]], G, self.map_var[c[0]] + np.maximum(c[1] * self.s2[c[0]] - np.diag(G), 0) + JIT


class JitterLearner:
    """The error is redrawn at every motion: a Gaussian process on the averaged reward, with the noise that the map predicts."""

    def __init__(self, field_, prior, config=Config(), rng=None):
        self.F, self.cfg, self.rng = field_, config, rng or np.random.default_rng(0)
        self.cells = [c for c, w in prior.hyper if w > 1e-3]
        self.lc0 = np.log([w for _, w in prior.hyper if w > 1e-3])
        self.idx, self.y = [], []
        self.of = {c: field_.of(c) for c in self.cells}

    def tell(self, i, y):
        self.idx.append(int(i))
        self.y.append(float(y))

    def fit(self):
        i, y, lm = np.array(self.idx, int), np.array(self.y), []
        self.fits = []
        for c in self.cells:
            mean, G, noise = self.of[c]
            L = np.linalg.cholesky(G[np.ix_(i, i)] + np.diag(noise[i]))
            e = solve_triangular(L, y - mean[i], lower=True)
            lm.append(-0.5 * e @ e - np.log(np.diag(L)).sum())
            self.fits.append((L, mean + G[:, i] @ solve_triangular(L, e, lower=True, trans=1)))
        lw = np.array(lm) + self.lc0
        self.w = np.exp(lw - lw.max())
        self.w /= self.w.sum()

    def value(self):
        return sum(w * f[1] for w, f in zip(self.w, self.fits))

    def recommend(self):
        self.fit()
        return int(np.argmax(self.value()))

    def moments(self, top):
        C, i = [], np.array(self.idx, int)
        for c, (L, _) in zip(self.cells, self.fits):
            G = self.of[c][1]
            U = solve_triangular(L, G[np.ix_(i, top)], lower=True)
            C.append(G[np.ix_(top, top)] - U.T @ U)
        return self.w, np.stack([f[1][top] for f in self.fits]), np.stack(C)

    def ask(self):
        self.fit()
        W, c, i = self.value(), self.cfg, np.array(self.idx, int)
        J, wj = resample(self.w, c.j_kg, self.rng)
        p = np.sqrt(np.maximum(sum(w * (self.of[c][2] + np.diag(self.of[c][1])) for w, c in zip(self.w, self.cells)), 1e-8))
        cand = self.rng.choice(len(W), min(c.n_cand, len(W)), replace=False, p=p / p.sum())
        top = np.argsort(-W)[:c.n_top]
        cand = np.unique(np.r_[cand, top[0]])
        T, mu, sd2, C = [], [], [], []
        for a in J:
            (_, G, noise), (L, M) = self.of[self.cells[a]], self.fits[a]
            V = solve_triangular(L, G[np.ix_(i, cand)], lower=True)
            U = solve_triangular(L, G[np.ix_(i, top)], lower=True)
            T.append(M[top])
            mu.append(M[cand])
            sd2.append(np.maximum(G[cand, cand] - (V ** 2).sum(0), 1e-9) + noise[cand])
            C.append(G[np.ix_(cand, top)] - V.T @ U)
        return int(cand[np.argmax(gain(wj, np.stack(T), np.stack(mu), np.stack(sd2), np.stack(C), c))])
