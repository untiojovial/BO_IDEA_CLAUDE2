"""Bayesian optimisation of the deployment value under exploration and deployment execution error.

Conventions (metres). A command x touches the object at x + (error). During exploration the error is b + e_i, with b
shared by the session and e_i fresh per trial; at deployment it is b' + e'. The surrogate is a Gaussian process on the
COMMANDED inputs, h(x), i.e. on what the robot can actually regress. A method is defined by the law it uses to turn h
into a deployment value: value(x) = E[h(x + D)], D ~ N(0, target_var I).
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import logsumexp

from axisforge_bo import StationaryKernel, expected_improvement

LENGTHS = (0.008, 0.014, 0.024, 0.040)          # metres, isotropic Matern 5/2
NOISES = (1e-4, 0.03, 0.2, 1.0)                 # noise variance / signal variance (jittered trials are almost binary)
OFFSETS_KG = 12                                 # offset hypotheses carried by the knowledge gradient
TRUST = (0.0, 0.5, 1.0)                         # weight of the affordance map in the prior mean, chosen by the evidence
AMP0, NU0, LEVEL0 = 0.35, 4.0, 0.2                          # scaled-inverse-chi2 prior on the signal standard deviation
GH = 7


def evidence(K0, nz, R0, a0):
    """GP with a level ~ N(0, amp^2) and amplitude ~ scaled-inverse-chi2(NU0, a0^2) integrated out.

    R0 has one residual vector per row (y minus prior mean). Returns log evidence, Cholesky factor, weights (n, rows),
    posterior mean level and posterior mean signal variance.
    """
    n = R0.shape[1]
    L = np.linalg.cholesky(K0 + (nz + 1e-8) * np.eye(n))
    one = cho_solve((L, True), np.ones(n))
    s, t = one.sum(), R0 @ one
    level = t / (1 + s)
    q = np.einsum("bn,nb->b", R0, cho_solve((L, True), R0.T)) - t**2 / (1 + s)
    A = cho_solve((L, True), (R0 - level[:, None]).T)
    lm = (-np.log(np.diag(L)).sum() - 0.5 * np.log(1 + s) + 0.5 * NU0 * np.log(NU0 * a0**2)
          - 0.5 * (n + NU0) * np.log(NU0 * a0**2 + q))
    return lm, L, A, level, (NU0 * a0**2 + q) / (NU0 + n)


@lru_cache(maxsize=None)
def gauss_nodes(var, d=2, order=GH):
    """Tensor Gauss-Hermite rule for N(0, var I_d)."""
    if var <= 0:
        return np.zeros((1, d)), np.ones(1)
    z, w = hermegauss(order)
    w = w / w.sum()
    pts = np.stack(np.meshgrid(*[z] * d, indexing="ij"), -1).reshape(-1, d) * np.sqrt(var)
    wts = np.prod(np.stack(np.meshgrid(*[w] * d, indexing="ij"), -1).reshape(-1, d), axis=1)
    keep = wts > 1e-7
    return pts[keep], wts[keep] / wts[keep].sum()


def sigma_points(var, d=2):
    """Scaled unscented transform with alpha = 1, kappa = 0 (Garcia-Barcos and Martinez-Cantin, 2021, eq. 9)."""
    off = np.sqrt(2 * d * var) * np.eye(d)
    return np.vstack([np.zeros(d), off, -off]), np.r_[0.5, np.full(2 * d, 1 / (4 * d))]


class Grid:
    """Regular grid of commands; covariances are read from a table over lattice differences."""

    def __init__(self, half, step):
        self.n = [int(round(h / step)) for h in half]
        self.axes = [np.arange(-n, n + 1) * step for n in self.n]
        self.step = step
        self.X = np.stack(np.meshgrid(*self.axes, indexing="ij"), -1).reshape(-1, len(half))
        self.ij = np.stack(np.meshgrid(*[np.arange(2 * n + 1) for n in self.n], indexing="ij"), -1).reshape(-1, len(half))
        d = [np.arange(-2 * n, 2 * n + 1) * step for n in self.n]
        self.diff = np.stack(np.meshgrid(*d, indexing="ij"), -1).reshape(-1, len(half))
        self.dshape = tuple(4 * n + 1 for n in self.n)
        self._cache = {}

    def table(self, length, nodes, weights, key):
        """Table of sum_q w_q k(r + node_q) over all lattice differences r (unit amplitude)."""
        k = (length, key)
        if k not in self._cache:
            kern = StationaryKernel(length, 1.0, "matern52")
            out = np.zeros(len(self.diff))
            for q, w in zip(nodes, weights):
                out += w * kern(self.diff + q, np.zeros((1, self.diff.shape[1])))[:, 0]
            self._cache[k] = out.reshape(self.dshape)
        return self._cache[k]

    def pairs(self, rows, cols):
        """Flat position of x_rows - x_cols in the tables."""
        out = 0
        for j, n in enumerate(self.n):
            out = out * (4 * n + 1) + self.ij[rows, j][:, None] - self.ij[cols, j][None] + 2 * n
        return out

    def cov(self, table, rows, cols):
        """Matrix table[x_rows - x_cols]."""
        return table.ravel()[self.pairs(rows, cols)]


@dataclass(frozen=True)
class Method:
    name: str
    target_var: float                 # variance of the law applied to h when valuing a command
    acquisition: str = "kg"           # "kg", "ei" (nominal) or "uei" (unscented expected improvement)
    use_map: bool = False             # affordance map as prior mean
    register: bool = False            # infer the session offset b from the map
    shift_var: float = 0.0            # prior variance of b (registration)
    rho: float = 0.0                  # correlation between b and b' (registration)
    temper: float = 0.4               # exponent of the likelihood of b: the error of the map looks like an offset


class Learner:
    """Sequential design on a grid. `prior` maps contact points to the affordance map; None means a flat prior."""

    def __init__(self, grid, method, prior=None, rng=None, n_candidates=120, fantasies=8, map_sd=None,
                 repeat=False):
        self.g, self.m, self.prior, self.rng = grid, method, prior, rng or np.random.default_rng(0)
        self.nc, self.nf = n_candidates, 5 if method.register else fantasies
        self.idx, self.y, self.repeat = [], [], repeat
        self.all = np.arange(len(grid.X))
        self.map_sd = map_sd
        v = method.target_var
        if method.acquisition == "uei":
            self.nodes, self.weights = sigma_points(v)
        else:
            self.nodes, self.weights = gauss_nodes(v)
        if method.register:
            r = np.linspace(-2.4, 2.4, 9) * np.sqrt(method.shift_var)
            self.B = np.stack(np.meshgrid(r, r, indexing="ij"), -1).reshape(-1, 2)
            self.logp0 = -0.5 * (self.B**2).sum(1) / method.shift_var
        else:
            self.B, self.logp0 = np.zeros((1, 2)), np.zeros(1)
        self.MX = self._map(self.g.X[None] + self.B[:, None])            # (B, grid): map at the touched point
        self.MT = self._target_map()                                     # (B, grid): map part of the deployment value

    def _map(self, pts):
        return np.zeros(pts.shape[:-1]) if self.prior is None else self.prior(pts.reshape(-1, 2)).reshape(pts.shape[:-1])

    def _deploy_nodes(self):
        """Nodes of b' given b: mean rho b, variance (1 - rho^2) shift_var."""
        return gauss_nodes((1 - self.m.rho**2) * self.m.shift_var)

    def _target_map(self):
        if self.m.register:
            q, w = self._deploy_nodes()
            return np.stack([sum(wi * self._map(self.g.X + self.m.rho * b + qi) for qi, wi in zip(q, w)) for b in self.B])
        return sum(w * self._map(self.g.X[None] + q) for q, w in zip(self.nodes, self.weights))

    def _target_table(self, length, j):
        if self.m.register:                                              # h(x + b' - b), b fixed to hypothesis j
            q, w = self._deploy_nodes()
            return self.g.table(length, q + (self.m.rho - 1) * self.B[j], w, ("reg", self.m.rho, self.m.shift_var, j))
        return self.g.table(length, self.nodes, self.weights, (self.m.acquisition == "uei", self.m.target_var))

    def tell(self, i, y):
        self.idx.append(int(i))
        self.y.append(float(y))

    def fit(self):
        """Grid over length scale, noise and trust in the map; jointly over the offset hypotheses when registering."""
        idx, y = np.array(self.idx), np.array(self.y)
        fits, self.pairs = [], self.g.pairs(self.all, idx)
        for ell in LENGTHS:
            K0 = self.g.cov(self.g.table(ell, np.zeros((1, 2)), np.ones(1), "k"), idx, idx)
            for nz in NOISES:
                for tr in (0.0,) if self.prior is None else TRUST:
                    base = (1 - tr) * LEVEL0
                    a0 = AMP0 if self.map_sd is None else tr * self.map_sd + (1 - tr) * AMP0
                    lm, L, A, level, amp2 = evidence(K0, nz, y[None] - tr * self.MX[:, idx] - base, a0)
                    fits.append((lm, ell, nz, L, A, level + base, amp2, tr))
        prior = self.logp0 - logsumexp(self.logp0)
        ev = np.array([logsumexp(f[0] + prior) for f in fits])
        order = [k for k in np.argsort(-ev)[:4] if ev[k] > ev.max() - 3.0]
        self.fits = [fits[k] for k in order]
        lm = np.stack([f[0] for f in self.fits])                         # log p(y | hyper-parameters, b)
        lb = logsumexp(lm, axis=0)                                       # log p(y | b); only this factor is tempered
        w = prior + self.m.temper * lb + lm - lb if self.m.register else lm
        w = np.exp(w - w.max())
        self.w = w / w.sum()                                             # joint weights (hyper-parameters, offset)

    def _target(self, f, j):
        """Mean of the deployment value of every command under fit f and offset hypothesis j."""
        _, ell, _, _, A, level, _, tr = f
        C = self._target_table(ell, j).ravel()[self.pairs]
        return tr * self.MT[j] + level[j] + C @ A[:, j]

    def value(self):
        """Posterior mean of the deployment value of every command."""
        out, used = np.zeros(len(self.all)), 0.0
        cut = 1e-2 * self.w.max()
        for a, f in enumerate(self.fits):
            for j in np.flatnonzero(self.w[a] > cut):
                out += self.w[a, j] * self._target(f, j)
                used += self.w[a, j]
        return out / used                                                # renormalise over the hypotheses kept

    def recommend(self):
        self.fit()
        return int(np.argmax(self.value()))

    def ask(self):
        self.fit()
        cand = self.rng.choice(self.all, min(self.nc, len(self.all)), replace=False)
        greedy = int(np.argmax(self.value()))
        cand = np.unique(np.r_[cand, greedy])
        if not self.repeat or self.m.acquisition != "kg":                # EI/UEI never repeat a command: see docs/PROTOCOLO.md
            cand = np.setdiff1d(cand, self.idx)
        if self.m.acquisition == "kg":
            return int(cand[np.argmax(self._kg(cand))])
        score, X = np.zeros(len(cand)), self.idx
        for a, f in enumerate(self.fits):
            _, ell, nz, L, A, level, amp2, tr = f
            inc = self._target(f, 0).max()
            nodes, wts = (self.nodes, self.weights) if self.m.acquisition == "uei" else (np.zeros((1, 2)), np.ones(1))
            for q, w in zip(nodes, wts):
                C = self.g.cov(self.g.table(ell, q[None], np.ones(1), ("pt", *np.round(q, 9))), cand, np.array(X))
                mu = tr * self._map(self.g.X[cand] + q) + level[0] + C @ A[:, 0]
                var = amp2[0] * np.maximum(1 - (solve_triangular(L, C.T, lower=True) ** 2).sum(0), 0)
                score += self.w[a, 0] * w * expected_improvement(-mu, var, -inc)
        return int(cand[np.argmax(score)])

    def _kg(self, cand):
        """One-step knowledge gradient of the maximal deployment value; offset hypotheses are re-weighted by the fantasy."""
        f, w = self.fits[0], self.w[0]
        _, ell, nz, L, A, level, amp2, tr = f
        idx = np.array(self.idx)
        J, wj = np.array([0]), np.ones(1)
        if len(w) > 1:                                                   # systematic resampling of the offset hypotheses
            u = (self.rng.random() + np.arange(OFFSETS_KG)) / OFFSETS_KG
            J, c = np.unique(np.minimum(np.searchsorted(np.cumsum(w / w.sum()), u), len(w) - 1), return_counts=True)
            wj = c / c.sum()
        k0 = self.g.table(ell, np.zeros((1, 2)), np.ones(1), "k")
        Kc = self.g.cov(k0, cand, idx)
        V = solve_triangular(L, Kc.T, lower=True)
        s2 = np.maximum(1 - (V**2).sum(0), 1e-9) + nz                    # predictive variance / amplitude^2
        T = np.stack([self._target(f, j) for j in J])                    # (J, grid)
        keep = np.argsort(-(wj @ T))[:400]                               # commands that can plausibly become the best
        T = T[:, keep]
        mu = np.stack([tr * self.MX[j, cand] + level[j] + Kc @ A[:, j] for j in J])
        S = np.empty((len(J), len(cand), len(keep)))
        P, G = self.g.pairs(keep, cand), cho_solve((L, True), Kc.T)
        for a, j in enumerate(J):
            tab = self._target_table(ell, j).ravel()
            S[a] = (tab[P] - tab[self.pairs[keep]] @ G).T
        sd = np.sqrt(amp2[J][:, None] * s2[None])                        # (J, cand)
        z, wz = hermegauss(self.nf)
        wz = wz / wz.sum()
        base = (wj @ T).max()
        gain, alpha = np.zeros(len(cand)), self.m.temper if self.m.register else 1.0
        for a in range(len(J)):                                          # truth: hypothesis a; outcome y = mu_a + sd_a z
            for zz, ww in zip(z, wz):
                y = mu[a] + sd[a] * zz
                r = y[None] - mu
                lp = np.log(wj)[:, None] + alpha * (-np.log(sd) - 0.5 * (r / sd) ** 2)
                p = np.exp(lp - lp.max(0))
                p /= p.sum(0)
                new = p.T @ T
                for b in range(len(J)):
                    new += (p[b] * r[b] / s2)[:, None] * S[b]
                gain += wj[a] * ww * (new.max(1) - base)
        return gain
