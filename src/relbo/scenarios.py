"""Execution-error scenarios on tabulated grasp banks, and the methods compared in each one."""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .engine import Grid, Learner, Method

COMMAND_STEP = 0.006
SCENARIOS = ("rehearsal", "jitter", "same", "fresh")


class Bank:
    """Bilinear interpolation of a tabulated score; zero outside the table (no contact with the object)."""

    def __init__(self, path):
        z = np.load(path)
        self.u, self.v, self.F, self.half = z["u"], z["v"], z["F"].astype(float), z["half"]
        self.step = float(self.u[1] - self.u[0])
        self.name = Path(path).stem

    def interp(self, table, pts):
        q = np.atleast_2d(pts)
        c = [(q[..., 0] - self.u[0]) / self.step, (q[..., 1] - self.v[0]) / self.step]
        return map_coordinates(table, c, order=1, mode="constant", cval=0.0)

    def smooth(self, var):
        if var <= 0:
            return self.F
        return gaussian_filter(self.F, np.sqrt(var) / self.step, mode="constant", truncate=5)

    def inside(self):
        """Share of the workspace with a positive score."""
        m = (abs(self.u)[:, None] <= self.half[0]) & (abs(self.v)[None] <= self.half[1])
        return float((self.F[m] > 0).mean()), float(self.F[m].max())


class Episode:
    """One learning session followed by deployment.

    rehearsal  error-free trials, deployment error N(0, s2)             (Nogueira et al. 2016, Castanheira et al. 2018)
    jitter     independent error in every trial and at deployment       (Garcia-Barcos and Martinez-Cantin 2021)
    same       one offset shared by all trials and by deployment        (one calibration, never repeated)
    fresh      one offset shared by all trials, an independent one at deployment  (recalibration, new session, new robot)
    A float in [0, 1] is the correlation between the two offsets: same = 1.0, fresh = 0.0.
    """

    def __init__(self, bank, scenario, sigma, seed):
        self.bank, self.sc, self.s2 = bank, scenario, sigma**2
        self.rng = np.random.default_rng([seed, 11])
        draw = self.rng.standard_normal(2) * sigma                       # same draw in every scenario (paired)
        self.rho = {"same": 1.0, "fresh": 0.0}.get(scenario, scenario if isinstance(scenario, float) else None)
        self.b = draw if self.rho is not None else np.zeros(2)
        if self.rho is None:                                             # rehearsal, jitter
            self.Vtab, self.vshift = bank.smooth(self.s2), np.zeros(2)
        else:
            self.Vtab, self.vshift = bank.smooth((1 - self.rho**2) * self.s2), self.rho * self.b

    def trial(self, x):
        e = self.rng.standard_normal(2) * np.sqrt(self.s2) if self.sc == "jitter" else 0.0
        return float(self.bank.interp(self.bank.F, x + self.b + e)[0])

    def deploy(self, X):
        """Expected score of each command at deployment."""
        return self.bank.interp(self.Vtab, X + self.vshift)


def relative_variance(scenario, s2):
    """Variance of the law that turns the regression function of the trials into the deployment value (Theorem 1)."""
    if scenario == "rehearsal":
        return s2
    if scenario == "jitter":
        return 0.0
    rho = {"same": 1.0, "fresh": 0.0}.get(scenario, scenario)
    return 2 * (1 - rho) * s2


def methods(scenario, sigma):
    s2 = sigma**2
    rv = relative_variance(scenario, s2)
    rho = {"same": 1.0, "fresh": 0.0}.get(scenario, scenario if isinstance(scenario, float) else None)
    out = {
        "BO": Method("BO", 0.0, "ei"),
        "UBO": Method("UBO", s2, "uei"),
        "KG-nominal": Method("KG-nominal", 0.0),
        "KG-UBO": Method("KG-UBO", s2),
        "REBO": Method("REBO", rv),
        "BO+map": Method("BO+map", 0.0, "ei", use_map=True),
        "UBO+map": Method("UBO+map", s2, "uei", use_map=True),
        "KG-UBO+map": Method("KG-UBO+map", s2, use_map=True),
        "REBO+map-noreg": Method("REBO+map-noreg", rv, use_map=True),
    }
    if rho is not None:
        out["REBO+map"] = Method("REBO+map", rv, use_map=True, register=True, shift_var=s2, rho=float(rho))
        out["REBO+map-untempered"] = Method("REBO+map-untempered", rv, use_map=True, register=True, shift_var=s2, rho=float(rho), temper=1.0)
    else:
        out["REBO+map"] = Method("REBO+map", rv, use_map=True)
    return out


_GRIDS = {}


def grid_for(bank):
    if bank.name not in _GRIDS:
        _GRIDS[bank.name] = Grid(bank.half, COMMAND_STEP)
    return _GRIDS[bank.name]


def run(bank, scenario, sigma, name, seed, budget=30, n0=5, prior=None, smoothed_prior=None, map_sd=None, assumed=None,
        checkpoints=(5, 10, 15, 20, 30)):
    """Normalised regret of the recommended command after each checkpoint."""
    ep, g = Episode(bank, scenario, sigma, seed), grid_for(bank)
    m = (assumed or methods(scenario, sigma))[name]
    pr = None
    if m.use_map:
        pr = smoothed_prior if (scenario == "jitter" and name.startswith("REBO")) else prior
    rng = np.random.default_rng([seed, 23])
    L = Learner(g, m, prior=pr, rng=rng, map_sd=map_sd if m.use_map else None,
                repeat=scenario == "jitter")
    V = ep.deploy(g.X)
    top = V.max()
    for i in np.random.default_rng([seed, 37]).choice(len(g.X), n0, replace=False):
        L.tell(i, ep.trial(g.X[i]))
    out = {}
    for t in range(n0, budget + 1):
        if t in checkpoints:
            out[t] = float((top - V[L.recommend()]) / top)
        if t < budget:
            i = L.ask()
            L.tell(i, ep.trial(g.X[i]))
    return out
