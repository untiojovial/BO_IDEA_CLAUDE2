"""Deployment value from data gathered by ANY optimiser, with the surrogate of axisforge_bo.

Only the law of the relative error changes between recommenders; data, kernel, priors and commands are the same.
"""
import numpy as np

from axisforge_bo import ExactGP, StationaryKernel

from .engine import AMP0, LENGTHS, LEVEL0, NOISES, evidence


def deployment_value(X, y, commands, nodes, weights):
    """Posterior mean of E[h(x + D)] averaged over the hyper-parameter grid of the engine (flat prior mean)."""
    X, y = np.asarray(X), np.asarray(y)
    fits = []
    for ell in LENGTHS:
        K0 = StationaryKernel(ell, 1.0, "matern52")(X, X)
        for nz in NOISES:
            lm, _, _, level, _ = evidence(K0, nz, y[None] - LEVEL0, AMP0)
            fits.append((float(lm[0]), ell, nz, float(level[0]) + LEVEL0))
    fits.sort(key=lambda f: -f[0])
    out, used = np.zeros(len(commands)), 0.0
    for lm, ell, nz, level in fits[:4]:
        if lm <= fits[0][0] - 3.0:                                       # same cut as the engine
            break
        w = np.exp(lm - fits[0][0])
        gp = ExactGP(StationaryKernel(ell, 1.0, "matern52"), nz + 1e-8).fit(X, y - level)
        out += w * (level + sum(wi * gp.predict(commands + q)[0] for q, wi in zip(nodes, weights)))
        used += w
    return out / used
