"""One learning session with the object-frame learner, on the episodes of round 1 (same offsets, same simulator, same commands)."""
import numpy as np

from relbo.scenarios import Episode, grid_for

from .model import AveragedField, Config, JitterLearner, ObjectFrameLearner

_FIELD = {}                                       # the averaged field is the same for every seed; only the last one is kept


def learner(bank, X, m, s, scenario, sigma, prior, config, rng):
    if scenario != "jitter":
        return ObjectFrameLearner((bank.u, bank.v), X, m, s, scenario, sigma, prior, config, rng)
    key = (bank.name, sigma, id(m), id(s), id(prior))
    if key not in _FIELD:
        _FIELD.clear()
        _FIELD[key] = AveragedField((bank.u, bank.v), X, m, s, sigma, prior)
    return JitterLearner(_FIELD[key], prior, config, rng)


def run(bank, m, s, scenario, sigma, seed, prior, config=Config(), budget=30, checkpoints=(0, 5, 10, 20, 30), believed=None):
    ep, X = Episode(bank, scenario, sigma, seed), grid_for(bank).X
    L = learner(bank, X, m, s, scenario, believed or sigma, prior, config, np.random.default_rng([seed, 41]))
    V = ep.deploy(X)
    top, out = V.max(), {}
    for t in range(budget + 1):
        if t in checkpoints:
            out[t] = float((top - V[L.recommend()]) / top)
        if t < budget:
            i = L.ask()
            L.tell(i, ep.trial(X[i]))
    return out
