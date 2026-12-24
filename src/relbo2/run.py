"""One learning session with the object-frame learner, on the episodes of round 1 (same offsets, same simulator, same commands)."""
import numpy as np

from relbo.scenarios import Episode, grid_for

from .model import AveragedField, Config, JitterLearner, ObjectFrameLearner, promise

_FIELD = {}                                       # the averaged field is the same for every seed; only the last few are kept


def averaged(bank, X, m, s, sigma, prior):
    key = (bank.name, round(sigma, 6), id(m), id(s), id(prior))
    if key not in _FIELD:
        if len(_FIELD) > 2:
            _FIELD.clear()
        _FIELD[key] = AveragedField((bank.u, bank.v), X, m, s, sigma, prior)
    return _FIELD[key]


def learner(bank, X, m, s, scenario, sigma, prior, config, rng):
    if scenario == "jitter":
        return JitterLearner(averaged(bank, X, m, s, sigma, prior), prior, config, rng)
    L = ObjectFrameLearner((bank.u, bank.v), X, m, s, scenario, sigma, prior, config, rng)
    return L


def run(bank, m, s, scenario, sigma, seed, prior, config=Config(), budget=30, checkpoints=(0, 5, 10, 20, 30), believed=None, trace=None):
    ep, X = Episode(bank, scenario, sigma, seed), grid_for(bank).X
    L = learner(bank, X, m, s, scenario, believed or sigma, prior, config, np.random.default_rng([seed, 41]))
    V = ep.deploy(X)
    top, out, home = V.max(), {}, None
    for t in range(budget + 1):
        if t in checkpoints:
            i = L.recommend()
            home = i if t == 0 else home                                                         # the decision of the map
            out[t] = float((top - V[i]) / top)
            if trace is not None and t == budget:                                                # what it believes it has gained, and what it has
                if getattr(L, "blur", 0) > 0:
                    L.field = averaged(bank, X, m, s, L.blur * L.h, prior)
                trace.extend(x / float(top) for x in (*promise(L, i, home), float(V[i] - V[home])))
        if t < budget:
            i = L.ask()
            L.tell(i, ep.trial(X[i]))
    return out
