"""Round 2: the same learner with a prior on the hyper-parameters fitted on training objects (empirical Bayes).

Round 1 (engine.py, frozen) gave the same prior weight to every hyper-parameter, including "ignore the map" and "the map
is wrong in a smooth, structured way". On training objects, where the true offset is known, the prior can be estimated.
"""
import numpy as np
from scipy.special import logsumexp

from .engine import LEVEL0, Learner, evidence

ELL = (0.001, 0.008, 0.014, 0.024, 0.040)       # 1 mm: errors without spatial structure
NOISE = (1e-4, 0.03, 0.2, 1.0)
AMP = (0.05, 0.1, 0.2, 0.35)
TRUST = (0.0, 0.5, 1.0)
CELLS = [(t, e, n, a) for t in TRUST for e in ELL for n in NOISE for a in AMP]


def em(L, iterations=500, pseudo=0.02):
    """Mixture weights that maximise the evidence. L: (episodes, cells) log evidence."""
    w = np.full(L.shape[1], 1 / L.shape[1])
    for _ in range(iterations):
        q = L + np.log(w)
        q = np.exp(q - logsumexp(q, axis=1)[:, None])
        w = (q.sum(0) + pseudo) / (q.sum() + pseudo * len(w))
    return w


class CalibratedLearner(Learner):
    def __init__(self, *a, hyper, keep=4, **k):
        super().__init__(*a, **k)
        self.cells = [(c, np.log(w)) for c, w in hyper if w > 1e-3 and (self.prior is not None or c[0] == 0)]
        self.keep = keep

    def fit(self):
        idx, y = np.array(self.idx), np.array(self.y)
        fits, bonus, K, self.pairs = [], [], {}, self.g.pairs(self.all, idx)
        for (tr, ell, nz, a0), lw in self.cells:
            if ell not in K:
                K[ell] = self.g.cov(self.g.table(ell, np.zeros((1, 2)), np.ones(1), "k"), idx, idx)
            base = (1 - tr) * LEVEL0
            lm, L, A, level, amp2 = evidence(K[ell], nz, y[None] - tr * self.MX[:, idx] - base, a0)
            fits.append((lm + lw, ell, nz, L, A, level + base, amp2, tr))
        prior = self.logp0 - logsumexp(self.logp0)
        ev = np.array([logsumexp(f[0] + prior) for f in fits])
        self.fits = [fits[k] for k in np.argsort(-ev)[:self.keep] if ev[k] > ev.max() - 3.0]
        lm = np.stack([f[0] for f in self.fits])
        lb = logsumexp(lm, axis=0)
        w = prior + self.m.temper * lb + lm - lb if self.m.register else lm
        w = np.exp(w - w.max())
        self.w = w / w.sum()
