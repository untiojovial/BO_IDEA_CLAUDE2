"""The object-frame learner of round 2 against a dense computation without shortcuts."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from relbo2.model import JIT, AveragedField, Config, JitterLearner, ObjectFrameLearner, Prior, matern  # noqa: E402

H, SIGMA = 0.003, 0.006
HYPER = [((0, 0.7, 0.010, 0.2), 0.5), ((0, 2.0, 0.020, 0.5), 0.3), ((1, 1.0, 0.010, 0.2), 0.2)]     # (expert, scale, length, white part)


def problem(scenario, config=Config(), n=6, seed=0):
    u, v = np.arange(-20, 21) * H, np.arange(-18, 19) * H
    U, V = np.meshgrid(u, v, indexing="ij")
    m = 0.8 * np.exp(-((U - 0.006) ** 2 / 2e-4 + V ** 2 / 4e-4))
    s = 0.05 + 0.5 * m * (1 - m) + 0.1 * np.exp(-(U ** 2 + (V - 0.01) ** 2) / 3e-4)
    s[(abs(U) > 0.045) | (abs(V) > 0.040)] = 1e-3                      # no error far from the object, so that borders do not matter
    m, s = np.stack([m, 0.3 * (m > 0.05)]), np.stack([s, 0.4 * (s > 2e-3) + 1e-3])          # the second expert only knows the footprint
    a, b = np.arange(-4, 5) * 0.006, np.arange(-3, 4) * 0.006
    X = np.stack(np.meshgrid(a, b, indexing="ij"), -1).reshape(-1, 2)
    if scenario == "jitter":
        L = JitterLearner(AveragedField((u, v), X, m, s, SIGMA, Prior(HYPER)), Prior(HYPER), config, np.random.default_rng(1))
    else:
        L = ObjectFrameLearner((u, v), X, m, s, scenario, SIGMA, Prior(HYPER), config, np.random.default_rng(1))
    r = np.random.default_rng(seed)
    for i in r.choice(len(X), n, replace=False):
        L.tell(i, r.uniform())
    P = np.stack([U.ravel(), V.ravel()], -1)
    return L, X, P, m.reshape(2, -1), s.reshape(2, -1)


def dense(L, X, P, m, s, scenario, rho):
    """Joint Gaussian of the whole field for every hypothesis; Gaussian weights for every average."""
    y, obs, total, weights = np.array(L.y), X[L.idx], 0, []
    node = {tuple(np.round(p / H).astype(int)): i for i, p in enumerate(P)}
    memo = {}

    def gauss(c, var):                                                 # weights of an average around c; a single node if var = 0
        key = (*np.round(c / H).astype(int), var > 1e-12 and round(var, 12))
        if key not in memo:
            memo[key] = (np.exp(-0.5 * ((P - c) ** 2).sum(1) / var) * H * H / (2 * np.pi * var)) if var > 1e-12 else np.eye(1, len(P), node[key[:2]])[0]
        return memo[key]
    values = []
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    maps, scales = m, s
    for (e, lam, ell, nu), wh in HYPER:
        m, s = maps[e], scales[e]
        K = lam * s[:, None] * s[None] * ((1 - nu) * matern(D, ell) + nu * (D < 1e-9))
        for b, lb in zip(L.B * H, L.lb0) if scenario != "jitter" else [(np.zeros(2), 0.0)]:
            if scenario == "jitter":
                A = np.stack([gauss(x, SIGMA ** 2) for x in obs])
                second = A @ (m ** 2) - (A @ m) ** 2 + A @ (np.diag(K)) - np.einsum("ij,jk,ik->i", A, K, A)
                Kyy = A @ K @ A.T + np.diag(second + JIT)
            else:
                A = np.stack([gauss(x + b, 0) for x in obs])
                Kyy = A @ (K @ A.T) + JIT * np.eye(len(y))
            r = y - A @ m
            post = m + K @ (A.T @ np.linalg.solve(Kyy, r))
            weights.append(np.log(wh) + lb - 0.5 * r @ np.linalg.solve(Kyy, r) - 0.5 * np.linalg.slogdet(Kyy)[1])
            if scenario in ("rehearsal", "jitter"):
                c, var = X, SIGMA ** 2
            else:
                c, var = X + rho * b, (1 - rho ** 2) * SIGMA ** 2
            values.append(np.stack([gauss(x, var) for x in c]) @ post)
    w = np.exp(np.array(weights) - max(weights))
    return w / w.sum() @ np.array(values)


@pytest.mark.parametrize("scenario,rho", [("rehearsal", None), ("fresh", 0.0), ("same", 1.0), ("jitter", None)])
def test_value_equals_the_dense_posterior(scenario, rho):
    L, X, P, m, s = problem(scenario, Config(keep=10 ** 6))
    L.fit()
    ref = dense(L, X, P, m, s, scenario, rho)
    assert np.abs(L.value() - ref).max() < 4e-3                       # pruned weights and truncated borders


def test_kg_covariance_predicts_the_next_posterior():
    """After a real outcome, the refitted value of one hypothesis moves by C / var * (y - mu), as the knowledge gradient assumes."""
    prior = [((1, 0.7, 0.010, 0.2), 1.0)]
    L, X, P, m, s = problem("jitter")
    F = AveragedField((np.arange(-20, 21) * H, np.arange(-18, 19) * H), X, m.reshape(2, 41, 37), s.reshape(2, 41, 37), SIGMA, Prior(prior))
    A = JitterLearner(F, Prior(prior))
    A.idx, A.y = list(L.idx), list(L.y)
    A.fit()
    before, i, c = A.value(), np.array(A.idx), 11
    _, G, noise = F.of(prior[0][0])
    K = G[np.ix_(i, i)] + np.diag(noise[i])
    cov = G[c] - G[c, i] @ np.linalg.solve(K, G[i])
    var = cov[c] + noise[c]
    A.tell(c, 0.9)
    A.fit()
    assert np.allclose(A.value(), before + cov / var * (0.9 - before[c]), atol=1e-6)


def test_without_data_the_decision_is_that_of_the_averaged_map():
    for sc in ("rehearsal", "jitter", "fresh"):
        L, X, P, m, s = problem(sc, n=0)
        W = np.array([(np.exp(-0.5 * ((P - x) ** 2).sum(1) / SIGMA ** 2) * H * H / (2 * np.pi * SIGMA ** 2)) @ (0.8 * m[0] + 0.2 * m[1]) for x in X])
        L.fit()
        assert L.recommend() == int(W.argmax()) and np.abs(L.value() - W).max() < 3e-3


@pytest.mark.parametrize("scenario", ["fresh", "same", "jitter", "rehearsal"])
def test_knowledge_gradient_asks_for_valid_new_commands(scenario):
    L, X, *_ = problem(scenario, Config(n_cand=20, j_kg=6))
    for _ in range(3):
        i = L.ask()
        assert 0 <= i < len(X) and (scenario == "jitter" or i not in L.idx)
        L.tell(i, 0.5)
