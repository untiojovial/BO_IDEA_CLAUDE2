"""Checks of the theory by routes that do not use the engine: exact Gaussian algebra, Monte Carlo and quadrature."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from relbo.engine import Grid, Learner, Method, gauss_nodes, sigma_points  # noqa: E402

rng = np.random.default_rng(0)


def rbf(a, b, l=1.0):
    return np.exp(-0.5 * (a[:, None] - b[None]) ** 2 / l**2)


@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0])
def test_law_of_the_difference_exact_1d(rho):
    """E[f(x+b')|y] by brute-force integration over (b, b') equals the posterior mean of h smoothed by law(b'-b)."""
    s, X, y, x = 0.7, np.array([-1.0, 0.3, 1.1, 2.0]), np.array([0.2, 1.0, -0.4, 0.5]), np.linspace(-2, 2, 9)
    K = rbf(X, X) + 0.01 * np.eye(4)
    z, w = np.polynomial.hermite_e.hermegauss(40)
    w = w / w.sum()
    brute, mass = np.zeros_like(x), 0.0
    for zi, wi in zip(z, w):
        b = s * zi                                             # f|b,y : GP with inputs X+b; likelihood free of b
        Kb = rbf(X + b, X + b) + 0.01 * np.eye(4)
        like = np.exp(-0.5 * y @ np.linalg.solve(Kb, y)) / np.sqrt(np.linalg.det(Kb))
        for zj, wj in zip(z, w):
            bp = rho * b + np.sqrt(1 - rho**2) * s * zj
            brute += wi * wj * like * (rbf(x + bp, X + b) @ np.linalg.solve(Kb, y))
        mass += wi * like
    D = 2 * (1 - rho) * s**2                                   # RBF * Gaussian in closed form
    smooth = np.exp(-0.5 * (x[:, None] - X[None]) ** 2 / (1 + D)) / np.sqrt(1 + D) @ np.linalg.solve(K, y)
    np.testing.assert_allclose(brute / mass, smooth, atol=1e-6)


def test_offset_is_not_identifiable_without_a_map_and_is_with_one():
    X, b = np.linspace(-2, 2, 12), 0.8
    K = rbf(X, X, 0.5) * 0.04 + 1e-3 * np.eye(12)
    m0 = lambda t: np.exp(-0.5 * (t / 0.6) ** 2)
    grid = np.linspace(-2, 2, 81)
    y = m0(X + b) + np.linalg.cholesky(K) @ rng.standard_normal(12)
    q = lambda r: r @ np.linalg.solve(K, r)
    flat = np.array([q(y - 0.3) for _ in grid])
    informed = np.array([q(y - m0(X + t)) for t in grid])
    assert np.ptp(flat) == 0
    assert abs(grid[informed.argmin()] - b) < 0.2


def test_registration_information_is_bounded_by_the_rkhs_norm_of_the_gradient():
    """v'K^-1 v increases with the design and never exceeds |m0'|_H^2; here m0' = k(., 0) - k(., 1), norm known."""
    norm2 = 2 - 2 * np.exp(-0.5)
    vals = []
    for n in (3, 6, 12, 24, 48):
        X = np.linspace(-3, 4, n)
        v = rbf(X, np.array([0.0]))[:, 0] - rbf(X, np.array([1.0]))[:, 0]
        vals.append(v @ np.linalg.solve(rbf(X, X) + 1e-9 * np.eye(n), v))
    assert max(vals) <= norm2 + 1e-6 and vals[-1] > 0.999 * norm2


@pytest.mark.parametrize("d,s2,t2", [(1, 1.0, 2.0), (2, 1.0, 2.0), (2, 2.0, 1.0), (3, 1.0, 1.5)])
def test_total_variation_formula(d, s2, t2):
    """TV between isotropic Gaussians from the closed form used in Theorem 2 against Monte Carlo."""
    lo, hi = min(s2, t2), max(s2, t2)
    r2 = d * np.log(hi / lo) / (1 / lo - 1 / hi)
    tv = chi2.cdf(r2 / lo, d) - chi2.cdf(r2 / hi, d)
    z = rng.standard_normal((400000, d)) * np.sqrt(lo)
    q = (z**2).sum(1)
    ratio = (lo / hi) ** (d / 2) * np.exp(-0.5 * q * (1 / hi - 1 / lo))
    assert abs(np.maximum(1 - ratio, 0).mean() - tv) < 3e-3


def test_double_smoothing_of_perturbed_trials():
    """Averaging outcomes of jittered trials estimates f*N(s2); smoothing that again gives f*N(2 s2), not f*N(s2)."""
    f = lambda t: (np.abs(t) < 0.5).astype(float)
    s = 0.4
    x = np.array([0.0, 0.3])
    e = rng.standard_normal((400000, 2)) * s
    g_mc = np.array([f(xi + e[:, 0]).mean() for xi in x])
    twice = np.array([f(xi + e[:, 0] + e[:, 1]).mean() for xi in x])
    from scipy.stats import norm
    g = lambda v: norm.cdf((0.5 - x) / v) - norm.cdf((-0.5 - x) / v)
    np.testing.assert_allclose(g_mc, g(s), atol=4e-3)
    np.testing.assert_allclose(twice, g(np.sqrt(2) * s), atol=4e-3)


def test_quadratures_match_the_law():
    for nodes, w in (gauss_nodes(0.3), sigma_points(0.3)):
        assert abs(w.sum() - 1) < 1e-12
        np.testing.assert_allclose(w @ nodes, 0, atol=1e-12)
        np.testing.assert_allclose((nodes.T * w) @ nodes, 0.3 * np.eye(2), atol=1e-5)


def _direct(X, y, x, ell, nz, nodes, w, level):
    from axisforge_bo import ExactGP, StationaryKernel
    gp = ExactGP(StationaryKernel(ell, 1.0, "matern52"), nz + 1e-8).fit(X, y - level)
    return level + sum(wi * gp.predict(x + q)[0] for q, wi in zip(nodes, w))


def test_engine_target_matches_library_gp():
    g = Grid((0.03, 0.03), 0.006)
    L = Learner(g, Method("m", 1e-4))
    r = np.random.default_rng(1)
    for i in r.choice(len(g.X), 12, replace=False):
        L.tell(i, float(np.exp(-(g.X[i] ** 2).sum() / 2e-4)))
    L.fit()
    f = L.fits[0]
    want = _direct(g.X[L.idx], np.array(L.y), g.X, f[1], f[2], L.nodes, L.weights, f[5][0])
    np.testing.assert_allclose(L._target(f, 0), want, atol=1e-8)


def test_knowledge_gradient_matches_the_library():
    """The fast lattice version of the engine against axisforge_bo.discrete_knowledge_gradient on dense matrices."""
    from axisforge_bo import StationaryKernel
    from axisforge_bo.decisions import discrete_knowledge_gradient
    g, r = Grid((0.03, 0.03), 0.006), np.random.default_rng(8)
    L = Learner(g, Method("m", 1e-4))
    for i in r.choice(len(g.X), 12, replace=False):
        L.tell(i, float(np.exp(-(g.X[i] ** 2).sum() / 2e-4) + 0.1 * r.random()))
    L.fit()
    _, ell, nz, _, _, _, amp2, _ = L.fits[0]
    k, X, cand = StationaryKernel(ell, 1.0, "matern52"), g.X[L.idx], np.arange(0, len(g.X), 7)
    G = np.linalg.solve(k(X, X) + (nz + 1e-8) * np.eye(len(X)), k(X, g.X[cand]))
    smooth = lambda Z: sum(w * k(g.X + q, Z) for q, w in zip(L.nodes, L.weights))
    cov = amp2[0] * (smooth(g.X[cand]) - smooth(X) @ G)
    var = amp2[0] * (1 - (k(X, g.X[cand]) * G).sum(0) + nz)
    want = discrete_knowledge_gradient(-L._target(L.fits[0], 0), -cov, var, np.ones(len(cand)), quadrature_order=L.nf)
    np.testing.assert_allclose(L._kg(cand), want, atol=1e-8)
    assert want.max() > 1e-4


def test_registered_target_reduces_to_the_flat_one_when_the_map_is_constant():
    """With a constant map the offset posterior equals its prior and REBO+map must agree with REBO (Theorem 1)."""
    g = Grid((0.03, 0.03), 0.006)
    s2, r = 0.004**2, np.random.default_rng(2)
    obs = [(i, float(r.random())) for i in r.choice(len(g.X), 10, replace=False)]
    const = lambda p: np.full(len(p), 0.4)
    A = Learner(g, Method("a", 0.0, use_map=True, register=True, shift_var=s2, rho=0.0), prior=const)
    B = Learner(g, Method("b", 2 * s2, use_map=True), prior=const)
    for i, y in obs:
        A.tell(i, y), B.tell(i, y)
    A.fit(), B.fit()
    p = A.w.sum(0)
    p0 = np.exp(A.logp0) / np.exp(A.logp0).sum()
    np.testing.assert_allclose(p, p0, atol=1e-9)
    assert np.abs(A.value() - B.value()).max() < 0.01           # 9-point offset lattice against Gauss-Hermite


def test_posthoc_value_equals_the_engine_on_the_same_data():
    from relbo.posthoc import deployment_value
    g, r = Grid((0.03, 0.03), 0.006), np.random.default_rng(3)
    L = Learner(g, Method("m", 5e-5))
    for i in r.choice(len(g.X), 12, replace=False):
        L.tell(i, float(r.random()))
    L.fit()
    np.testing.assert_allclose(deployment_value(g.X[L.idx], L.y, g.X, L.nodes, L.weights), L.value(), atol=1e-7)


def _tv(s2, t2, d):
    lo, hi = min(s2, t2), max(s2, t2)
    r2 = d * np.log(hi / lo) / (1 / lo - 1 / hi)
    return chi2.cdf(r2 / lo, d) - chi2.cdf(r2 / hi, d), np.sqrt(r2)


@pytest.mark.parametrize("s2,t2", [(1.0, 2.0), (2.0, 1.0), (0.2, 1.0), (1.0, 0.2)])
def test_worst_case_construction_attains_total_variation(s2, t2):
    """Theorem 2 in d = 1 on a fine grid: ball + distant plateau. True law N(0, s2), assumed law N(0, t2)."""
    from scipy.ndimage import gaussian_filter1d
    tv, r = _tv(s2, t2, 1)
    h, x = 0.002, np.arange(-12, 40, 0.002)
    ball = (np.abs(x) < r).astype(float)
    wide = lambda f, v: gaussian_filter1d(f, np.sqrt(v) / h, mode="constant", truncate=7)
    top_assumed = wide(ball, t2).max()
    c = top_assumed + 1e-3 if t2 > s2 else top_assumed - 1e-3       # the plateau just wins (just loses) under the wrong law
    f = np.maximum(ball, c * ((x > 14) & (x < 36)))
    Vt, Va = wide(f, s2), wide(f, t2)
    regret = Vt.max() - Vt[Va.argmax()]
    assert tv - 4e-3 <= regret <= 2 * tv


def test_upper_bound_two_total_variations_on_random_functions():
    from scipy.ndimage import gaussian_filter1d
    r, h = np.random.default_rng(5), 0.02
    x = np.arange(-30, 30, h)
    for s2, t2 in [(1.0, 2.0), (2.0, 1.0), (0.3, 1.0)]:
        tv = _tv(s2, t2, 1)[0]
        for _ in range(60):
            f = np.zeros(len(x))
            for _ in range(r.integers(2, 7)):
                a, w = r.uniform(-20, 20), r.exponential(1.5)
                f = np.maximum(f, r.random() * (np.abs(x - a) < w))
            V = [gaussian_filter1d(f, np.sqrt(v) / h, mode="constant", truncate=7) for v in (s2, t2)]
            assert V[0].max() - V[0][V[1].argmax()] <= 2 * tv + 1e-9


def test_evidence_matches_the_dense_gaussian_with_student_t_marginal():
    """log evidence differences against scipy's multivariate t of the marginal model (level and amplitude integrated)."""
    from scipy.stats import multivariate_t
    from relbo.engine import NU0, evidence
    r = np.random.default_rng(4)
    X, y = np.sort(r.random(8)) * 4, r.random(8)
    def pair(ell, nz, a0):
        K0 = rbf(X, X, ell)
        dense = multivariate_t(np.zeros(8), a0**2 * (K0 + (nz + 1e-8) * np.eye(8) + 1), df=NU0).logpdf(y)
        return evidence(K0, nz, y[None], a0)[0][0], dense
    a, b = pair(1.0, 0.1, 0.3), pair(0.5, 1.0, 0.6)
    assert abs((a[0] - b[0]) - (a[1] - b[1])) < 1e-9


@pytest.mark.parametrize("rho", [0.0, 0.4, 1.0])
def test_floor_of_a_rule_that_moves_with_the_session(rho):
    """A rule that knows h = f(.+b) and is equivariant deploys x_f - b: its mean value is f averaged over N(0, 2(1-rho) s^2)."""
    rng, s, n = np.random.default_rng(3), 0.7, 400_000
    c, w, a = rng.uniform(-3, 3, 6), rng.uniform(0.3, 1.0, 6), rng.uniform(0.2, 1.0, 6)

    def smooth(x, var):                                               # sum of Gaussians averaged over N(0, var), closed form
        v = w ** 2 + var
        return (a * w / np.sqrt(v) * np.exp(-(np.asarray(x)[..., None] - c) ** 2 / (2 * v))).sum(-1)

    grid = np.linspace(-6, 6, 4001)
    b = s * rng.standard_normal(n)
    b2 = rho * b + np.sqrt(1 - rho ** 2) * s * rng.standard_normal(n)
    floor = smooth(grid, 2 * (1 - rho) * s ** 2).max()
    informed = smooth(grid, (1 - rho ** 2) * s ** 2).max()
    for x_f in (grid[smooth(grid, 2 * (1 - rho) * s ** 2).argmax()], grid[smooth(grid, 0.0).argmax()], 0.5):
        value = smooth(x_f - b + b2, 0.0)
        assert abs(value.mean() - smooth(x_f, 2 * (1 - rho) * s ** 2)) < 5 * value.std() / np.sqrt(n) + 1e-9
        assert value.mean() <= floor + 5 * value.std() / np.sqrt(n) + 1e-9
    assert floor <= informed + 1e-9
