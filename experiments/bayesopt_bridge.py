"""Calls the original BayesOpt library (R. Martinez-Cantin, AGPL-3.0) through its C interface.

The library is not part of this repository. Build it as described in docs/REPRODUCIR.md and set BAYESOPT_LIB.
"""
import ctypes as C
import os

import numpy as np

SZ, D, S = C.c_size_t, C.c_double, C.c_char_p


class Kernel(C.Structure):
    _fields_ = [("name", S), ("hp_mean", D * 128), ("hp_std", D * 128), ("n_hp", SZ)]


class Mean(C.Structure):
    _fields_ = [("name", S), ("coef_mean", D * 128), ("coef_std", D * 128), ("n_coef", SZ)]


class Params(C.Structure):
    _fields_ = [("n_iterations", SZ), ("n_inner_iterations", SZ), ("n_init_samples", SZ), ("n_iter_relearn", SZ),
                ("init_method", SZ), ("random_seed", C.c_int), ("verbose_level", C.c_int), ("log_filename", S),
                ("load_save_flag", SZ), ("load_filename", S), ("save_filename", S), ("surr_name", S), ("sigma_s", D),
                ("noise", D), ("alpha", D), ("beta", D), ("sc_type", C.c_int), ("l_type", C.c_int), ("l_all", C.c_int),
                ("epsilon", D), ("force_jump", SZ), ("kernel", Kernel), ("mean", Mean), ("crit_name", S),
                ("crit_params", D * 128), ("n_crit_params", SZ)]


FUNC = C.CFUNCTYPE(D, C.c_uint, C.POINTER(D), C.POINTER(D), C.c_void_p)
_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = C.CDLL(os.environ["BAYESOPT_LIB"])
        _lib.initialize_parameters_to_default.restype = Params
        for f in ("set_kernel", "set_criteria", "set_surrogate", "set_learning", "set_score"):
            getattr(_lib, f).argtypes = [C.POINTER(Params), S]
        _lib.bayes_optimization.argtypes = [C.c_int, FUNC, C.c_void_p, C.POINTER(D), C.POINTER(D), C.POINTER(D),
                                            C.POINTER(D), Params]
    return _lib


def optimise(trial, half, budget, n0, seed, **kw):
    """`_optimise`, restarted with another random seed when the library reports an NLopt failure (at most 40 times).

    The trials of a failed run are not charged to the rival.
    """
    for k in range(40):
        try:
            return _optimise(trial, half, budget, n0, seed + 100003 * k, **kw)
        except RuntimeError as e:
            last = e
    raise last


def _optimise(trial, half, budget, n0, seed, surrogate="sGaussianProcess", learning="L_EMPIRICAL", noise=1e-2):
    """Maximise trial(x) over the box |x_j| <= half_j. Returns commands, outcomes and the library's own answer.

    Matern 5/2 kernel, expected improvement, kernel parameters relearned at every iteration. The continuous interface is
    used: in the discrete one of the public version the next point is chosen with max_element over the NEGATIVE expected
    improvement (src/bayesoptdisc.cpp), and it keeps repeating queries.
    """
    L, half = lib(), np.asarray(half, float)
    d = len(half)
    p = L.initialize_parameters_to_default()
    p.n_iterations, p.n_init_samples, p.n_iter_relearn = budget - n0, n0, 1
    p.random_seed, p.verbose_level, p.noise = seed, -1, noise
    for f, v in (("set_criteria", "cEI"), ("set_kernel", "kMaternARD5"), ("set_learning", learning),
                 ("set_surrogate", surrogate)):
        getattr(L, f)(C.byref(p), v.encode())
    xs, ys, err = [], [], []

    def cb(n, x, grad, data):
        try:
            q = (2 * np.ctypeslib.as_array(x, (n,)).copy() - 1) * half
            y = float(trial(q))
            xs.append(q), ys.append(y)
            return -y
        except Exception as e:  # noqa: BLE001 - exceptions cannot cross the C boundary
            err.append(e)
            return 0.0

    xo, fo = (D * d)(), D()
    code = L.bayes_optimization(d, FUNC(cb), None, (D * d)(*[0.0] * d), (D * d)(*[1.0] * d), xo, C.byref(fo), p)
    if err:
        raise err[0]
    if code:
        raise RuntimeError(f"BayesOpt returned {code}")
    return np.array(xs)[:budget], np.array(ys)[:budget], (2 * np.array(xo) - 1) * half
