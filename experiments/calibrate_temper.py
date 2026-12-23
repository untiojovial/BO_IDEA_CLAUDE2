"""Choose the exponent alpha of the offset posterior on DEVELOPMENT objects, with the log score of the true offset.

calibrate_temper.py SHARD N   write data/cache/temper.SHARD.npz
calibrate_temper.py summary   docs/desarrollo/alpha.json: gain of log score over the prior and rms error of the offset
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "experiments")]
from objects import DEV  # noqa: E402
from relbo.engine import AMP0, LENGTHS, LEVEL0, NOISES, TRUST, Learner, evidence  # noqa: E402
from relbo.scenarios import Bank, Episode, grid_for, methods  # noqa: E402

ALPHA, BUDGETS, MAP_SD = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0], (5, 10, 20, 30), 0.25


def loglik(L, g, B, bank, mean):
    """log p(y | offset) for every offset in B, hyper-parameters averaged over the grid of the engine."""
    idx, y, out = np.array(L.idx), np.array(L.y), []
    MX = np.stack([bank.interp(mean, g.X[idx] + q) for q in B])
    for ell in LENGTHS:
        K0 = g.cov(g.table(ell, np.zeros((1, 2)), np.ones(1), "k"), idx, idx)
        for nz in NOISES:
            for tr in TRUST:
                out.append(evidence(K0, nz, y[None] - tr * MX - (1 - tr) * LEVEL0, tr * MAP_SD + (1 - tr) * AMP0)[0])
    return logsumexp(np.stack(out), axis=0)


def shard(k, n):
    names = [o for o in DEV if (ROOT / f"data/maps/{o}.npz").exists()]
    rows, lik, lat = [], [], np.stack(np.meshgrid(*[np.linspace(-2.4, 2.4, 17)] * 2, indexing="ij"), -1).reshape(-1, 2)
    for o, sig, s in [(o, sig, s) for s in range(100, 106) for sig in (0.005, 0.01) for o in names][k::n]:
        bank, mean = Bank(ROOT / f"data/banks/{o}.npz"), np.load(ROOT / f"data/maps/{o}.npz")["mean"].astype(float)
        g, ep = grid_for(bank), Episode(bank, "fresh", sig, s)
        L = Learner(g, methods("fresh", sig)["REBO+map-noreg"], prior=lambda q: bank.interp(mean, q), rng=np.random.default_rng([s, 23]), map_sd=MAP_SD)
        for i in np.random.default_rng([s, 37]).choice(len(g.X), 5, replace=False):
            L.tell(i, ep.trial(g.X[i]))
        for t in range(5, 31):
            if t in BUDGETS:
                rows.append((sig, t, *ep.b)), lik.append(loglik(L, g, np.vstack([ep.b[None], lat * sig]), bank, mean))
            if t < 30:
                i = L.ask()
                L.tell(i, ep.trial(g.X[i]))
    np.savez(ROOT / f"data/cache/temper.{k}.npz", rows=rows, lik=lik, lat=lat)


def summary():
    Z = [np.load(p) for p in sorted((ROOT / "data/cache").glob("temper.*.npz"))]
    rows, lik, lat = np.vstack([z["rows"] for z in Z]), np.vstack([z["lik"] for z in Z]), Z[0]["lat"]
    lp, out = -0.5 * (lat**2).sum(1), {"alpha": ALPHA, "posteriors": len(rows)}
    score, err = np.empty((len(rows), len(ALPHA))), np.empty((len(rows), len(ALPHA)))
    for a, al in enumerate(ALPHA):
        q = lp + al * lik[:, 1:]
        score[:, a] = al * lik[:, 0] - logsumexp(q, axis=1) + logsumexp(lp)
        mean = np.exp(q - logsumexp(q, axis=1)[:, None]) @ lat * rows[:, :1]
        err[:, a] = ((mean - rows[:, 2:]) ** 2).mean(1)
    for sig in (0.005, 0.01):
        for t in BUDGETS:
            m = (rows[:, 0] == sig) & (rows[:, 1] == t)
            out[f"{1000*sig:g}mm, {t} trials"] = {"log_score_gain": score[m].mean(0).round(3).tolist(), "rms_mm": (1000 * np.sqrt(err[m].mean(0))).round(2).tolist()}
    out["mean_log_score_gain"] = score.mean(0).round(3).tolist()
    (ROOT / "docs/desarrollo/alpha.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else shard(int(sys.argv[1]), int(sys.argv[2]))
