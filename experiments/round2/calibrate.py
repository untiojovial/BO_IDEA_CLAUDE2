"""Prior of the learner and how much it may trust it, from out-of-fold maps of the training objects (after build_maps.py errors).

calibrate.py score WORK FLOOR    one candidate for the least error a map can have
calibrate.py choose WORK         writes data/round2/prior.json

For every FLOOR: the cells are weighted by EM on half of the objects and judged on the other half by the log probability that the
learner gives to the true offset of simulated sessions (within 6 mm), relative to what it knew before the trials. The floor and the
temper of the likelihood with the highest mean are kept. No optimisation run is involved.
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "src"), str(ROOT)]
import build_maps as B  # noqa: E402
from relbo.scenarios import Bank, grid_for  # noqa: E402
from relbo2.error_model import CELLS, em, episode, log_evidence  # noqa: E402
from relbo2.model import Config, ObjectFrameLearner, Prior  # noqa: E402

FLOORS, TEMPERS, SIGMA, KEEP = (0.04, 0.08, 0.12, 0.16), (1.0, 0.7, 0.5, 0.35, 0.25, 0.15), 0.010, 12


def prior_of(w):
    k = np.argsort(-w)[:KEEP]
    return [(CELLS[i], float(w[i] / w[k].sum())) for i in k]


def evidence(z, m, s, name, repeats=4):
    U, V = np.meshgrid(z["u"], z["v"], indexing="ij")
    inside = np.flatnonzero(((abs(U) <= z["half"][0] + 0.012) & (abs(V) <= z["half"][1] + 0.012)).ravel())
    F, step = z["F"].astype(float), z["u"][1] - z["u"][0]
    return np.array([log_evidence(*episode(F, m, s, inside, step, np.random.default_rng([zlib.crc32(name.encode()), d]))) for d in range(repeats)])


def information(path, m, s, prior, name, sessions=3, trials=(8, 20)):
    """(tempers,) mean gain, in nats, of the probability of the true offset."""
    b, r, out = Bank(path), np.random.default_rng([zlib.crc32(name.encode()), 9]), np.zeros(len(TEMPERS))
    X, F = grid_for(b).X, b.F
    p = b.interp(np.tensordot([0.8, 0.2], m, 1), X) + 0.05
    for _ in range(sessions):
        off = r.normal(size=2) * SIGMA
        L = ObjectFrameLearner((b.u, b.v), X, m, s, "fresh", SIGMA, prior, Config(), r)
        order = r.choice(len(X), max(trials), replace=False, p=p / p.sum())
        d2 = ((L.B * L.h - off) ** 2).sum(1)
        near = d2 <= max(0.006 ** 2, d2.min() + 1e-12)
        for t, i in enumerate(order, 1):
            L.tell(i, b.interp(F, (X[i] + off)[None])[0])
            if t in trials:
                L.fit()
                for k, temper in enumerate(TEMPERS):
                    lw = logsumexp(temper * L.lm + L.lc0[:, None] + L.lb0[None], axis=0)
                    out[k] += (logsumexp(lw[near]) - logsumexp(lw) - logsumexp(L.lb0[near])) / sessions / len(trials)
    return out


if __name__ == "__main__":
    mode, work = sys.argv[1], Path(sys.argv[2])
    if mode == "score":
        floor, info, LE = float(sys.argv[3]), {}, {}
        names = sorted(p.stem for p in (work / "oof").glob("*.npz"))
        half, tab = {n: k % 2 for k, n in enumerate(names)}, {}
        for n in names:
            z = np.load(work / f"oof/{n}.npz")
            tab[n] = z["mean"].astype(float), np.sqrt(z["error"].astype(float) ** 2 + floor ** 2)
            LE[n] = evidence(B.bank(n), *tab[n], n)
        for f in (0, 1):
            prior = Prior(prior_of(em(np.vstack([LE[n] for n in names if half[n] != f]))))
            for n in [n for n in names if half[n] == f]:
                info[n] = information(ROOT / f"data/banks/{n}.npz" if n in B.YCB else B.DATA / f"banks/{n}.npz", *tab[n], prior, n).tolist()
        hyper = prior_of(em(np.vstack([LE[n] for n in names])))
        (work / f"calib.{floor}.json").write_text(json.dumps({"floor": floor, "hyper": hyper, "info": info}))
    else:
        runs = [json.loads(p.read_text()) for p in sorted(work.glob("calib.*.json"))]
        S = np.array([[*np.mean(list(r["info"].values()), 0)] for r in runs])                     # (floors, tempers)
        i, k = np.unravel_index(S.argmax(), S.shape)
        spec = {"train": sorted(runs[i]["info"]), "floor": runs[i]["floor"], "temper": TEMPERS[k], "hyper": runs[i]["hyper"],
                "information_nats": {str(r["floor"]): dict(zip(map(str, TEMPERS), q.round(3).tolist())) for r, q in zip(runs, S)}}
        (B.DATA / "prior.json").write_text(json.dumps(spec, indent=1) + "\n")
        print(json.dumps({q: spec[q] for q in ("floor", "temper", "information_nats")}, indent=1))
        [print(c, round(w, 3)) for c, w in spec["hyper"]]
