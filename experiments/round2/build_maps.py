"""Maps, their expected error and the prior of the learner, from training objects only.

Training: the usable objects of the training role plus the usable YCB objects of round 1, whose confirmation is already spent.

build_maps.py nets WORK SHARD N     networks: five cross-validation folds and the final ensemble (30 fits)
build_maps.py prior WORK            error model and hyper-prior, from out-of-fold maps; writes data/round2/prior.json
build_maps.py predict WORK ROLE     maps of the development or confirmation objects
"""
import json
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "experiments")]
from objects import ALL as YCB  # noqa: E402
from relbo.affordance import features, fit_ensemble, predict  # noqa: E402
from relbo2.error_model import CELLS, apply_error_model, em, fit_error_model, log_evidence, node_features  # noqa: E402

DATA, FOLDS, MEMBERS = ROOT / "data/round2", 5, 5
SPLIT = json.loads((DATA / "split.json").read_text())


def bank(name):
    if name in YCB:
        z = dict(np.load(ROOT / f"data/banks/{name}.npz"))
        z["height"] = np.load(ROOT / f"data/cache/{name}.height.npy")
        return z
    return dict(np.load(DATA / f"banks/{name}.npz"))


def usable(z):
    """The rule of round 1: at least 2% of the workspace holds the object, and the best score is at least 0.5."""
    m = (abs(z["u"])[:, None] <= z["half"][0]) & (abs(z["v"])[None] <= z["half"][1])
    return bool((z["F"][m] > 0).mean() >= 0.02 and z["F"][m].max() >= 0.5)


def names(role):
    pool = SPLIT[role] + (list(YCB) if role == "train" else [])
    return [n for n in pool if (n in YCB or (DATA / f"banks/{n}.npz").exists()) and usable(bank(n))]


def window(name, z):
    return features(z["height"].astype(float), z["u"], z["v"], np.random.default_rng([zlib.crc32(name.encode()), 3]))


def fold_of(train):
    order = np.random.default_rng(7).permutation(len(train))
    return dict(zip(np.array(train)[order], np.arange(len(train)) % FOLDS))


if __name__ == "__main__":
    mode, work = sys.argv[1], Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    if mode == "nets":
        train, k, n = names("train"), int(sys.argv[3]), int(sys.argv[4])
        fold = fold_of(train)
        data = {t: (window(t, z), z["F"].ravel().astype(float)) for t in train for z in [bank(t)]}
        for job in [(f, s) for s in range(MEMBERS) for f in range(-1, FOLDS)][k::n]:             # fold -1: all the training objects
            dst = work / f"net.{job[0]}.{job[1]}.pkl"
            if not dst.exists():
                dst.write_bytes(pickle.dumps(fit_ensemble([data[t] for t in train if fold[t] != job[0]], [job[1]])[0]))
                print(job, flush=True)
    nets = lambda f: [pickle.loads((work / f"net.{f}.{s}.pkl").read_bytes()) for s in range(MEMBERS)]
    if mode == "prior":
        train = names("train")
        fold, obj = fold_of(train), {}
        for f in range(FOLDS):
            ens = nets(f)
            for t in [t for t in train if fold[t] == f]:
                z = bank(t)
                mu, sd = (a.reshape(z["F"].shape) for a in predict(ens, window(t, z)))
                obj[t] = (node_features(mu, sd, z["height"]), z["F"].ravel().astype(float), z)
        (work / "error.pkl").write_bytes(pickle.dumps(fit_error_model([obj[t][:2] for t in train])))
        LE, corr = [], []
        for f in range(FOLDS):                                                                   # the second stage is cross-validated too
            em2 = fit_error_model([obj[t][:2] for t in train if fold[t] != f])
            for t in [t for t in train if fold[t] == f]:
                X, F, z = obj[t]
                m, s = (a.ravel() for a in apply_error_model(em2, X, z["F"].shape))
                corr.append(np.corrcoef(m, F)[0, 1])
                U, V = np.meshgrid(z["u"], z["v"], indexing="ij")
                P = np.stack([U.ravel(), V.ravel()], -1)
                inside = np.flatnonzero((abs(P) <= z["half"] + 0.012).all(1))
                for d in range(6):
                    r = np.random.default_rng([zlib.crc32(t.encode()), d])
                    p = m[inside] + 0.02
                    i = np.unique(np.r_[r.choice(inside, 8), r.choice(inside, 18, replace=False, p=p / p.sum())])
                    LE.append(log_evidence(m[i], np.maximum(s[i], 1e-3), F[i], np.linalg.norm(P[i][:, None] - P[i][None], axis=-1)))
        w = em(np.array(LE))
        keep = np.argsort(-w)[:8]
        hyper = [[list(CELLS[k]), float(w[k] / w[keep].sum())] for k in keep]
        (DATA / "prior.json").write_text(json.dumps({"train": train, "hyper": hyper, "kept_weight": float(w[keep].sum()),
                                                     "median_map_correlation": float(np.median(corr))}, indent=1) + "\n")
        print(len(train), "training objects; correlation", np.round(np.quantile(corr, [0, .25, .5, .75, 1]), 2), "kept", round(w[keep].sum(), 2))
        [print(h) for h in hyper]
    if mode == "predict":
        ens, err = nets(-1), pickle.loads((work / "error.pkl").read_bytes())
        (DATA / "maps").mkdir(exist_ok=True)
        for t in names(sys.argv[3]):
            z = bank(t)
            mu, sd = (a.reshape(z["F"].shape) for a in predict(ens, window(t, z)))
            m, s = apply_error_model(err, node_features(mu, sd, z["height"]), z["F"].shape)
            np.savez_compressed(DATA / f"maps/{t}.npz", mean=m.astype(np.float32), error=s.astype(np.float32), raw=mu.astype(np.float32))
        print(len(names(sys.argv[3])), "maps")
