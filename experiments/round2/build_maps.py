"""Maps, their expected error and the prior of the learner, from training objects only.

Training: the usable objects of the training role plus the usable YCB objects of round 1, whose confirmation is already spent.

build_maps.py nets WORK SHARD N     networks: five cross-validation folds and the final ensemble (30 fits)
build_maps.py errors WORK           error models, from out-of-fold maps, and cross-validated tables for calibrate.py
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
from relbo2.error_model import apply_error_model, fit_error_model, node_features, shape_features  # noqa: E402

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
    def inputs(t, ens):
        """Features of both experts (0: network and shape, 1: shape only), true scores and bank of an object."""
        z = bank(t)
        mu, sd = (q.reshape(z["F"].shape) for q in predict(ens, window(t, z)))
        shape = shape_features(z["height"], z["u"], z["v"], z["half"])
        return (node_features(mu, sd, shape), shape), z["F"].ravel().astype(float), z, mu

    def tables(models, X, shape):
        return (np.stack(q) for q in zip(*(apply_error_model(models[e], X[e], shape) for e in (0, 1))))

    if mode == "errors":
        train = names("train")
        fold = fold_of(train)
        obj = {t: inputs(t, ens) for f in range(FOLDS) for ens in [nets(f)] for t in train if fold[t] == f}
        fit = lambda ts: [fit_error_model([(obj[t][0][e], obj[t][1]) for t in ts]) for e in (0, 1)]
        (work / "error.pkl").write_bytes(pickle.dumps(fit(train)))
        quality = []
        (work / "oof").mkdir(exist_ok=True)
        for f in range(FOLDS):                                                                   # the second stage is cross-validated too
            models = fit([t for t in train if fold[t] != f])
            for t in [t for t in train if fold[t] == f]:
                X, y, z, mu = obj[t]
                m, s = tables(models, X, z["F"].shape)
                np.savez_compressed(work / f"oof/{t}.npz", mean=m.astype(np.float32), error=s.astype(np.float32), raw=mu.astype(np.float32))
                quality.append([np.corrcoef(q.ravel(), y)[0, 1] for q in (mu, m[0], m[1])])
        q = np.quantile(quality, [0.1, 0.25, 0.5, 0.75, 0.9], axis=0).T
        print(len(train), "training objects; correlation with the truth, quantiles 10-90%: network, expert 0, expert 1\n", q.round(2))
    if mode == "predict":
        ens, err = nets(-1), pickle.loads((work / "error.pkl").read_bytes())
        (DATA / "maps").mkdir(exist_ok=True)
        for t in names(sys.argv[3]):
            X, _, z, mu = inputs(t, ens)
            m, s = tables(err, X, z["F"].shape)
            np.savez_compressed(DATA / f"maps/{t}.npz", mean=m.astype(np.float32), error=s.astype(np.float32), raw=mu.astype(np.float32))
        print(len(names(sys.argv[3])), "maps")
