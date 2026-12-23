"""Affordance maps. Development objects: leave-one-object-out. Confirmation objects: trained on development only.

Usage: build_maps.py heights SHARD N | build_maps.py loo SHARD N | build_maps.py confirm
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from objects import ALL, CONFIRM, DEV  # noqa: E402
from relbo.affordance import features, fit_ensemble, height_map, predict  # noqa: E402

BANKS, CACHE, MAPS = ROOT / "data/banks", ROOT / "data/cache", ROOT / "data/maps"
MIN_SHARE = 0.02                                 # objects with less graspable workspace are excluded by rule


def bank(name):
    return np.load(BANKS / f"{name}.npz")


def usable(name):
    z = bank(name)
    m = (abs(z["u"])[:, None] <= z["half"][0]) & (abs(z["v"])[None] <= z["half"][1])
    return (z["F"][m] > 0).mean() >= MIN_SHARE and z["F"][m].max() >= 0.5


def feats(name):
    z, H = bank(name), np.load(CACHE / f"{name}.height.npy")
    return features(H, z["u"], z["v"], np.random.default_rng([ALL.index(name), 3])), z["F"].ravel().astype(float)


def save(name, models):
    F, y = feats(name)
    mu, sd = predict(models, F)
    shape = bank(name)["F"].shape
    np.savez_compressed(MAPS / f"{name}.npz", mean=mu.reshape(shape).astype(np.float32), sd=sd.reshape(shape).astype(np.float32))
    return {"rmse": float(np.sqrt(np.mean((mu - y) ** 2))), "mean_sd": float(sd.mean()),
            "corr": float(np.corrcoef(mu, y)[0, 1])}


if __name__ == "__main__":
    MAPS.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[1]
    if mode == "heights":
        from relbo.graspsim import canonical, fetch
        for name in ALL[int(sys.argv[2])::int(sys.argv[3])]:
            z = bank(name)
            np.save(CACHE / f"{name}.height.npy", height_map(canonical(fetch(name, CACHE)), z["u"], z["v"]))
    elif mode == "loo":
        good = [o for o in DEV if usable(o)]
        print("usable", good) if sys.argv[2] == "0" else None
        for name in good[int(sys.argv[2])::int(sys.argv[3])]:
            res = save(name, fit_ensemble([feats(o) for o in good if o != name], range(5)))
            print(json.dumps({"object": name, **res}), flush=True)
    elif mode == "confirm":
        models = fit_ensemble([feats(o) for o in DEV if usable(o)], range(5))
        for name in CONFIRM:
            if usable(name):                     # accuracy on confirmation objects is computed later, by analyse.py
                save(name, models)
        print("done")
