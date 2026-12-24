"""Round 2: one shard of a study; one JSON line per (study, object, scenario, sigma, seed). Finished cells are skipped.

study.py OUT SHARD N_SHARDS --study S --role dev|confirm --scenarios fresh,same --sigmas 0.01 --seeds 0:10 --methods map,centre,OF-BO,UBO
         [--bayesopt] [--assume-sigma FACTOR] [--promise] [--maps DIR]     (role train: DIR holds the out-of-fold maps)
"""
import argparse
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "experiments")]
from relbo.scenarios import _GRIDS, Bank, Episode, grid_for  # noqa: E402
from relbo.scenarios import run as run1  # noqa: E402
from relbo2.model import Config, Prior  # noqa: E402
from relbo2.run import run as run2  # noqa: E402

DATA = ROOT / "data/round2"
SPEC = json.loads((DATA / "prior.json").read_text())
PRIOR = Prior([(tuple(c), w) for c, w in SPEC["hyper"]])
CONFIG = Config(temper=SPEC["temper"], **SPEC.get("config", {}))
ROUND1 = ("BO", "UBO", "KG-UBO", "REBO", "UBO+map", "KG-UBO+map", "REBO+map")


def variant(name, m, s):
    """The method and its ablations: (map tables, error tables, prior, configuration)."""
    if name == "OF-BO":
        return m, s, PRIOR, CONFIG
    if name == "OF-BO-noreg":                                          # does not infer the offset of the session
        return m, s, PRIOR, replace(CONFIG, register=False)
    if name == "OF-BO-flat":                                           # knows how large the error of the maps is, not where
        return m, np.stack([np.full_like(e, np.sqrt((e ** 2).mean())) for e in s]), PRIOR, CONFIG
    if name == "OF-BO-trust":                                          # never doubts the network
        h = [(c, w) for c, w in PRIOR.hyper if c[0] == 0]
        return m, s, Prior([(c, w / sum(w for _, w in h)) for c, w in h]), CONFIG
    kw = dict(p.split("=") for p in name.split("@")[1].split("&"))     # OF-BO@temper=0.5&keep=100 (development only)
    return m, s, PRIOR, replace(CONFIG, **{k: type(getattr(CONFIG, k))(float(v)) for k, v in kw.items()})


WEIGHT = [sum(w for c, w in PRIOR.hyper if c[0] == e) for e in (0, 1)]


def reference(b, m, raw, scen, sigma, seed, which):
    """No trials. map: maximum of the averaged prior mean of the method; network: of the affordance network alone; centre of the object."""
    X, V = grid_for(b).X, Episode(b, scen, sigma, seed).deploy(grid_for(b).X)
    if which == "centre":
        i = (X ** 2).sum(1).argmin()
    else:
        table = np.tensordot(WEIGHT, m, 1) if which == "map" else raw
        i = b.interp(gaussian_filter(table, sigma / b.step, mode="constant"), X).argmax()
    return float(1 - V[i] / V.max())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out"), p.add_argument("shard", type=int), p.add_argument("n", type=int)
    for a in ("study", "role", "scenarios", "sigmas", "seeds", "methods"):
        p.add_argument("--" + a, required=True)
    p.add_argument("--budget", type=int, default=30), p.add_argument("--bayesopt", action="store_true")
    p.add_argument("--assume-sigma", type=float, default=1.0), p.add_argument("--promise", action="store_true"), p.add_argument("--maps", type=Path, default=DATA / "maps")
    a = p.parse_args()
    names = [n for n in json.loads((DATA / "split.json").read_text())[a.role] if (a.maps / f"{n}.npz").exists()]
    lo, hi = map(int, a.seeds.split(":"))
    cells = [c for i, c in enumerate(itertools.product(names, map(float, a.sigmas.split(",")), a.scenarios.split(","), range(lo, hi)))]
    cells = [c for i, c in enumerate(cells) if names.index(c[0]) % a.n == a.shard]                      # one object, one process (caches)
    out = Path(f"{a.out}.{a.shard}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {tuple(json.loads(x)["cell"]) for x in out.read_text().splitlines()} if out.exists() else set()
    last = None
    with out.open("a") as fh:
        for name, sigma, sc, seed in cells:
            if (a.study, name, sc, sigma, seed) in done:
                continue
            if last != name:
                _GRIDS.clear()                                          # kernel tables of the previous object
                b, z, last = Bank(DATA / f"banks/{name}.npz"), np.load(a.maps / f"{name}.npz"), name
                m, s, raw = (z[q].astype(float) for q in ("mean", "error", "raw"))
                s, pooled = np.sqrt(s ** 2 + SPEC["floor"] ** 2), np.tensordot(WEIGHT, m, 1)
                var = {}
            promised, scen, r = None, float(sc) if sc.replace(".", "").isdigit() else sc, {}
            sm = gaussian_filter(pooled, sigma / b.step, mode="constant")
            for q in a.methods.split(","):
                if q in ("map", "network", "centre"):
                    x = reference(b, m, raw, scen, sigma, seed, q)
                    r[q] = {"0": x, str(a.budget): x}                   # the decision does not change: there are no trials
                elif q in ROUND1:
                    r[q] = run1(b, scen, sigma, q, seed, budget=a.budget, n0=5, prior=lambda x: b.interp(pooled, x),
                                smoothed_prior=lambda x: b.interp(sm, x), map_sd=0.25)
                else:
                    mm, e, pr, cfg = var.setdefault(q, variant(q, m, s))
                    trace = [] if q == "OF-BO" and a.promise else None
                    r[q] = run2(b, mm, e, scen, sigma, seed, pr, cfg, budget=a.budget, believed=a.assume_sigma * sigma, trace=trace)
                    promised = trace or promised
            row = {"cell": [a.study, name, sc, sigma, seed], "regret": r, **({"promise": promised} if promised else {})}
            if a.bayesopt:
                from bayesopt_bridge import optimise
                ep = Episode(b, scen, sigma, seed)
                x = optimise(ep.trial, b.half, a.budget, 5, seed, surrogate="sGaussianProcess")[2]
                r["BayesOpt"] = {str(a.budget): float(1 - ep.deploy(x[None])[0] / ep.deploy(grid_for(b).X).max())}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
