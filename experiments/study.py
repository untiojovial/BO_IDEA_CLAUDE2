"""Run one shard of a study; one JSON line per (study, object, scenario, sigma, seed). Finished cells are skipped.

study.py OUT SHARD N_SHARDS --study main --objects dev|confirm|a,b --scenarios fresh,same --sigmas 0.007 --seeds 0:10
         --methods BO,UBO,REBO [--bayesopt] [--assume SIGMA_FACTOR:RHO]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "experiments")]
from objects import CONFIRM, DEV  # noqa: E402
from relbo.engine import gauss_nodes, sigma_points  # noqa: E402
from relbo.posthoc import deployment_value  # noqa: E402
from relbo.scenarios import Bank, Episode, grid_for, methods, relative_variance, run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("out"), p.add_argument("shard", type=int), p.add_argument("n", type=int)
for a in ("study", "objects", "scenarios", "sigmas", "seeds", "methods"):
    p.add_argument("--" + a, required=True)
p.add_argument("--budget", type=int, default=30), p.add_argument("--map-sd", type=float, default=0.25)
p.add_argument("--bayesopt", action="store_true"), p.add_argument("--assume")
a = p.parse_args()
N0 = 5


RIVALS = {"BayesOpt": "sGaussianProcess", "BayesOpt-ML": "sGaussianProcessML"}


def with_bayesopt(bank, scen, sigma, seed):
    """The original library explores, in two configurations; then three recommenders use exactly the same trials."""
    from bayesopt_bridge import optimise

    g, s2, out, hits = grid_for(bank), sigma**2, {}, {}
    for label, surrogate in RIVALS.items():
        ep = Episode(bank, scen, sigma, seed)
        V = ep.deploy(g.X)
        top = V.max()
        try:
            X, y, x = optimise(ep.trial, bank.half, a.budget, N0, seed, surrogate=surrogate)
        except RuntimeError:                                          # 40 numerical failures: the other configuration answers
            hits[label] = "failed"
            out.update({k.replace("BayesOpt", label): v for k, v in list(out.items()) if k.split(">")[0] == "BayesOpt"})
            if label not in out:
                raise
            continue
        out[label] = {a.budget: float((top - ep.deploy(x[None])[0]) / top)}
        hits[label] = int((y[:N0] > 0).sum())
        for name, rule in (("nominal", gauss_nodes(0.0)), ("UBO", sigma_points(s2)), ("RE", gauss_nodes(relative_variance(scen, s2)))):
            i = int(np.argmax(deployment_value(X, y, g.X, *rule)))
            out[f"{label}>{name}"] = {a.budget: float((top - V[i]) / top)}
    return out, hits


def main():
    lo, hi = map(int, a.seeds.split(":"))
    names = {"dev": DEV, "confirm": CONFIRM}.get(a.objects) or a.objects.split(",")
    names = [o for o in names if (ROOT / f"data/maps/{o}.npz").exists()]          # maps exist only for usable objects
    cells = list(itertools.product(range(lo, hi), a.scenarios.split(","), map(float, a.sigmas.split(",")), names))
    cells = [c for i, c in enumerate(cells) if i % a.n == a.shard]
    out = Path(f"{a.out}.{a.shard}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {tuple(json.loads(x)["cell"]) for x in out.read_text().splitlines()} if out.exists() else set()
    banks = {}
    with out.open("a") as fh:
        for seed, sc, sigma, name in cells:
            if (a.study, name, sc, sigma, seed) in done:
                continue
            if name not in banks:
                banks[name] = (Bank(ROOT / f"data/banks/{name}.npz"), np.load(ROOT / f"data/maps/{name}.npz")["mean"].astype(float))
            b, mean = banks[name]
            sm = gaussian_filter(mean, sigma / b.step, mode="constant")
            scen = float(sc) if sc.replace(".", "").isdigit() else sc
            assumed = None
            if a.assume:                                                          # the method believes another error law
                f, rho = a.assume.split(":")
                assumed = methods(float(rho) if rho else scen, sigma * float(f))
            r = {m: run(b, scen, sigma, m, seed, budget=a.budget, n0=N0, prior=lambda q: b.interp(mean, q),
                        smoothed_prior=lambda q: b.interp(sm, q), map_sd=a.map_sd, assumed=assumed) for m in a.methods.split(",")}
            row = {"cell": [a.study, name, sc, sigma, seed], "regret": r}
            if a.bayesopt:
                extra, row["bayesopt_initial_hits"] = with_bayesopt(b, scen, sigma, seed)
                r.update(extra)
            fh.write(json.dumps(row) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
