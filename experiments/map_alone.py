"""EXPLORATORY, not in the frozen protocol: grasp where the affordance map says, with no trials at all.

The map is averaged over the deployment error (covariance Sigma) and its maximum is deployed. Same episodes as study main.
"""
import collections, csv, glob, json, sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "experiments")]
from objects import CONFIRM
from relbo.scenarios import Bank, Episode, grid_for

SIGMA, SEEDS, SCENARIOS = 0.01, 20, ("rehearsal", "jitter", "same", "fresh")
regret = collections.defaultdict(list)
for p in glob.glob(str(ROOT / "results/confirm/raw/main.*.jsonl")):
    for line in open(p):
        d = json.loads(line)
        for m in ("REBO+map", "UBO", "UBO+map"):
            regret[d["cell"][2], m, d["cell"][1]].append(d["regret"][m]["30"])
objects = [o for o in CONFIRM if (ROOT / f"data/maps/{o}.npz").exists()]
rows = []
for o in objects:
    b = Bank(str(ROOT / f"data/banks/{o}.npz"))
    m, g = np.load(ROOT / f"data/maps/{o}.npz")["mean"].astype(float), grid_for(b)
    i = b.interp(gaussian_filter(m, SIGMA / b.step, mode="constant"), g.X).argmax()
    for sc in SCENARIOS:
        z = []
        for s in range(SEEDS):
            v = Episode(b, sc, SIGMA, s).deploy(g.X)
            z.append(1 - v[i] / v.max())
        assert len(regret[sc, "REBO+map", o]) == SEEDS, (sc, o)
        rows.append([sc, o, np.mean(z)] + [np.mean(regret[sc, k, o]) for k in ("REBO+map", "UBO", "UBO+map")])
out = ROOT / "results/exploratory/map_alone.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "object", "map_alone", "REBO+map", "UBO", "UBO+map"])
    w.writerows([[*r[:2], *(f"{x:.6f}" for x in r[2:])] for r in rows])
rng = np.random.default_rng(0)
for sc in SCENARIOS:
    a = np.array([r[2:] for r in rows if r[0] == sc])
    print(f"{sc:10s} mean regret %: map alone {100*a[:,0].mean():.1f}, REBO+map {100*a[:,1].mean():.1f}, UBO {100*a[:,2].mean():.1f}, UBO+map {100*a[:,3].mean():.1f}")
    for k, name in ((1, "REBO+map"), (2, "UBO")):
        d = a[:, 0] - a[:, k]
        B = d[rng.integers(0, len(d), (20000, len(d)))].mean(1)
        print(f"    {name:9s} minus map alone, advantage {100*d.mean():+5.1f} [{100*np.quantile(B,.025):+.1f},{100*np.quantile(B,.975):+.1f}], better on {(d>0).sum()}/{len(d)}")
