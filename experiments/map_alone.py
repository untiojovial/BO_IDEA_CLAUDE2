"""EXPLORATORY, not in the frozen protocol: references without trials, and the floor of a robot that cannot register.

map alone:   average the affordance map over the deployment error (covariance Sigma) and deploy its maximum; no trials.
centre:      deploy the command that aims at the centre of the object; no trials and no map.
no-register: regret of a robot that knows the reward surface of its session exactly, but not the offset of that session.
             Its best command is worth max_x E f(x + N(0, 2 Sigma)), against max_x E f(x + N(0, Sigma)) for one that knows it.
"""
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "experiments")]
from objects import CONFIRM, DEV  # noqa: E402
from relbo.scenarios import Bank, Episode, grid_for  # noqa: E402

RIVALS = ("REBO+map", "REBO+map-noreg", "UBO+map", "UBO")


def load():
    """{(group, sigma, scenario, object): {seed: {method: regret after 30 trials}}} for the three studies with these methods."""
    out = collections.defaultdict(dict)
    files = [("confirm", p) for s in ("main", "sigma") for p in sorted((ROOT / "results/confirm/raw").glob(f"{s}.*.jsonl"))]
    for group, p in files + [("dev", ROOT / "docs/desarrollo/estudio_final.jsonl")]:
        for line in p.open():
            d = json.loads(line)
            _, o, sc, sig, seed = d["cell"]
            if all(m in d["regret"] and "30" in d["regret"][m] for m in RIVALS):
                out[group, float(sig), sc, o][int(seed)] = {m: d["regret"][m]["30"] for m in RIVALS}
    return out


def compute():
    data, banks, rows = load(), {}, []
    for (group, sig, sc, o), seeds in sorted(data.items()):
        if o not in banks:
            b = Bank(str(ROOT / f"data/banks/{o}.npz"))
            banks[o] = b, grid_for(b).X, np.load(ROOT / f"data/maps/{o}.npz")["mean"].astype(float)
        b, X, m = banks[o]
        i = b.interp(gaussian_filter(m, sig / b.step, mode="constant"), X).argmax()
        z, c, j = [], [], (X ** 2).sum(1).argmin()
        for s in seeds:
            v = Episode(b, sc, sig, s).deploy(X)
            z.append(1 - v[i] / v.max())
            c.append(1 - v[j] / v.max())
        V = {k: b.interp(b.smooth(k * sig ** 2), X).max() for k in (1, 2)}
        rows.append(dict(group=group, sigma=sig, scenario=sc, object=o, seeds=len(seeds), map_alone=float(np.mean(z)), centre=float(np.mean(c)),
                         no_register=float(1 - V[2] / V[1]) if sc == "fresh" else "",
                         **{r: float(np.mean([q[r] for q in seeds.values()])) for r in RIVALS}))
    return rows


def paired(rows, group, sigma, scenario, rival, seed=0):
    """Mean over objects of (map alone - rival) with a 95% bootstrap interval: positive means that the rival is better."""
    d = np.array([r["map_alone"] - r[rival] for r in rows if (r["group"], r["sigma"], r["scenario"]) == (group, sigma, scenario)])
    B = np.random.default_rng(seed).choice(d, (10000, len(d))).mean(1)
    return 100 * d.mean(), *100 * np.quantile(B, [0.025, 0.975]), int((d > 0).sum()), len(d)


if __name__ == "__main__":
    rows = compute()
    out = ROOT / "results/exploratory/map_alone.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows([{k: f"{v:.6f}" if isinstance(v, float) and k != "sigma" else v for k, v in r.items()} for r in rows])
    for g, sig, sc in sorted({(r["group"], r["sigma"], r["scenario"]) for r in rows}):
        q = [r for r in rows if (r["group"], r["sigma"], r["scenario"]) == (g, sig, sc)]
        mean = {k: 100 * np.mean([r[k] for r in q]) for k in ("map_alone", "centre", *RIVALS)}
        fl = f", floor without registration {100*np.mean([r['no_register'] for r in q]):.1f}" if sc == "fresh" else ""
        m, lo, hi, win, n = paired(rows, g, sig, sc, "REBO+map")
        print(f"{g:8s}{1000*sig:3.0f} mm {sc:10s}", " ".join(f"{k} {v:.1f}" for k, v in mean.items()) + fl, f"| REBO+map over map alone {m:+.1f} [{lo:+.1f}, {hi:+.1f}] {win}/{n}")
