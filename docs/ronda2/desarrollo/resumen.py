"""Development data of round 2: gain over the map alone (points of regret, 95 % bootstrap over objects). Usage: python resumen.py"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KAPPA = (0, 0.25, 0.5, 0.75, 1, 1.5, 2)


def gain(by_object):
    d = 100 * np.array([np.mean(v) for _, v in sorted(by_object.items())])
    b = np.random.default_rng(0).choice(d, (4000, len(d))).mean(1)
    return f"{d.mean():+6.1f} [{np.quantile(b, 0.025):+.1f}, {np.quantile(b, 0.975):+.1f}]  n={len(d)}"


def rows(name):
    return [json.loads(x) for x in (HERE / f"{name}.jsonl").open()]


if __name__ == "__main__":
    for name in ("mapa", "sigma", "rivales", "ablacion", "sigma_mitad", "sigma_doble"):
        acc = defaultdict(lambda: defaultdict(list))
        for d in rows(name):
            _, obj, case, sigma, _ = d["cell"]
            for m, r in d["regret"].items():
                if m != "map":
                    acc[case, 1000 * sigma, m][obj].append(d["regret"]["map"]["0"] - r["30"])
        print(name)
        for (case, mm, m), q in sorted(acc.items()):
            print(f"  {case:10}{mm:4.0f} mm  {m:13}{gain(q)}")
    print("prudencia (68 training objects, maps of networks that never saw them, 30 trials)")
    for case in ("fresh", "jitter"):
        for i, k in enumerate(KAPPA):
            acc = defaultdict(list)
            for d in rows("prudencia"):
                if d["c"][1] == case:
                    acc[d["c"][0]].append(d["R"]["0"][0] - d["R"]["30"][i])
            print(f"  {case:10}kappa {k:<5}{gain(acc)}")
