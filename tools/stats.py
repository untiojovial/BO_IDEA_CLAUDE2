"""Statistical rules of the confirmatory analysis (pinned by the protocol). Standard library only."""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

BUDGET = "30"                                                     # trials of the primary outcome
FIELDS = ["study", "scenario", "method", "object", "regret"]


def aggregate(pattern_dir, out):
    """Raw JSONL -> one line per study, scenario, method and object: mean normalised regret over seeds after BUDGET trials.

    Studies with several noise levels are split: 'sigma' becomes 'sigma-5mm', 'sigma-15mm'. A study with an incomplete
    set of seeds is an error, not a silent average.
    """
    cells, seeds = defaultdict(dict), defaultdict(set)
    for p in sorted(Path(pattern_dir).glob("*.jsonl")):
        for line in p.open():
            d = json.loads(line)
            study, obj, sc, sigma, seed = d["cell"]
            study = f"{study}-{1000 * sigma:g}mm" if study == "sigma" else study
            seeds[study].add(seed)
            for m, r in d["regret"].items():
                if seed in cells[study, sc, m, obj]:
                    raise ValueError(f"duplicated cell {d['cell']}")
                cells[study, sc, m, obj][seed] = r[BUDGET]
    for k, v in cells.items():
        if v.keys() != seeds[k[0]]:
            raise ValueError(f"incomplete cell {k}: {len(v)} of {len(seeds[k[0]])} seeds")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(FIELDS)
        for k in sorted(cells):
            w.writerow([*k, f"{sum(cells[k].values()) / len(cells[k]):.6f}"])


def effect(rows, c, boot=4000):
    """Mean over objects of regret(rival) - regret(method): estimate, 95 % percentile bootstrap over objects, one-sided
    sign-flip p-value, number of objects."""
    def col(m):
        return {r["object"]: float(r["regret"]) for r in rows if r["study"] == c["study"] and r["scenario"] == c["scenario"] and r["method"] == m}
    a, b = col(c["method"]), col(c["rival"])
    if not a or a.keys() != b.keys():
        raise KeyError(f"claim {c['id']}: missing cells")
    d = [b[o] - a[o] for o in sorted(a)]
    n, m, rng = len(d), sum(d) / len(d), random.Random(20261223)
    bs = sorted(sum(rng.choices(d, k=n)) / n for _ in range(boot))
    hits = sum(sum(x if rng.random() < 0.5 else -x for x in d) / n >= m - 1e-15 for _ in range(boot))
    return m, bs[int(0.025 * boot)], bs[int(0.975 * boot) - 1], (hits + 1) / (boot + 1), n


def judge(rows, claims):
    """{id: (estimate, low, high, adjusted p, n, verdict)}, with Holm's correction inside each family."""
    eff = {c["id"]: effect(rows, c) for c in claims}
    adj = {}
    for fam in {c["family"] for c in claims}:
        ids, run = sorted((c["id"] for c in claims if c["family"] == fam), key=lambda i: eff[i][3]), 0.0
        for k, i in enumerate(ids):
            run = max(run, min(1.0, (len(ids) - k) * eff[i][3]))
            adj[i] = run
    out = {}
    for i, (m, lo, hi, _, n) in eff.items():
        v = "superior" if lo > 0 and adj[i] < 0.05 else "inferior" if hi < 0 else "inconclusive"
        out[i] = (m, lo, hi, adj[i], n, v)
    return out


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[1]
    aggregate(ROOT / "results/confirm/raw", ROOT / "results/confirm/objects.csv")
