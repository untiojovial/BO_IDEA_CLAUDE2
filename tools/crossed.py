"""Second analysis, stricter than the frozen one: objects AND sessions are random.

The simulator draws the offset of a session from the seed alone, so all objects of a study share the same few offsets. The frozen
analysis (tools/stats.py) resamples objects only and is conditional on those offsets. Here the variance of a mean difference is the
sum of the variance between objects and the variance between seeds (two-way clustering, without subtracting the interaction, which
is conservative), with Satterthwaite's degrees of freedom and Student's t. Added after seeing the results; it can only withdraw
claims: `verdicts` calls superior (or inferior) what both analyses call so.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import stats  # noqa: E402


def cells(folder):
    """{(study, scenario, method): {(object, seed): regret after all trials}}, with the study names of tools/stats.py."""
    out = defaultdict(dict)
    for p in sorted(Path(folder).glob("*.jsonl")):
        for line in p.open():
            d = json.loads(line)
            study, obj, sc, sigma, seed = d["cell"]
            study = f"{study}-{1000 * sigma:g}mm" if study == "sigma" else study
            for m, r in d["regret"].items():
                out[study, sc, m][obj, seed] = r.get(stats.BUDGET, r.get("0"))
    return out


def table(C, c):
    """Matrix objects x seeds of regret(rival) - regret(method)."""
    a, b = C[c["study"], c["scenario"], c["method"]], C[c["study"], c["scenario"], c["rival"]]
    if not a or a.keys() != b.keys():
        raise KeyError(f"claim {c['id']}: missing cells")
    objs, seeds = sorted({k[0] for k in a}), sorted({k[1] for k in a})
    return np.array([[b[o, s] - a[o, s] for s in seeds] for o in objs])


def effect(D):
    """Mean, 95 % interval and one-sided p-value with both objects and seeds random; and the share of the variance due to seeds."""
    (n, k), m = D.shape, D.mean()
    vo, vs = D.mean(1).var(ddof=1) / n, D.mean(0).var(ddof=1) / k
    v = vo + vs
    if v == 0:
        return m, m, m, float(m <= 0), 0.0
    df = v * v / (vo * vo / (n - 1) + vs * vs / (k - 1))
    h = student.ppf(0.975, df) * v**0.5
    return m, m - h, m + h, float(student.sf(m / v**0.5, df)), vs / v


def judge(C, claims):
    eff, out = {c["id"]: effect(table(C, c)) for c in claims}, {}
    for fam in {c["family"] for c in claims}:
        ids, run = sorted((c["id"] for c in claims if c["family"] == fam), key=lambda i: eff[i][3]), 0.0
        for k, i in enumerate(ids):
            m, lo, hi, p, share = eff[i]
            run = max(run, min(1.0, (len(ids) - k) * p))
            out[i] = (m, lo, hi, run, share, "superior" if lo > 0 and run < 0.05 else "inferior" if hi < 0 else "inconclusive")
    return out


def verdicts(frozen, crossed):
    """The verdict that the paper may use: that of both analyses, or none."""
    return {i: v[-1] if v[-1] == crossed[i][-1] else "inconclusive" for i, v in frozen.items()}


if __name__ == "__main__":
    import csv
    for name, res, docs in (("round 1", "results/confirm", "docs"), ("round 2", "results/round2", "docs/ronda2")):
        claims = json.loads((ROOT / docs / "claims.frozen.json").read_text())["claims"]
        F = stats.judge(list(csv.DictReader((ROOT / res / "objects.csv").open())), claims)
        X = judge(cells(ROOT / res / "raw"), claims)
        both = verdicts(F, X)
        print(name)
        for c in claims:
            i = c["id"]
            print(f"  {i:3} {100*F[i][0]:+6.1f}  frozen [{100*F[i][1]:+.1f}, {100*F[i][2]:+.1f}] {F[i][-1]:12}  crossed [{100*X[i][1]:+.1f}, {100*X[i][2]:+.1f}]"
                  f" p={X[i][3]:.4f} seeds {100*X[i][4]:.0f}%  {X[i][-1]:12}{'   <-- CHANGES' if both[i] != F[i][-1] else ''}")
