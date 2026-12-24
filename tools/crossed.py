"""Verdicts that the paper may use: those of the frozen analysis that also survive a stricter one. Standard library only.

The simulator draws the offset of a session from the seed alone, so all objects of a study share the same few offsets. The frozen
analysis (tools/stats.py) resamples objects only: its intervals are conditional on those offsets. Here objects AND seeds are random.
The variance of a mean difference is the variance between objects plus the variance between seeds (two-way clustering without
subtracting the interaction, which is conservative), with Satterthwaite's degrees of freedom, Student's t, and Holm by family.

Added after seeing the results of round 2 (docs/ronda2/DESVIACIONES.md), so it can only withdraw claims, never add one. The check
with one offset per session (RESULTS/independent) follows the same rule.
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import stats  # noqa: E402

ROUNDS = (("round 1", "results/confirm", "docs"), ("round 2", "results/round2", "docs/ronda2"))
ALIAS = {("two", "fresh"): "rivals"}                              # the check runs this comparison once, inside its study of rivals


def student_sf(t, df):
    """P(T > t) for Student's t, by the continued fraction of the incomplete beta function (Lentz)."""
    if t < 0:
        return 1 - student_sf(-t, df)
    x, a, b = df / (df + t * t), df / 2, 0.5
    swap = x > (a + 1) / (a + b + 2)
    if swap:
        x, a, b = 1 - x, b, a
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + (a * math.log(x) if x else -math.inf) + b * math.log1p(-x)) / a if x else 0.0
    c, d = 1.0, 1 / max(1 - (a + b) * x / (a + 1), 1e-300)
    f = d
    for m in range(1, 500):
        for u in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d, c = 1 / (1 + u * d), 1 + u / c
            f *= c * d
        if abs(c * d - 1) < 1e-15:
            break
    i = front * f
    return (1 - i if swap else i) / 2


def student_quantile(p, df):
    lo, hi = 0.0, 1e4
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if student_sf(mid, df) > 1 - p else (lo, mid)
    return (lo + hi) / 2


def cells(files):
    """{(study, scenario, method): {(object, seed): regret after all trials}}, with the study names of tools/stats.py."""
    out = defaultdict(dict)
    for p in sorted(files):
        for line in p.open():
            d = json.loads(line)
            study, obj, sc, sigma, seed = d["cell"]
            study = f"{study}-{1000 * sigma:g}mm" if study == "sigma" else study
            for m, r in d["regret"].items():
                if stats.BUDGET in r:
                    out[study, sc, m][obj, seed] = r[stats.BUDGET]
    return out


def _var(v):
    m = sum(v) / len(v)
    return sum((x - m) ** 2 for x in v) / (len(v) - 1)


def effect(C, c):
    """Mean, 95 % interval and one-sided p-value with objects and seeds random; and the share of the variance due to seeds."""
    a, b = C[c["study"], c["scenario"], c["method"]], C[c["study"], c["scenario"], c["rival"]]
    if not a or a.keys() != b.keys():
        raise KeyError(f"claim {c['id']}: missing cells")
    objs, seeds = sorted({k[0] for k in a}), sorted({k[1] for k in a})
    by_obj = [sum(b[o, s] - a[o, s] for s in seeds) / len(seeds) for o in objs]
    by_seed = [sum(b[o, s] - a[o, s] for o in objs) / len(objs) for s in seeds]
    m, vo, vs = sum(by_obj) / len(objs), _var(by_obj) / len(objs), _var(by_seed) / len(seeds)
    v = vo + vs
    if v < 1e-30:
        return m, m, m, float(m <= 0), 0.0
    df = v * v / (vo * vo / (len(objs) - 1) + vs * vs / (len(seeds) - 1))
    h = student_quantile(0.975, df) * math.sqrt(v)
    return m, m - h, m + h, student_sf(m / math.sqrt(v), df), vs / v


def judge(C, claims):
    eff, out = {c["id"]: effect(C, c) for c in claims}, {}
    for fam in {c["family"] for c in claims}:
        ids, run = sorted((c["id"] for c in claims if c["family"] == fam), key=lambda i: eff[i][3]), 0.0
        for k, i in enumerate(ids):
            m, lo, hi, p, share = eff[i]
            run = max(run, min(1.0, (len(ids) - k) * p))
            out[i] = (m, lo, hi, run, share, "superior" if lo > 0 and run < 0.05 else "inferior" if hi < 0 else "inconclusive")
    return out


def check(C, claims):
    """{id: effect of the frozen statistics} in the sessions with an offset of their own, for the claims that were run there."""
    rows = []
    for (st, sc, m), q in C.items():
        by = defaultdict(list)
        for (o, _), v in q.items():
            by[o].append(v)
        rows += [{"study": st, "scenario": sc, "method": m, "object": o, "regret": sum(v) / len(v)} for o, v in by.items()]
    out = {}
    for c in claims:
        for st in (c["study"], ALIAS.get((c["study"], c["scenario"]))):
            if (st, c["scenario"], c["method"]) in C and (st, c["scenario"], c["rival"]) in C:
                out[c["id"]] = stats.effect(rows, {**c, "study": st})
                break
    return out


def verdicts(folder, claims):
    """{id: (verdict for the paper, frozen analysis, crossed analysis, check or None)} of the round stored in `folder`."""
    folder = Path(folder)
    rows = list(csv.DictReader((folder / "objects.csv").open()))
    C = cells((folder / "raw").glob("*.jsonl"))
    for r in rows:                                                # the table must be the mean of the raw data
        q = [v for (o, _), v in C[r["study"], r["scenario"], r["method"]].items() if o == r["object"]]
        if not q or abs(sum(q) / len(q) - float(r["regret"])) > 1e-5:
            raise ValueError(f"objects.csv does not match the raw data: {r}")
    F, X, I = stats.judge(rows, claims), judge(C, claims), check(cells((folder / "independent").glob("*.jsonl")), claims)
    out = {}
    for i, f in F.items():
        v = f[-1] if f[-1] == X[i][-1] else "inconclusive"
        if v == "superior" and i in I and I[i][1] <= 0:
            v = "inconclusive"
        out[i] = (v, f, X[i], I.get(i))
    return out


if __name__ == "__main__":
    for name, res, docs in ROUNDS:
        print(name)
        for i, (v, f, x, k) in verdicts(ROOT / res, json.loads((ROOT / docs / "claims.frozen.json").read_text())["claims"]).items():
            print(f"  {i:3}{100*f[0]:+6.1f}  frozen [{100*f[1]:+.1f}, {100*f[2]:+.1f}]  crossed [{100*x[1]:+.1f}, {100*x[2]:+.1f}] p={x[3]:.4f} seeds {100*x[4]:.0f}%"
                  + (f"  own offsets {100*k[0]:+.1f} [{100*k[1]:+.1f}, {100*k[2]:+.1f}]" if k else "") + f"  {v}" + (f"  (frozen: {f[-1]})" if v != f[-1] else ""))
