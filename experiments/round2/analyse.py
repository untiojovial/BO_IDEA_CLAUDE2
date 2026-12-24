"""Everything the paper shows of round 2, from results/round2: objects.csv, verdicts, numbers_two.tex, tables and figures.

The statistics are those frozen for round 1 (tools/stats.py), applied to the claims of docs/ronda2/claims.frozen.json.
"""
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src"), str(ROOT)]
import crossed  # noqa: E402
import stats  # noqa: E402

RES, DOCS, PAPER, DATA = ROOT / "results/round2", ROOT / "docs/ronda2", ROOT / "paper", ROOT / "data/round2"
INK, MUTED, GRID, BLUE, RED = "#191919", "#666666", "#e4e4e4", "#257de0", "#ec4647"
LABEL = {"map": "Map alone, no trials", "network": "Network alone, no trials", "centre": "Centre, no trials", "OF-BO": "OF-BO", "UBO": "UBO",
         "UBO+map": "UBO + map", "REBO+map": "RE-BO + map (round 1)", "BayesOpt": "BayesOpt", "OF-BO-noreg": "OF-BO, no registration",
         "OF-BO-trust": "OF-BO, never doubts the network", "OF-BO-flat": "OF-BO, same error everywhere"}
CASES = ("rehearsal", "jitter", "same", "fresh")
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.4,
                     "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
NUM = {}


def num(name, value):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(name)
    NUM["NT" + name] = value                                          # T: second round


def camel(s):
    d = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine", ".": "p", "+": "With"}
    return "".join(w[:1].upper() + w[1:] for w in re.split(r"[-_ ]", "".join(d.get(c, c) for c in s)))


def raw():
    """{(study, scenario, sigma in mm, method, trials): {object: mean regret over seeds}}"""
    acc = defaultdict(lambda: defaultdict(list))
    for p in sorted((RES / "raw").glob("*.jsonl")):
        for line in p.open():
            d = json.loads(line)
            st, o, sc, sg, _ = d["cell"]
            for m, r in d["regret"].items():
                for b, v in r.items():
                    acc[st, sc, round(1000 * sg), m, int(b)][o].append(v)
    return {k: {o: float(np.mean(v)) for o, v in x.items()} for k, x in acc.items()}


def ci(v, seed=0):
    v = np.asarray(v)
    bs = np.random.default_rng(seed).choice(v, (4000, len(v))).mean(1)
    return 100 * v.mean(), *100 * np.quantile(bs, [0.025, 0.975])


def paired(a, b):
    """Regret of a minus regret of b, object by object."""
    return np.array([a[o] - b[o] for o in sorted(a)])


def fig_gain(R):
    """What the trials add to the map: paired difference with the decision without trials, by number of trials."""
    fig, ax = plt.subplots(1, 4, figsize=(7.1, 1.75), sharey=True)
    for a, sc in zip(ax, CASES):
        T = [0, 5, 10, 20, 30]
        y = np.array([ci(paired(R["two", sc, 10, "map", 0], R["two", sc, 10, "OF-BO", t])) for t in T])
        a.fill_between(T, y[:, 1], y[:, 2], color=BLUE, alpha=0.15, lw=0)
        a.plot(T, y[:, 0], color=BLUE, marker="o", ms=3.5, mec="white", mew=0.5)
        a.axhline(0, color=INK, lw=0.9, ls=(0, (4, 2))), a.set_title(sc, fontsize=8, color=INK), a.set_xlabel("trials"), a.set_xticks(T)
    ax[0].set_ylabel("regret saved over the\nmap alone (points)")
    fig.savefig(PAPER / "fig_gain.pdf"), plt.close(fig)


def fig_scatter(R):
    """Object by object in the fresh case: regret of the map alone against regret after 30 trials."""
    a, b = R["two", "fresh", 10, "map", 0], R["two", "fresh", 10, "OF-BO", 30]
    x, y = (100 * np.array([q[o] for o in sorted(a)]) for q in (a, b))
    fig, ax = plt.subplots(figsize=(2.9, 2.7))
    ax.plot([0, 100], [0, 100], color=INK, lw=0.9, ls=(0, (4, 2)))
    ax.scatter(x, y, s=16, color=np.where(y <= x, BLUE, RED), edgecolor="white", lw=0.5, zorder=3)
    ax.set_xlabel("regret of the map alone (%)"), ax.set_ylabel("regret after 30 trials (%)"), ax.set_xlim(-3, 103), ax.set_ylim(-3, 103)
    fig.savefig(PAPER / "fig_scatter.pdf"), plt.close(fig)


def promises(files):
    """What the learner believed it had gained over the map after its trials, and what it had gained."""
    acc = defaultdict(list)
    for p in files:
        for line in p.open():
            d = json.loads(line)
            if d.get("promise"):
                acc[d["cell"][2]].append((d["cell"][1], *d["promise"]))
    for sc, q in acc.items():
        obj = sorted({r[0] for r in q})
        P = np.array([np.mean([r[1:] for r in q if r[0] == o], 0) for o in obj])                  # one row per object
        num(f"Promised{camel(sc)}", f"{100*P[:, 0].mean():+.1f}"), num(f"Kept{camel(sc)}", f"{100*P[:, 2].mean():+.1f}")
        a = np.array([r[1:] for r in q])
        moved = a[:, 1] > 0                                                                       # sessions that left the decision of the map
        inside = np.abs(a[moved, 2] - a[moved, 0]) <= 1.96 * a[moved, 1]
        num(f"Moved{camel(sc)}", f"{100*moved.mean():.0f}"), num(f"Inside{camel(sc)}", f"{100*inside.mean():.0f}")


def novelty(objects, train, n=61):
    """Distance from each object to the most similar training object: relative L1 difference of the simulated score surfaces, best of
    the four symmetric orientations. Descriptive; not used by any method."""
    def surface(name):
        F = np.load(next(p for p in (DATA / f"banks/{name}.npz", ROOT / f"data/banks/{name}.npz") if p.exists()))["F"]
        (a, b), (r, s) = (q // 2 for q in F.shape), (min(n, q // 2) for q in F.shape)
        out = np.zeros((2 * n + 1, 2 * n + 1))
        out[n - r:n + r + 1, n - s:n + s + 1] = F[a - r:a + r + 1, b - s:b + s + 1]
        return out
    T, out = [surface(t) for t in train], {}
    for o in objects:
        F = surface(o)
        out[o] = min(min(np.abs(F - H).sum() for H in (G, G[::-1], G[:, ::-1], G[::-1, ::-1])) / max(F.sum(), G.sum()) for G in T)
    return out


def cell(v, bold=False):
    m, lo, hi = ci(v)
    return (rf"\textbf{{{m:.1f}}}" if bold else f"{m:.1f}") + rf" {{\scriptsize[{lo:.1f}, {hi:.1f}]}}"


def tables(R, claims, res):
    out, order = [], ["centre", "network", "map", "OF-BO"]
    best = {sc: min(order, key=lambda m: np.mean(list(R["two", sc, 10, m, 30].values()))) for sc in CASES}
    for m in order:
        out.append(f"{LABEL[m]} & " + " & ".join(cell(list(R["two", sc, 10, m, 30].values()), best[sc] == m) for sc in CASES) + r"\\")
    head = r"\begin{tabular}{@{}lcccc@{}}\toprule Method & rehearsal & jitter & same & fresh\\\midrule"
    (PAPER / "tab_two.tex").write_text("\n".join([head, *out, r"\bottomrule\end{tabular}"]) + "\n")
    out, fam = [], None
    for c in claims:
        v, f, x, k = res[c["id"]]
        if fam and fam != c["family"]:
            out.append(r"\midrule")
        fam = c["family"]
        out.append(f"{c['id']} & {c['study']}, {c['scenario']} & {LABEL[c['rival']]} & {100*x[0]:+.1f} & [{100*f[1]:+.1f}, {100*f[2]:+.1f}] & [{100*x[1]:+.1f}, {100*x[2]:+.1f}] & "
                   f"{'$<$0.001' if x[3] < 0.001 else f'{x[3]:.3f}'} & " + (f"{100*k[0]:+.1f} [{100*k[1]:+.1f}, {100*k[2]:+.1f}]" if k else "--") + f" & {v}" + r"\\")
    head = (r"\begin{tabular}{@{}lllrllllll@{}}\toprule & & & Rival & Frozen & \multicolumn{2}{l}{Objects and sessions} & Own offsets &\\"
            r"Id & Study, case & Rival & $-$ OF-BO & 95\% CI & 95\% CI & $p$ & (check) & Verdict\\\midrule").replace("lllrllllll", "lllrlllll")
    (PAPER / "tab_claims_two.tex").write_text("\n".join([head, *out, r"\bottomrule\end{tabular}"]).replace("believed-x", r"believed $\times$") + "\n")


def main():
    stats.aggregate(RES / "raw", RES / "objects.csv")
    claims = json.loads((DOCS / "claims.frozen.json").read_text())["claims"]
    res = crossed.verdicts(RES, claims)                               # id: (verdict of the paper, frozen analysis, crossed analysis, check)
    (DOCS / "claims.json").write_text(json.dumps({"claims": [{**c, "verdict": res[c["id"]][0]} for c in claims]}, indent=1) + "\n")
    R = raw()
    fig_gain(R), fig_scatter(R), tables(R, claims, res)
    for c in claims:
        _, f, x, k = res[c["id"]]
        i = camel(c["id"])                                              # CI: crossed analysis; FrozenCI: the frozen one; Own: one offset per session
        num(f"Eff{i}", f"{100*x[0]:+.1f}"), num(f"CI{i}", f"[{100*x[1]:+.1f}, {100*x[2]:+.1f}]"), num(f"FrozenCI{i}", f"[{100*f[1]:+.1f}, {100*f[2]:+.1f}]")
        if k:
            num(f"OwnEff{i}", f"{100*k[0]:+.1f}"), num(f"OwnCI{i}", f"[{100*k[1]:+.1f}, {100*k[2]:+.1f}]")
    for (st, sc, mm, m, b), d in R.items():
        if b in (0, 30):
            num(f"R{camel(st)}{camel(sc)}{camel(str(mm))}{camel(m)}" + ("Start" if b == 0 else ""), f"{100*np.mean(list(d.values())):.1f}")
    split, spec = json.loads((DATA / "split.json").read_text()), json.loads((DATA / "prior.json").read_text())
    objects = sorted(R["two", "fresh", 10, "map", 0])
    num("Objects", str(len(objects))), num("ConfirmTotal", str(len(split["confirm"]))), num("TrainUsed", str(len(spec["train"])))
    num("DevTotal", str(len(split["dev"]))), num("TrainTotal", str(len(split["train"])))
    num("Floor", f"{spec['floor']:g}"), num("Temper", f"{spec['temper']:g}"), num("Doubt", f"{100*sum(w for c, w in spec['hyper'] if c[0] == 1):.0f}")
    for key, name in ((f"{spec['temper']:g}", "InfoTempered"), ("1.0", "InfoUntempered")):
        num(name, f"{spec['information_nats'][str(spec['floor'])][key if key in spec['information_nats'][str(spec['floor'])] else str(float(key))]:+.2f}")
    for sc in CASES:
        d = 100 * paired(R["two", sc, 10, "map", 0], R["two", sc, 10, "OF-BO", 30])
        s = camel(sc)
        num(f"Helped{s}", str(int((d > 1).sum()))), num(f"Hurt{s}", str(int((d < -1).sum()))), num(f"Same{s}", str(int((abs(d) <= 1).sum())))
        num(f"WorstLoss{s}", f"{-d.min():.0f}"), num(f"Median{s}", f"{np.median(d):+.1f}")
        for t in (5, 10, 20):
            m, lo, hi = ci(paired(R["two", sc, 10, "map", 0], R["two", sc, 10, "OF-BO", t]))
            num(f"Gain{s}{camel(str(t))}", f"{m:+.1f}"), num(f"GainCI{s}{camel(str(t))}", f"[{lo:+.1f}, {hi:+.1f}]")
    promises(sorted((RES / "raw").glob("two.*.jsonl")))
    # descriptive, no hypothesis: objects whose map was already good, and the learner of round 1 with the new map
    start, end = R["two", "fresh", 10, "map", 0], R["two", "fresh", 10, "OF-BO", 30]
    for name, keep in (("Good", [o for o in objects if start[o] < 0.05]), ("Bad", [o for o in objects if start[o] >= 0.05])):
        m, lo, hi = ci([start[o] - end[o] for o in keep])
        num(f"{name}Map", str(len(keep))), num(f"{name}MapEff", f"{m:+.1f}"), num(f"{name}MapCI", f"[{lo:+.1f}, {hi:+.1f}]")
    far = novelty(objects, spec["train"])
    keep = [o for o in objects if far[o] >= np.median(list(far.values()))]
    m, lo, hi = ci([start[o] - end[o] for o in keep])
    num("Far", str(len(keep))), num("FarEff", f"{m:+.1f}"), num("FarCI", f"[{lo:+.1f}, {hi:+.1f}]")
    m, lo, hi = ci(paired(R["rivals", "fresh", 10, "map", 30], R["rivals", "fresh", 10, "REBO+map", 30]))
    num("OldEff", f"{m:+.1f}"), num("OldCI", f"[{lo:+.1f}, {hi:+.1f}]")
    own = crossed.cells((RES / "independent").glob("*.jsonl"))         # one offset per session
    for (st, sc, m), q in own.items():
        num(f"OwnR{camel(st)}{camel(sc)}{camel(m)}", f"{100*np.mean(list(q.values())):.1f}")
    if own["rivals", "fresh", "OF-BO"]:                                 # an unfinished check leaves the macro undefined, and the gate fails
        num("OwnSessions", str(len(own["rivals", "fresh", "OF-BO"])))
    corr = []
    for o in objects:
        F, z = np.load(DATA / f"banks/{o}.npz")["F"].ravel(), np.load(DATA / f"maps/{o}.npz")
        corr.append([np.corrcoef(F, z["raw"].ravel())[0, 1], np.corrcoef(F, z["mean"][0].ravel())[0, 1]])
    num("CorrNetwork", f"{np.median(corr, 0)[0]:.2f}"), num("CorrMap", f"{np.median(corr, 0)[1]:.2f}")
    num("Runs", f"{sum(len(json.loads(x)['regret']) for p in (RES / 'raw').glob('*.jsonl') for x in p.open()):,}".replace(",", r"\,"))
    text = "% generated by experiments/round2/analyse.py; do not edit\n" + "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in sorted(NUM.items()))
    (PAPER / "numbers_two.tex").write_text(text)
    (ROOT / "results/numbers_two.sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "\n")
    print(" ".join(f"{i}={r[0]}" for i, r in res.items()))


if __name__ == "__main__":
    main()
