"""Everything the paper shows, from results/confirm: objects.csv, verdicts, numbers.tex, tables and figures."""
import csv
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "experiments")]
import map_alone  # noqa: E402
import stats  # noqa: E402
from objects import CONFIRM, DEV  # noqa: E402

RAW, PAPER = ROOT / "results/confirm/raw", ROOT / "paper"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"BayesOpt": "#8a8a8a", "UBO": "#f47230", "KG-UBO": "#f47230", "REBO": "#00b894", "REBO+map": "#257de0", "KG-nominal": "#8a8a8a"}
MARK = {"BayesOpt": "D", "UBO": "s", "KG-UBO": "s", "REBO": "^", "REBO+map": "o", "KG-nominal": "D"}
LABEL = {"map": r"Map alone, no trials$^\dagger$", "BayesOpt": "BayesOpt", "BayesOpt-ML": "BayesOpt (ML)", "UBO": "UBO", "KG-UBO": "UBO (KG)", "REBO": "RE-BO", "REBO+map": "RE-BO + map", "KG-nominal": "nominal (KG)",
         "KG-UBO+map": "UBO (KG) + map", "UBO+map": "UBO + map", "BO": "BO", "BO+map": "BO + map", "REBO+map-noreg": "RE-BO + map, no registration",
         "REBO+map-untempered": r"RE-BO + map, $\alpha=1$", "BayesOpt>UBO": "BayesOpt trials, UBO rule", "BayesOpt>RE": "BayesOpt trials, RE rule",
         "BayesOpt>nominal": "BayesOpt trials, nominal rule"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.4,
                     "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})


def raw(study):
    """{(scenario, method, budget): {object: mean regret over seeds}}"""
    acc = defaultdict(lambda: defaultdict(list))
    for p in sorted(RAW.glob("*.jsonl")):
        for line in p.open():
            d = json.loads(line)
            if d["cell"][0] == study:
                for m, r in d["regret"].items():
                    for b, v in r.items():
                        acc[d["cell"][2], m, int(b)][d["cell"][1]].append(v)
    return {k: {o: float(np.mean(v)) for o, v in x.items()} for k, x in acc.items()}


def ci(d, seed=0):
    v = np.array([d[o] for o in sorted(d)])
    bs = np.random.default_rng(seed).choice(v, (4000, len(v))).mean(1)
    return 100 * v.mean(), *100 * np.quantile(bs, [0.025, 0.975])


def fig_curves(R, extra):
    names = {"rehearsal": "rehearsal", "jitter": "jitter", "same": "same", "fresh": "fresh"}
    fig, ax = plt.subplots(1, 4, figsize=(7.1, 1.9), sharey=True)
    for a, sc in zip(ax, names):
        for m in ("BayesOpt", "UBO", "REBO", "REBO+map"):
            bs = sorted(b for s, mm, b in R if s == sc and mm == m)
            y = np.array([ci(R[sc, m, b]) for b in bs])
            if len(bs) == 1:                                          # the library only reports its final answer
                a.errorbar(bs, y[:, 0], yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt=MARK[m], ms=4, color=COLOR[m], lw=1)
            else:
                a.fill_between(bs, y[:, 1], y[:, 2], color=COLOR[m], alpha=0.13, lw=0)
                a.plot(bs, y[:, 0], color=COLOR[m], marker=MARK[m], ms=3.5, mec="white", mew=0.5)
        a.axhline(100 * np.mean([r["map_alone"] for r in extra if (r["group"], r["sigma"], r["scenario"]) == ("confirm", 0.01, sc)]), color=INK, lw=0.9, ls=(0, (4, 2)))
        a.set_title(names[sc], fontsize=8, color=INK)
        a.set_xlabel("trials"), a.set_xticks([5, 10, 20, 30]), a.set_ylim(0)
    ax[0].set_ylabel("regret (% of best value)")
    h = [plt.Line2D([], [], color=COLOR[m], marker=MARK[m], ms=4, lw=0 if m == "BayesOpt" else 1.4) for m in ("BayesOpt", "UBO", "REBO", "REBO+map")]
    h.append(plt.Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2))))
    fig.legend(h, [LABEL[m] for m in ("BayesOpt", "UBO", "REBO", "REBO+map")] + ["map alone, no trials"], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12))
    fig.savefig(PAPER / "fig_curves.pdf"), plt.close(fig)


def fig_coupling(R):
    fig, a = plt.subplots(figsize=(3.4, 2.1))
    rho = [0.0, 0.25, 0.5, 0.75, 1.0]
    for m in ("KG-nominal", "KG-UBO", "REBO", "REBO+map"):
        y = np.array([ci(R[str(r), m, 30]) for r in rho])
        a.fill_between(rho, y[:, 1], y[:, 2], color=COLOR[m], alpha=0.12, lw=0)
        a.plot(rho, y[:, 0], color=COLOR[m], marker=MARK[m], ms=4, mec="white", mew=0.5, label=LABEL[m])
    a.set_xlabel(r"correlation $\rho$ between learning and deployment offsets"), a.set_ylabel("regret (% of best value)")
    a.set_xticks(rho), a.set_ylim(0), a.legend(fontsize=7)
    fig.savefig(PAPER / "fig_coupling.pdf"), plt.close(fig)


def fig_objects(R):
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 3.0), sharey=True)
    objs = sorted(R["fresh", "UBO", 30], key=lambda o: R["fresh", "UBO", 30][o] - R["fresh", "REBO+map", 30][o])
    lim = 1.05 * max(abs(100 * (R[sc, "UBO", 30][o] - R[sc, "REBO+map", 30][o])) for sc in ("fresh", "same") for o in objs)
    for a, sc in zip(ax, ("fresh", "same")):
        d = np.array([100 * (R[sc, "UBO", 30][o] - R[sc, "REBO+map", 30][o]) for o in objs])
        a.barh(range(len(objs)), d, height=0.62, color=np.where(d >= 0, "#257de0", "#ec4647"))
        a.axvline(0, color=MUTED, lw=0.6), a.set_title(sc, fontsize=8), a.set_xlim(-lim, lim), a.grid(axis="y", visible=False)
        a.set_yticks(range(len(objs)), [o.replace("_", " ") for o in objs], fontsize=5.5)
    fig.supxlabel("regret of UBO minus regret of RE-BO + map (points)", fontsize=7.5, y=0.0)
    fig.savefig(PAPER / "fig_objects.pdf"), plt.close(fig)


def fig_example(name="006_mustard_bottle"):
    """A development object: simulated score and the map predicted from its depth image by networks that never saw it."""
    z, m = np.load(ROOT / f"data/banks/{name}.npz"), np.load(ROOT / f"data/maps/{name}.npz")["mean"]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 2.3), sharey=True)
    ext = 1000 * np.array([z["u"][0], z["u"][-1], z["v"][0], z["v"][-1]])
    for a, t, n in zip(ax, (z["F"], m), ("simulated score", "affordance map")):
        im = a.imshow(t.T, origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=1)
        a.set_title(n, fontsize=8), a.grid(False), a.set_xlabel("$u$ (mm)")
    ax[0].set_ylabel("$v$ (mm)")
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.03)
    fig.savefig(PAPER / "fig_example.pdf"), plt.close(fig)


def unlimited(objs):
    """Regret (%) of maximising the wrong average when the reward surface is known exactly. Exploratory, no optimiser."""
    from relbo.scenarios import Bank, grid_for
    head = r"\begin{tabular}{@{}lccc@{}}\toprule $\sigma$ & jitter & same & fresh\\\midrule"
    out, res = [], {}
    for mm in (5, 10, 15):
        s2, cells = (mm / 1000) ** 2, {"jitter": [], "same": [], "fresh": []}
        for o in objs:
            b = Bank(ROOT / f"data/banks/{o}.npz")
            X = grid_for(b).X
            V = {k: b.interp(b.smooth(k * s2), X) for k in (0, 1, 2)}
            for sc, true, used in (("jitter", 1, 2), ("same", 0, 1), ("fresh", 2, 1)):
                cells[sc].append(float(1 - V[true][V[used].argmax()] / V[true].max()))
        res[mm] = {k: (100 * np.mean(v), 100 * np.max(v)) for k, v in cells.items()}
        out.append(f"{mm}\\,mm & " + " & ".join(f"{m:.1f} ({x:.0f})" for m, x in res[mm].values()) + r"\\")
    (PAPER / "tab_unlimited.tex").write_text("\n".join([head, *out, r"\bottomrule\end{tabular}"]) + "\n")
    return res


NUM = {}


def num(name, value):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(name)
    NUM["N" + name] = value


def camel(s):
    d = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine", ".": "p", ">": "By", "+": "With"}
    return "".join(w[:1].upper() + w[1:] for w in re.split(r"[-_ ]", "".join(d.get(c, c) for c in s)))


def tables(res, claims, R, extra):
    order = ["BayesOpt", "BayesOpt-ML", "BO", "UBO", "KG-UBO", "REBO", "UBO+map", "KG-UBO+map", "REBO+map-noreg", "REBO+map"]
    R = dict(R)
    for sc in ("rehearsal", "jitter", "same", "fresh"):
        R[sc, "map", 30] = {r["object"]: r["map_alone"] for r in extra if (r["group"], r["sigma"], r["scenario"]) == ("confirm", 0.01, sc)}
    order.append("map")
    out = []
    for m in order:
        cells = []
        for sc in ("rehearsal", "jitter", "same", "fresh"):
            mu, lo, hi = ci(R[sc, m, 30])
            best = min(ci(R[sc, q, 30])[0] for q in order)
            t = f"{mu:.1f}"
            cells.append((rf"\textbf{{{t}}}" if mu <= best + 1e-9 else t) + rf" {{\scriptsize[{lo:.1f}, {hi:.1f}]}}")
        out.append(f"{LABEL[m]} & " + " & ".join(cells) + r"\\" + (r"\midrule" if m in ("BayesOpt-ML", "REBO", "REBO+map") else ""))
    head = r"\begin{tabular}{@{}lcccc@{}}\toprule Method & rehearsal & jitter & same & fresh\\\midrule"
    (PAPER / "tab_main.tex").write_text("\n".join([head, *out, r"\bottomrule\end{tabular}"]) + "\n")
    out, fam = [], None
    for c in claims:
        m, lo, hi, p, _, v = res[c["id"]]
        if fam and fam != c["family"]:
            out.append(r"\midrule")
        fam = c["family"]
        ps = "$<$0.001" if p < 0.001 else f"{p:.3f}"
        out.append(f"{c['id']} & {c['study']}, {c['scenario']} & {LABEL[c['method']]} & {LABEL[c['rival']]} & "
                   f"{100*m:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] & {ps} & {v}" + r"\\")
    head = r"\begin{tabular}{@{}lllllll@{}}\toprule Id & Study, case & Method & Rival & Rival $-$ method [95\% CI] & $p$ & Verdict\\\midrule"
    (PAPER / "tab_claims.tex").write_text("\n".join([head, *out, r"\bottomrule\end{tabular}"]).replace("misspecified-x", r"misspecified $\times$") + "\n")


WORD = {0.005: "Five", 0.01: "Ten", 0.015: "Fifteen"}


def map_table(extra):
    """Exploratory: the affordance map without trials, and the floor of a robot that cannot know its own offset."""
    head = r"\begin{tabular}{@{}llcccccc@{}}\toprule Objects & $\sigma$ & Centre alone & Map alone & UBO & RE-BO + map & Floor & RE-BO + map vs.\ map alone\\\midrule"
    out = []
    for g, name in (("confirm", "unseen"), ("dev", "development")):
        for sc in ("fresh", "same") if g == "confirm" else ("fresh",):
            out.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{sc}}}, {name} objects}}\\")
            for sig, w in WORD.items():
                q = [r for r in extra if (r["group"], r["sigma"], r["scenario"]) == (g, sig, sc)]
                mean = {k: 100 * np.mean([r[k] for r in q]) for k in ("centre", "map_alone", "UBO", "REBO+map")}
                fl = f"{100*np.mean([r['no_register'] for r in q]):.1f}" if sc == "fresh" else "--"
                m, lo, hi, win, n = map_alone.paired(extra, g, sig, sc, "REBO+map")
                out.append(f"& {1000*sig:.0f}\\,mm & {mean['centre']:.1f} & {mean['map_alone']:.1f} & {mean['UBO']:.1f} & {mean['REBO+map']:.1f} & {fl} & {m:+.1f} [{lo:+.1f}, {hi:+.1f}]" + r"\\")
                if g == "confirm" and sc == "fresh":
                    num(f"Floor{w}", fl)
        out.append(r"\midrule" if g == "confirm" else "")
    (PAPER / "tab_map.tex").write_text("\n".join([head, *filter(None, out), r"\bottomrule\end{tabular}"]) + "\n")
    for g, sig, sc in sorted({(r["group"], r["sigma"], r["scenario"]) for r in extra}):
        tag = ("Dev" if g == "dev" else "") + "Map{}" + camel(sc) + WORD[sig]
        q = [r["map_alone"] for r in extra if (r["group"], r["sigma"], r["scenario"]) == (g, sig, sc)]
        m, lo, hi, win, n = map_alone.paired(extra, g, sig, sc, "REBO+map")
        num(tag.format("").replace("Map", "Centre"), f"{100*np.mean([r['centre'] for r in extra if (r['group'], r['sigma'], r['scenario']) == (g, sig, sc)]):.1f}")
        num(tag.format(""), f"{100*np.mean(q):.1f}"), num(tag.format("Gain"), f"{m:+.1f}"), num(tag.format("GainCI"), f"[{lo:+.1f}, {hi:+.1f}]"), num(tag.format("GainWin"), str(win))
    q = [r for r in extra if (r["group"], r["sigma"], r["scenario"]) == ("confirm", 0.01, "fresh")]
    num("WorstFresh", f"{100*max(r['REBO+map'] for r in q):.0f}")
    num("WinFreshUBO", str(sum(r["UBO"] > r["REBO+map"] for r in q)))
    num("CentreAsGood", str(sum(r["centre"] <= r["map_alone"] + 1e-9 for r in q)))
    num("BelowFloor", str(sum(r["REBO+map"] < r["no_register"] for r in q)))


def main():
    stats.aggregate(RAW, ROOT / "results/confirm/objects.csv")
    rows = list(csv.DictReader((ROOT / "results/confirm/objects.csv").open()))
    claims = json.loads((ROOT / "docs/claims.frozen.json").read_text())["claims"]
    res = stats.judge(rows, claims)
    (ROOT / "docs/claims.json").write_text(json.dumps({"claims": [{**c, "verdict": res[c["id"]][5]} for c in claims]}, indent=1) + "\n")
    M, extra = raw("main"), map_alone.compute()
    fig_curves(M, extra), fig_coupling(raw("coupling")), fig_objects(M), fig_example(), tables(res, claims, M, extra), map_table(extra)
    for c in claims:
        m, lo, hi, p, n, _ = res[c["id"]]
        i = camel(c["id"])
        num(f"Eff{i}", f"{100*m:+.1f}"), num(f"CI{i}", f"[{100*lo:+.1f}, {100*hi:+.1f}]"), num(f"P{i}", "<0.001" if p < 0.001 else f"={p:.3f}")
    for s in sorted({r["study"] for r in rows}):
        for (sc, m, b), d in raw(s).items() if not s.startswith("sigma") else ():
            if b == 30:
                num(f"R{camel(s)}{camel(sc)}{camel(m)}", f"{ci(d)[0]:.1f}")
    for r in {(r["study"], r["scenario"], r["method"]) for r in rows if r["study"].startswith("sigma")}:
        v = [float(q["regret"]) for q in rows if (q["study"], q["scenario"], q["method"]) == r]
        num(f"R{camel(r[0])}{camel(r[1])}{camel(r[2])}", f"{100*np.mean(v):.1f}")
    used = {r["object"] for r in rows}
    num("Objects", str(len(used))), num("ConfirmTotal", str(len(CONFIRM))), num("DevTotal", str(len(DEV)))
    num("DevUsed", str(sum((ROOT / f"data/maps/{o}.npz").exists() for o in DEV)))
    num("Runs", f"{sum(len(json.loads(x)['regret']) for p in RAW.glob('*.jsonl') for x in p.open()):,}".replace(",", r"\,"))
    for mm, d in unlimited(sorted(used)).items():
        for sc, (m, x) in d.items():
            num(f"Unl{camel(sc)}{ {5: 'Five', 10: 'Ten', 15: 'Fifteen'}[mm] }", f"{m:.1f}"), num(f"UnlMax{camel(sc)}{ {5: 'Five', 10: 'Ten', 15: 'Fifteen'}[mm] }", f"{x:.0f}")
    acc = []
    for o in sorted(used):
        F, m = np.load(ROOT / f"data/banks/{o}.npz")["F"].ravel(), np.load(ROOT / f"data/maps/{o}.npz")["mean"].ravel()
        acc.append(np.corrcoef(F, m)[0, 1])
    num("MapCorr", f"{np.median(acc):.2f}"), num("MapCorrMin", f"{min(acc):.2f}"), num("MapCorrMax", f"{max(acc):.2f}")
    text = "% generated by experiments/analyse.py; do not edit\n" + "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in sorted(NUM.items()))
    (PAPER / "numbers.tex").write_text(text)
    (ROOT / "results/numbers.sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "\n")
    for i, r in res.items():
        print(f"{i:24s} {100*r[0]:+6.1f} [{100*r[1]:+.1f}, {100*r[2]:+.1f}] p={r[3]:.4f} n={r[4]} {r[5]}")


if __name__ == "__main__":
    main()
