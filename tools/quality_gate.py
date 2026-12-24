#!/usr/bin/env python3
"""Quality gate of the paper. Standard library only (the tests run in .venv or in $RELBO_PYTHON).

  python3 tools/quality_gate.py          full report, exit code 1 if something fails
  python3 tools/quality_gate.py --hook   Claude Code Stop hook: blocks the end of the turn while a check FAILS

What it certifies: that what the paper SAYS is what the frozen experiment SHOWS. What it cannot certify: acceptance in a
first-quartile journal. That is decided by editors and reviewers; the "readiness" list only shows what they usually ask.
"""
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crossed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PASS, FAIL, PEND = "PASS", "FAIL", "PENDING"
ROUNDS = {"round 1": {"lock": "docs/protocol.lock.json", "results": "results/confirm", "claims": "docs/claims.json", "frozen": "docs/claims.frozen.json"},
          "round 2": {"lock": "docs/ronda2/protocol.lock.json", "results": "results/round2", "claims": "docs/ronda2/claims.json",
                      "frozen": "docs/ronda2/claims.frozen.json"}}
SUPERIOR = r"outperform\w*|superior\w*|surpass\w*|\bbeats?\b|better than|improves? (?:on|over|upon)|state[- ]of[- ]the[- ]art"


def sh(*a):
    return subprocess.run(a, cwd=ROOT, capture_output=True, text=True)


def read(p):
    p = ROOT / p
    return p.read_text(encoding="utf-8") if p.exists() else None


def paper():
    """Text of the paper with its \\input files expanded (the generated numbers.tex is checked apart)."""
    tex = read("paper/paper.tex")
    return tex and re.sub(r"\\input\{([\w/.-]+)\}", lambda m: m[0] if m[1].startswith("numbers") else
                          read(f"paper/{m[1].removesuffix('.tex')}.tex") or "", tex)


def library():
    """The user's library is the pinned upstream version, byte for byte, and the engine really uses it."""
    up = json.loads(read("axisforge_bo/UPSTREAM.json"))
    bad = [f for f, h in up["sha256"].items() if hashlib.sha256((ROOT / "axisforge_bo" / f).read_bytes()).hexdigest() != h]
    users = [p for p in ("src/relbo/engine.py", "src/relbo/posthoc.py") if "from axisforge_bo import" in (read(p) or "")]
    ok = not bad and len(users) == 2
    return PASS if ok else FAIL, f"{len(up['sha256'])} files at {up['commit'][:10]}, used by {len(users)} modules" + (f"; CHANGED {bad}" if bad else "")


def tests():
    for py in (os.environ.get("RELBO_PYTHON"), ROOT / ".venv/bin/python", sys.executable):
        if py and Path(py).exists() and subprocess.run([str(py), "-c", "import numpy, scipy, pytest"], capture_output=True).returncode == 0:
            r = sh(str(py), "-m", "pytest", "-q", "tests")
            return PASS if r.returncode == 0 else FAIL, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]
    return PEND, "no Python with numpy, scipy and pytest (create .venv from requirements.txt)"


def _frozen(lock_path, results):
    """(status, message) of one round: its protocol is older than its results and nothing pinned has changed."""
    lock = read(lock_path)
    if lock is None:
        return (FAIL, f"{results} exists without a protocol") if (ROOT / results).exists() else (PEND, "protocol not frozen yet")
    lock = json.loads(lock)
    moved = [f for f, h in lock["sha256"].items() if not (ROOT / f).exists() or hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if moved:
        return FAIL, f"changed after the freeze: {moved}"
    first = sh("git", "log", "--diff-filter=A", "--format=%H", "--", lock_path).stdout.split()
    res = sh("git", "log", "--diff-filter=A", "--format=%H", "--", results).stdout.split()
    if not first:
        return FAIL if (ROOT / results).exists() else PEND, "protocol.lock.json is not committed"
    if res and (res[-1] == first[-1] or sh("git", "merge-base", "--is-ancestor", first[-1], res[-1]).returncode):
        return FAIL, "confirmatory results were committed before (or with) the protocol"
    return PASS, f"frozen in {first[-1][:10]}, {len(lock['sha256'])} pinned files unchanged"


def _started(r):
    return any((ROOT / r[k]).exists() for k in ("lock", "results", "claims"))


def _each(check):
    """Worst status over the rounds that have started (the first one always counts)."""
    out = [(n, *check(r)) for n, r in ROUNDS.items() if n == "round 1" or _started(r)]
    worst = next((s for s in (FAIL, PEND) if s in [o[1] for o in out]), PASS)
    return worst, " | ".join(f"{n}: {m}" for n, _, m in out)


def protocol():
    """The protocol and the code it pins were committed before any confirmatory result, and did not change afterwards."""
    return _each(lambda r: _frozen(r["lock"], r["results"]))


def _rows(r=None):
    p = ROOT / (r or ROUNDS["round 1"])["results"] / "objects.csv"      # one line per study, scenario, method and object
    return list(csv.DictReader(p.open())) if p.exists() else None


def _verdicts(r):
    spec, frozen, rows = read(r["claims"]), read(r["frozen"]), _rows(r)
    if spec is None or rows is None:
        return PEND, "no confirmatory results yet"
    spec, frozen = json.loads(spec)["claims"], json.loads(frozen)["claims"]
    if [{k: v for k, v in c.items() if k != "verdict"} for c in spec] != frozen:
        return FAIL, f"{r['claims']} does not list exactly the hypotheses frozen in {r['frozen']}"
    res = {i: (v, x) for i, (v, _, x, _) in crossed.verdicts(ROOT / r["results"], spec).items()}      # frozen analysis AND the stricter one
    bad = [f"{i}: written '{c.get('verdict')}', data say '{v}' ({100*x[0]:+.1f} [{100*x[1]:+.1f}, {100*x[2]:+.1f}] points)"
           for c in spec for i in [c["id"]] for v, x in [res[i]] if c.get("verdict") != v]
    return FAIL if bad else PASS, "; ".join(bad or (f"{i}={v}" for i, (v, _) in res.items()))


def claims():
    """The registered hypotheses are the frozen ones, and each written verdict is the one the raw table gives."""
    ids = [c["id"] for r in ROUNDS.values() for c in json.loads(read(r["claims"]) or '{"claims": []}')["claims"]]
    if len(ids) != len(set(ids)):
        return FAIL, "the two rounds share claim identifiers"
    return _each(_verdicts)


def wording():
    """Every sentence of the paper that claims superiority carries \\claim{id}, and the data support that id."""
    tex = paper()
    if tex is None:
        return PEND, "no paper yet"
    verdict = {c["id"]: c.get("verdict") for r in ROUNDS.values() for c in json.loads(read(r["claims"]) or '{"claims": []}')["claims"]}
    body = re.sub(r"(?<!\\)%.*", "", tex.split(r"\begin{document}")[-1].split(r"\bibliography")[0])
    bad = []
    for s in re.split(r"(?<=[.?!])\s+", body):
        ids = re.findall(r"\\claim\{([^}]*)\}", s)
        bad += [f"unsupported id {i}" for i in ids if verdict.get(i) != "superior"]
        if re.search(SUPERIOR, s, re.I) and not ids and r"\nonclaim" not in s:
            bad.append("untagged: " + " ".join(s.split())[:90])
    lost = [i for i, v in verdict.items() if v != "superior" and rf"\negative{{{i}}}" not in tex]
    bad += [f"unfavourable result not reported: {i}" for i in lost]
    return FAIL if bad else PASS, "; ".join(bad[:6]) or f"{len(verdict)} claims tagged or reported as negative"


def numbers():
    """The files of numbers are what the results generate, and every macro used in the paper exists."""
    tex, pairs = paper(), [("paper/numbers.tex", "results/numbers.sha256"), ("paper/numbers_two.tex", "results/numbers_two.sha256")]
    if tex is None:
        return PEND, "no paper yet"
    have = set()
    for k, (f, h) in enumerate(pairs):
        num, gen = read(f), read(h)
        if num is None and gen is None:
            if k == 0:
                return PEND, "experiments/analyse.py has not been run yet"
            continue
        if num is None or gen is None or hashlib.sha256(num.encode()).hexdigest() != gen.strip():
            return FAIL, f"{f} is missing or was edited by hand (run the analysis)"
        have |= set(re.findall(r"\\newcommand\{\\(N[A-Za-z]+)\}", num))
    miss = sorted(set(re.findall(r"\\(N[A-Za-z]+)", tex)) - have)
    return FAIL if miss else PASS, f"undefined: {miss}" if miss else f"{len(have)} generated numbers"


def references():
    tex, bib = paper(), read("paper/refs.bib")
    if tex is None or bib is None:
        return PEND, "no paper yet"
    keys = {k.strip() for g in re.findall(r"\\cite\w*(?:\[[^\]]*\])*\{([^}]*)\}", tex) for k in g.split(",")}
    items = dict(re.findall(r"@\w+\{([^,\s]+),(.*?)\n\}", bib, re.S))
    miss = sorted(keys - items.keys())
    nolink = sorted(k for k in keys & items.keys() if not re.search(r"\b(doi|url|eprint)\s*=", items[k]))
    return FAIL if miss or nolink else PASS, f"missing {miss} without identifier {nolink}" if miss or nolink else f"{len(keys)} references with DOI, arXiv or URL"


def hygiene():
    """No private address and no copyleft third-party source in the tree."""
    files = [ROOT / f for f in sh("git", "ls-files", "-co", "--exclude-standard").stdout.split("\n") if f]
    text = {f: f.read_text(errors="ignore") for f in files if f.suffix in {".py", ".md", ".tex", ".bib", ".json", ".cpp", ".hpp", ".h"}}
    mail = [str(f.relative_to(ROOT)) for f, t in text.items() if re.search(r"[\w.]+@(?:gmail|hotmail|outlook)\.", t)]
    gpl = [str(f.relative_to(ROOT)) for f, t in text.items() if "GNU Affero General Public License" in t and f.name != "quality_gate.py"]
    return FAIL if mail or gpl else PASS, f"mail {mail} copyleft {gpl}" if mail or gpl else f"{len(text)} text files"


def readiness():
    """What reviewers of a first-quartile robotics journal usually ask for. Informative: it never blocks."""
    rows, tex = _rows() or [], paper() or ""
    obj, met = {r["object"] for r in rows}, {r["method"] for r in rows}
    two = _rows(ROUNDS["round 2"]) or []                  # the references without trials were confirmatory only in the second round
    cell = {m: [float(r["regret"]) for r in two if (r["study"], r["scenario"], r["method"]) == ("two", "fresh", m)] for m in ("OF-BO", "map", "network", "centre")}
    lower = all(cell.values()) and all(sum(cell["OF-BO"]) < sum(cell[m]) for m in ("map", "network", "centre"))
    return [("at least 15 unseen objects", len(obj) >= 15), ("original code of the rival (BayesOpt)", any("BayesOpt" in m for m in met)),
            ("re-implementation of UBO", "UBO" in met), ("ablation of each component", "REBO+map-noreg" in met),
            ("sensitivity to a wrong noise model", any(r["study"].startswith("misspecified") for r in rows)),
            ("lower mean regret than the references without trials (fresh, 10 mm, second round)", bool(lower)),
            ("limitations section", bool(re.search(r"\\section\*?\{[^}]*[Ll]imitation", tex))),
            ("validation on a real robot", "REAL_ROBOT_DATA" in tex), ("independent human review", (ROOT / "docs/REVISION_EXTERNA.md").exists())]


CHECKS = [library, tests, protocol, claims, wording, numbers, references, hygiene]


def judge(check):
    try:
        return check()
    except Exception as e:  # noqa: BLE001 - a broken check is a failed check
        return FAIL, f"{type(e).__name__}: {e}"


def main():
    hook = "--hook" in sys.argv
    payload = {}
    if hook and not sys.stdin.isatty():
        try:
            payload = json.loads(sys.stdin.read() or "{}")
        except ValueError:
            pass
    res = [(c.__name__, *judge(c)) for c in CHECKS]
    fails, ready = [r for r in res if r[1] == FAIL], readiness()
    missing = [n for n, ok in ready if not ok]
    if hook:
        head = f"Quality gate: {sum(r[1] == PASS for r in res)} ok, {len(fails)} failed, {sum(r[1] == PEND for r in res)} pending. It does not certify Q1; still missing: {', '.join(missing) or 'nothing on the list'}."
        out = {"systemMessage": head}
        if fails and not payload.get("stop_hook_active"):       # block once per turn, never in a loop
            out.update(decision="block", reason=head + "\n" + "\n".join(f"- {n}: {d}" for n, _, d in fails))
        print(json.dumps(out))
        return 0
    for n, s, d in res:
        print(f"{s:8s}{n:12s}{d}")
    print("\nReadiness for a first-quartile journal (informative, no guarantee of acceptance)")
    for n, ok in ready:
        print(f"  [{'x' if ok else ' '}] {n}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
