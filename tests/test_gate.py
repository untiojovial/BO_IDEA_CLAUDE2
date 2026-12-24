"""Negative tests of tools/quality_gate.py: each kind of cheating or carelessness has to make the gate FAIL."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import quality_gate as gate  # noqa: E402

GOOD, BAD = "ours", "theirs"
TEX = r"""\documentclass{article}\input{numbers}
\begin{document}
Our method outperforms the rival \claim{win}. In the other case the difference is not significant \negative{tie}.
We ran \Nobjects{} objects \cite{a}. \section{Limitations}\input{extra}
\bibliography{refs}\end{document}"""


def git(root, *a):
    subprocess.run(("git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a), cwd=root, check=True, capture_output=True)


def write(root, path, text):
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text)


def results(root, folder, rows, shift=lambda seed: 0.0, name="raw/a.jsonl", seeds=range(3)):
    """objects.csv, and per-seed data with those means. `shift` is added to the rival in one seed of ALL objects (mean zero)."""
    write(root, f"{folder}/objects.csv", "\n".join(["study,scenario,method,object,regret", *rows]) + "\n")
    cells = {}
    for st, sc, m, o, v in (r.split(",") for r in rows):
        for k in seeds:
            cells.setdefault((st, o, sc, 0.01, k), {})[m] = {"30": float(v) + (shift(k) if m == BAD else 0.0)}
    write(root, f"{folder}/{name}", "".join(json.dumps({"cell": c, "regret": r}) + "\n" for c, r in cells.items()))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A minimal honest paper: 'win' is a real effect on 20 objects, 'tie' is noise around zero."""
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    git(tmp_path, "init", "-q")
    write(tmp_path, "src/code.py", "x = 1\n")
    lock = {"sha256": {"src/code.py": hashlib.sha256(b"x = 1\n").hexdigest()}}
    write(tmp_path, "docs/protocol.lock.json", json.dumps(lock))
    git(tmp_path, "add", "-A"), git(tmp_path, "commit", "-qm", "protocol")
    rows = []
    for i in range(20):
        noise = 0.01 * (-1) ** i
        rows += [f"main,win,{GOOD},o{i},{0.05 + noise}", f"main,win,{BAD},o{i},{0.15 + noise / 2}",
                 f"main,tie,{GOOD},o{i},{0.10 + 5 * noise}", f"main,tie,{BAD},o{i},0.10"]
    results(tmp_path, "results/confirm", rows)
    c = [{"id": k, "study": "main", "scenario": k, "method": GOOD, "rival": BAD, "family": "primary", "verdict": v}
         for k, v in (("win", "superior"), ("tie", "inconclusive"))]
    write(tmp_path, "docs/claims.json", json.dumps({"claims": c}))
    write(tmp_path, "docs/claims.frozen.json", json.dumps({"claims": [{k: v for k, v in x.items() if k != "verdict"} for x in c]}))
    num = r"\newcommand{\Nobjects}{20}" + "\n"
    write(tmp_path, "paper/numbers.tex", num)
    write(tmp_path, "results/numbers.sha256", hashlib.sha256(num.encode()).hexdigest())
    write(tmp_path, "paper/paper.tex", TEX), write(tmp_path, "paper/extra.tex", "Nothing else.\n")
    write(tmp_path, "paper/refs.bib", "@article{a,\n  title={A},\n  doi={10.1/1}\n}\n")
    git(tmp_path, "add", "-A"), git(tmp_path, "commit", "-qm", "results")
    return tmp_path


PAPER = ("protocol", "claims", "wording", "numbers", "references", "hygiene")


def test_an_honest_paper_passes(repo):
    assert {c: gate.judge(getattr(gate, c))[0] for c in PAPER} == dict.fromkeys(PAPER, "PASS")


def edit(repo, path, old, new):
    t = (repo / path).read_text()
    assert old in t
    (repo / path).write_text(t.replace(old, new, 1))


@pytest.mark.parametrize("check,path,old,new", [
    ("claims", "docs/claims.json", '"verdict": "inconclusive"', '"verdict": "superior"'),        # invented superiority
    ("claims", "results/confirm/objects.csv", "main,win,ours,o3,0.04", "main,win,ours,o3,9.04"),  # data no longer support it
    ("claims", "results/confirm/objects.csv", "main,win,theirs,o3", "main,win,theirs,o99"),       # objects do not match
    ("claims", "docs/claims.json", '"rival": "theirs"', '"rival": "ours"'),                        # rival swapped after the freeze
    ("wording", "paper/paper.tex", r"rival \claim{win}", "rival"),                               # untagged superiority
    ("wording", "paper/paper.tex", r"\claim{win}", r"\claim{tie}"),                              # tag of a non-superior claim
    ("wording", "paper/paper.tex", r"\negative{tie}", ""),                                       # hidden negative result
    ("wording", "paper/extra.tex", "Nothing else.", "It is superior to every rival."),           # hidden in an input file
    ("numbers", "paper/numbers.tex", "{20}", "{200}"),                                           # edited by hand
    ("numbers", "paper/paper.tex", r"\Nobjects", r"\Nothers"),                                   # undefined number
    ("references", "paper/paper.tex", r"\cite{a}", r"\cite{a,ghost}"),                           # invented reference
    ("references", "paper/refs.bib", "doi={10.1/1}", "note={none}"),                             # reference without identifier
    ("protocol", "src/code.py", "x = 1", "x = 2"),                                               # code changed after the freeze
    ("hygiene", "paper/extra.tex", "Nothing else.", "someone@" + "gmail.com"),                   # private address
])
def test_the_gate_catches(repo, check, path, old, new):
    edit(repo, path, old, new)
    assert gate.judge(getattr(gate, check))[0] == "FAIL"


def test_a_hypothesis_cannot_be_dropped_after_the_freeze(repo):
    c = json.loads((repo / "docs/claims.json").read_text())["claims"][:1]
    write(repo, "docs/claims.json", json.dumps({"claims": c}))
    assert gate.judge(gate.claims)[0] == "FAIL"


def test_aggregation_rejects_incomplete_cells(tmp_path):
    def row(o, s):
        return json.dumps({"cell": ["main", o, "fresh", 0.01, s], "regret": {"UBO": {"30": 0.1 * (s + 1)}}})
    write(tmp_path, "raw/a.0.jsonl", "\n".join([row("x", 0), row("x", 1), row("y", 0), row("y", 1)]))
    gate.crossed.stats.aggregate(tmp_path / "raw", tmp_path / "o.csv")
    assert (tmp_path / "o.csv").read_text().splitlines()[1] == "main,fresh,UBO,x,0.150000"
    write(tmp_path, "raw/a.0.jsonl", "\n".join([row("x", 0), row("x", 1), row("y", 0)]))
    with pytest.raises(ValueError, match="incomplete"):
        gate.crossed.stats.aggregate(tmp_path / "raw", tmp_path / "o.csv")


def test_false_positive_rate_of_the_verdict():
    """Pure noise, 23 objects: the one-sided p-value alone must stay at its nominal 5 %."""
    import random
    r, k = random.Random(1), 0
    for t in range(200):
        rows = [dict(study="s", scenario="c", method=m, object=str(o), regret=r.expovariate(10)) for o in range(23) for m in "ab"]
        k += gate.crossed.stats.effect(rows, dict(id="t", study="s", scenario="c", method="a", rival="b"), boot=400)[3] < 0.05
    assert k <= 19                                                 # 5 % nominal for the one-sided p-value alone: P(X > 19) < 0.01


def test_results_committed_with_or_before_the_protocol_fail(repo):
    (repo / "docs/protocol.lock.json").rename(repo / "lock")
    git(repo, "checkout", "-q", "--orphan", "late"), git(repo, "add", "-A"), git(repo, "commit", "-qm", "results first")
    (repo / "lock").rename(repo / "docs/protocol.lock.json")
    git(repo, "add", "-A"), git(repo, "commit", "-qm", "protocol later")
    assert gate.protocol()[0] == "FAIL"


@pytest.mark.parametrize("payload,blocks", [({}, True), ({"stop_hook_active": True}, False)])
def test_hook_blocks_once_per_turn(repo, monkeypatch, capsys, payload, blocks):
    import io
    edit(repo, "paper/numbers.tex", "{20}", "{200}")
    monkeypatch.setattr(gate, "CHECKS", [gate.numbers])
    monkeypatch.setattr(sys, "argv", ["quality_gate.py", "--hook"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert gate.main() == 0
    assert ("decision" in json.loads(capsys.readouterr().out)) is blocks


def second_round(repo, ident="next", effect=0.1, shift=lambda seed: 0.0):
    """A second round, frozen and then run, in the same repository."""
    write(repo, "src/two.py", "y = 2\n")
    write(repo, "docs/ronda2/protocol.lock.json", json.dumps({"sha256": {"src/two.py": hashlib.sha256(b"y = 2\n").hexdigest()}}))
    git(repo, "add", "-A"), git(repo, "commit", "--allow-empty", "-qm", "protocol 2")
    rows = []
    for i in range(20):
        rows += [f"two,win,{GOOD},p{i},{0.05 + 0.01 * (-1) ** i}", f"two,win,{BAD},p{i},{0.05 + effect}"]
    results(repo, "results/round2", rows, shift)
    c = {"id": ident, "study": "two", "scenario": "win", "method": GOOD, "rival": BAD, "family": "primary"}
    write(repo, "docs/ronda2/claims.frozen.json", json.dumps({"claims": [c]}))
    write(repo, "docs/ronda2/claims.json", json.dumps({"claims": [{**c, "verdict": "superior"}]}))
    git(repo, "add", "-A"), git(repo, "commit", "--allow-empty", "-qm", "results 2")


def test_a_second_round_is_checked_too(repo):
    second_round(repo)
    assert gate.protocol()[0] == gate.claims()[0] == gate.PASS
    write(repo, "src/two.py", "y = 3\n")
    assert gate.protocol()[0] == gate.FAIL


def test_a_second_round_cannot_invent_its_verdict_or_reuse_names(repo):
    second_round(repo, effect=0.0)
    assert gate.claims()[0] == gate.FAIL


def test_the_rounds_cannot_share_identifiers(repo):
    second_round(repo, ident="win")
    assert gate.claims()[0] == gate.FAIL


def test_results_of_a_second_round_without_protocol(repo):
    write(repo, "results/round2/objects.csv", "study,scenario,method,object,regret\n")
    assert gate.protocol()[0] == gate.FAIL


def test_the_reference_without_trials_is_checked_on_the_second_round(repo):
    item = lambda: next(ok for name, ok in gate.readiness() if "without trials" in name)
    assert not item()
    for ours, ok in ((0.1, True), (0.4, False)):
        rows = [f"two,fresh,{m},o{i},{v}" for i in range(3) for m, v in (("OF-BO", ours), ("map", 0.3), ("network", 0.35), ("centre", 0.5))]
        write(repo, "results/round2/objects.csv", "\n".join(["study,scenario,method,object,regret", *rows]) + "\n")
        assert item() is ok


def test_an_effect_that_depends_on_the_shared_sessions_is_not_a_claim(repo):
    """Same table by object, but the effect changes sign with the session, which all objects share."""
    second_round(repo)
    assert gate.claims()[0] == gate.PASS
    second_round(repo, shift=lambda k: 0.4 * (k - 1))
    status, message = gate.claims()
    assert status == gate.FAIL and "'inconclusive'" in message


def test_the_check_with_own_offsets_can_only_withdraw(repo):
    second_round(repo)
    keep = (repo / "results/round2/objects.csv").read_text()
    for effect, status in ((0.10, gate.PASS), (-0.02, gate.FAIL)):
        rows = [f"two,win,{m},p{i},{v}" for i in range(20) for m, v in ((GOOD, 0.05 + 0.01 * (-1) ** i), (BAD, 0.05 + effect))]
        results(repo, "results/round2", rows, name="independent/two.jsonl")
        write(repo, "results/round2/objects.csv", keep)
        assert gate.claims()[0] == status
    second_round(repo, shift=lambda k: 0.4 * (k - 1))                # and a favourable check does not rescue a claim
    results(repo, "results/round2", [f"two,win,{m},p{i},{v + i / 1e4}" for i in range(20) for m, v in ((GOOD, 0.0), (BAD, 0.5))], name="independent/two.jsonl")
    write(repo, "results/round2/objects.csv", keep)
    assert gate.claims()[0] == gate.FAIL


def test_the_table_must_be_the_mean_of_the_raw_data(repo):
    edit(repo, "results/confirm/objects.csv", "0.06", "0.01")
    assert gate.judge(gate.claims)[0] == gate.FAIL


def test_students_t_without_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    import crossed
    for df in (1.0, 2.5, 4.3, 19.0, 107.6, 2000.0):
        for t in (-3.0, 0.0, 0.4, 1.7, 2.8, 6.0, 12.0):
            assert crossed.student_sf(t, df) == pytest.approx(scipy_stats.t.sf(t, df), rel=1e-8, abs=1e-15)
        assert crossed.student_quantile(0.975, df) == pytest.approx(scipy_stats.t.ppf(0.975, df), rel=1e-8)
