"""Writes docs/ronda2/protocol.lock.json: SHA-256 of everything that round 2 may not change once its confirmation starts."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINNED = ["src/relbo2/*.py", "experiments/round2/*.py", "experiments/round2/*.sh", "data/round2/split.json", "data/round2/prior.json",
          "data/round2/models/*.pkl", "data/round2/banks/*.npz", "data/round2/maps/*.npz", "docs/ronda2/PROTOCOLO.md", "docs/ronda2/claims.frozen.json"]

if __name__ == "__main__":
    lock = ROOT / "docs/ronda2/protocol.lock.json"
    if lock.exists() or (ROOT / "results/round2").exists():
        raise SystemExit("already frozen, or there are results already")
    split = json.loads((ROOT / "data/round2/split.json").read_text())
    early = [n for n in split["confirm"] if (ROOT / f"data/round2/maps/{n}.npz").exists()]
    if early:
        raise SystemExit(f"maps of confirmation objects already exist: {early[:3]}")
    files = sorted(p for g in PINNED for p in ROOT.glob(g) if p.name != "analyse.py")          # figures and wording may still change
    lock.write_text(json.dumps({"sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}, indent=1) + "\n")
    print(len(files), "files pinned")
