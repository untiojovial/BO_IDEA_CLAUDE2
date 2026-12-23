#!/usr/bin/env python3
"""Write docs/protocol.lock.json: SHA-256 of everything that decides the confirmatory result. Refuses to run twice."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINNED = ["axisforge_bo/*.py", "src/relbo/*.py", "experiments/study.py", "experiments/bayesopt_bridge.py", "experiments/objects.py",
          "experiments/build_banks.py", "experiments/build_maps.py", "experiments/run_confirm.sh", "tools/stats.py",
          "docs/PROTOCOLO.md", "docs/claims.frozen.json", "data/banks/*.npz", "data/maps/*.npz"]

if __name__ == "__main__":
    out = ROOT / "docs/protocol.lock.json"
    if out.exists() or (ROOT / "results/confirm").exists():
        raise SystemExit("already frozen, or confirmatory results exist")
    files = sorted({p for g in PINNED for p in ROOT.glob(g)})
    sha = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    out.write_text(json.dumps({"sha256": sha}, indent=1) + "\n")
    print(len(sha), "files pinned")
