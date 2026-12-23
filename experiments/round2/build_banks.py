"""Tabulate the grasp score of the objects of a role, with the simulator of round 1 unchanged.

Usage: build_banks.py SPLIT.json ROLE CACHE OUT SHARD N_SHARDS
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "experiments")]
from relbo.graspsim import GraspSim, decompose  # noqa: E402

if __name__ == "__main__":
    import trimesh

    split, role, cache, out, k, n = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    out.mkdir(parents=True, exist_ok=True)
    for name in json.loads(split.read_text())[role][k::n]:
        dst = out / f"{name}.npz"
        if dst.exists():
            continue
        t0 = time.time()
        try:
            z = np.load(cache / f"{name}.npz")
            parts = decompose(trimesh.Trimesh(z["vertices"], z["faces"], process=True))
            t1 = time.time()
            sim = GraspSim(parts, float(z["extents"][2]))
            F = np.array([[sim.score(a, b) for b in z["v"]] for a in z["u"]], dtype=np.float32)
            np.savez_compressed(dst, u=z["u"], v=z["v"], half=z["half"], F=F, extents=z["extents"], mass=sim.model.body_mass[sim.obj],
                                hulls=len(parts), height=z["height"])
            print(name, F.shape, len(parts), f"{(F > 0).mean():.3f} coacd {t1-t0:.0f}s sim {time.time()-t1:.0f}s", flush=True)
        except Exception as e:                                    # reported, never silently dropped
            print("FAILED", name, type(e).__name__, str(e)[:200], flush=True)
