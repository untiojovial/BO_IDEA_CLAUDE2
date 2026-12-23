"""Tabulate the grasp score on a regular grid of contact offsets. Usage: build_banks.py SHARD N_SHARDS OUT CACHE"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from objects import ALL  # noqa: E402
from relbo.graspsim import GraspSim, canonical, decompose, fetch  # noqa: E402

STEP, INNER, MARGIN = 0.003, 0.010, 0.036       # grid step; workspace beyond the object; bank beyond the workspace

if __name__ == "__main__":
    shard, n, out, cache = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    for name in ALL[shard::n]:
        dst = out / f"{name}.npz"
        if dst.exists():
            continue
        t0 = time.time()
        try:
            mesh = canonical(fetch(name, cache))
            hulls = cache / f"{name}.hulls.npz"
            if hulls.exists():
                z = np.load(hulls)
                parts = [(z[f"v{i}"], z[f"f{i}"]) for i in range(len(z.files) // 2)]
            else:
                parts = decompose(mesh)
                np.savez(hulls, **{f"v{i}": p[0] for i, p in enumerate(parts)}, **{f"f{i}": p[1] for i, p in enumerate(parts)})
            half = np.minimum(mesh.extents[:2] / 2 + INNER, 0.120)
            axes = [np.arange(-round((h + MARGIN) / STEP), round((h + MARGIN) / STEP) + 1) * STEP for h in half]
            sim = GraspSim(parts, float(mesh.bounds[1][2]))
            F = np.array([[sim.score(u, v) for v in axes[1]] for u in axes[0]], dtype=np.float32)
            np.savez_compressed(dst, u=axes[0], v=axes[1], half=half, F=F, extents=mesh.extents,
                                mass=sim.model.body_mass[sim.obj], hulls=len(parts))
            print(name, F.shape, f"{time.time() - t0:.0f}s", flush=True)
        except Exception as e:                                  # reported, never silently dropped
            print("FAILED", name, type(e).__name__, str(e)[:200], flush=True)
