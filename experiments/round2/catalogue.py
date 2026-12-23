"""Google Scanned Objects in canonical pose. Geometry only: no grasp is simulated here.

Usage: catalogue.py REPO CACHE SHARD N_SHARDS      (REPO: clone of github.com/kevinzakka/mujoco_scanned_objects)
Writes CACHE/<name>.npz with the canonical mesh and a 3 mm height map. The pose rule is that of round 1 (graspsim.canonical).
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "experiments")]
from relbo.affordance import height_map  # noqa: E402
from relbo.graspsim import canonical  # noqa: E402

STEP, INNER, MARGIN = 0.003, 0.010, 0.036        # as in experiments/build_banks.py


def axes(extents):
    half = np.minimum(np.asarray(extents)[:2] / 2 + INNER, 0.120)
    return half, [np.arange(-round((h + MARGIN) / STEP), round((h + MARGIN) / STEP) + 1) * STEP for h in half]


if __name__ == "__main__":
    import trimesh

    repo, cache, k, n = Path(sys.argv[1]) / "models", Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    cache.mkdir(parents=True, exist_ok=True)
    for name in sorted(p.name for p in repo.iterdir())[k::n]:
        dst = cache / f"{name}.npz"
        if dst.exists():
            continue
        t0 = time.time()
        try:
            v, f = [], []
            for line in open(repo / name / "model.obj"):          # geometry only: textures and normals are not needed
                if line.startswith("v "):
                    v.append([float(x) for x in line.split()[1:4]])
                elif line.startswith("f "):
                    f.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
            tmp = cache / f"{name}.tmp.ply"
            trimesh.Trimesh(np.array(v), np.array(f)).export(tmp)
            mesh = canonical(tmp)
            tmp.unlink()
            half, (u, w) = axes(mesh.extents)
            np.savez_compressed(dst, vertices=mesh.vertices.astype(np.float32), faces=mesh.faces.astype(np.int32), extents=mesh.extents,
                                half=half, u=u, v=w, height=height_map(mesh, u, w).astype(np.float32))
            print(name, np.round(mesh.extents, 3), f"{time.time()-t0:.1f}s", flush=True)
        except Exception as e:                                    # reported, never silently dropped
            print("FAILED", name, type(e).__name__, str(e)[:150], flush=True)
