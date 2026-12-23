"""Which objects take part, and in which role. Geometry only; written before simulating a single grasp.

1. Fit: minor horizontal extent <= 110 mm (the jaws open 120 mm) and height >= 15 mm.
2. No near-duplicates: two objects are linked if their extents differ by less than 8% and their height maps by less than 12% of their
   volume in the best of the four symmetric orientations. One object is kept per connected group, so that no object of the
   test is a repainted copy of a training object.
3. Seeded draw: training (map networks and learned prior), development (choices about the method), confirmation.

Usage: split.py CACHE OUT.json N_TRAIN N_DEV N_CONFIRM
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

SEED, MAX_WIDTH, MIN_HEIGHT, SAME_SIZE, SAME_SHAPE = 20261224, 0.110, 0.015, 0.08, 0.12


def common(H, shape):
    """Centre a height map in a frame of the given odd shape."""
    out = np.zeros(shape, np.float32)
    a, b = [(s - h) // 2 for s, h in zip(shape, H.shape)]
    out[a:a + H.shape[0], b:b + H.shape[1]] = H
    return out


def difference(A, B):
    shape = tuple(max(a, b) for a, b in zip(A.shape, B.shape))
    A, B = common(A, shape), common(B, shape)
    vol = np.maximum(A, B).sum()
    return min(np.abs(A - C).sum() / vol for C in (B, B[::-1], B[:, ::-1], B[::-1, ::-1]))


def groups(names, ext, H):
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(names)):
        for j in np.flatnonzero((np.abs(ext[i + 1:] / ext[i] - 1) < SAME_SIZE).all(1)) + i + 1:
            if find(i) != find(j) and difference(H[i], H[j]) < SAME_SHAPE:
                parent[find(j)] = find(i)
    out = {}
    for i, n in enumerate(names):
        out.setdefault(find(i), []).append(n)
    return list(out.values())


if __name__ == "__main__":
    cache, out, sizes = Path(sys.argv[1]), Path(sys.argv[2]), [int(x) for x in sys.argv[3:6]]
    if out.exists():
        raise SystemExit("the split is drawn once")
    data = {p.stem: np.load(p) for p in sorted(cache.glob("*.npz"))}
    ext = {n: z["extents"] for n, z in data.items()}
    fit = [n for n in sorted(ext) if min(ext[n][:2]) <= MAX_WIDTH and ext[n][2] >= MIN_HEIGHT]
    G = groups(fit, np.stack([ext[n] for n in fit]), [data[n]["height"] for n in fit])
    rng = random.Random(SEED)
    keep = sorted(rng.choice(sorted(g)) for g in G)
    rng.shuffle(keep)
    print(len(ext), "objects,", len(fit), "fit,", len(G), "distinct; largest groups", sorted(map(len, G))[-6:])
    a, b, c = sizes
    if a + b + c > len(keep):
        raise SystemExit("not enough objects")
    roles = {"train": sorted(keep[:a]), "dev": sorted(keep[a:a + b]), "confirm": sorted(keep[a + b:a + b + c]), "unused": sorted(keep[a + b + c:])}
    out.write_text(json.dumps({"seed": SEED, "distinct": len(G), "fit": len(fit), "total": len(ext), **roles}, indent=1) + "\n")
