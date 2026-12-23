"""Top-down parallel-jaw grasps on YCB meshes in MuJoCo.

One simulation maps a planar contact offset (u, v), in metres in the object frame, to a score in [0, 1]:
0 if the open gripper collides or the object is not lifted, otherwise the fraction of a shaking test of
growing amplitude that the grasp survives. The score is a deterministic function of (u, v).
"""
import io
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://ycb-benchmarks.s3.amazonaws.com/data/google/{}_google_16k.tgz"
FINGER = (0.010, 0.004, 0.0225)      # half sizes: width along v, thickness along u, height
OPENING = 0.120                      # jaw opening between inner finger faces (wide-stroke parallel gripper)
FORCE = 25.0                         # N, each jaw
DEPTH = 0.040                        # fingertips reach this far below the top of the object
DENSITY, MASS_RANGE = 400.0, (0.05, 0.6)
T_CLOSE, T_LIFT, T_SHAKE = 0.35, 0.35, 1.5


def fetch(name, cache):
    """Download one YCB mesh (non-textured, 16k faces) and return its local path."""
    out = Path(cache) / f"{name}.ply"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        blob = urllib.request.urlopen(URL.format(name), timeout=60).read()
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            member = f"{name}/google_16k/nontextured.ply"
            out.write_bytes(tar.extractfile(member).read())
    return out


def canonical(path):
    """Mesh resting on z=0 in its most probable stable pose, minor horizontal axis along u, centred."""
    import trimesh

    mesh = trimesh.load(path, force="mesh")
    hull = mesh.convex_hull
    poses, probs = trimesh.poses.compute_stable_poses(hull, n_samples=1)
    mesh.apply_transform(poses[int(np.argmax(probs))])
    xy = np.asarray(mesh.convex_hull.vertices)[:, :2]
    best = None
    for a in np.deg2rad(np.arange(0, 180, 1.0)):
        w = np.ptp(xy @ np.array([np.cos(a), np.sin(a)]))
        if best is None or w < best[0]:
            best = (w, a)
    a = -best[1]
    rot = np.eye(4)
    rot[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    mesh.apply_transform(rot)
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    return mesh


def decompose(mesh, max_hulls=14, seed=0):
    import coacd

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.06, max_convex_hull=max_hulls,
                            seed=seed, preprocess_resolution=40, mcts_iterations=80)
    return [(np.asarray(v), np.asarray(f)) for v, f in parts]


def build(parts, height, mass, friction=0.6):
    """Compiled model. Joints: hand x, y, z; one closing joint per jaw; free object."""
    import mujoco

    fmt = lambda a: " ".join(f"{x:.6g}" for x in np.ravel(a))
    assets = "".join(f'<mesh name="p{i}" vertex="{fmt(v)}"/>' for i, (v, _) in enumerate(parts))
    geoms = "".join(f'<geom type="mesh" mesh="p{i}" density="{DENSITY}" friction="{friction} 0.005 0.0001"/>'
                    for i in range(len(parts)))
    tip = max(0.004, height - DEPTH)
    zc = tip + FINGER[2]
    fx = OPENING / 2 + FINGER[1]
    jaw = "".join(
        f'<body name="jaw{s}" pos="{(1 if s else -1) * fx} 0 0">'
        f'<joint name="j{s}" type="slide" axis="{-1 if s else 1} 0 0" range="0 {OPENING / 2}" limited="true" damping="20"/>'
        f'<geom name="f{s}" type="box" size="{FINGER[1]} {FINGER[0]} {FINGER[2]}" mass="0.08" '
        f'friction="{friction} 0.005 0.0001" solref="0.004 1"/></body>' for s in (0, 1))
    xml = f"""<mujoco><compiler inertiafromgeom="true" balanceinertia="true"/>
<option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
<asset>{assets}</asset><worldbody>
<geom name="table" type="plane" size="1 1 0.1" friction="{friction} 0.005 0.0001"/>
<body name="hand" pos="0 0 {zc}">
<joint name="hx" type="slide" axis="1 0 0" damping="50"/><joint name="hy" type="slide" axis="0 1 0" damping="50"/>
<joint name="hz" type="slide" axis="0 0 1" damping="50"/>
<geom name="palm" type="box" size="0.05 0.012 0.01" pos="0 0 {FINGER[2] + 0.02 + 0.01}" mass="0.5"/>{jaw}</body>
<body name="obj" pos="0 0 0.0005"><freejoint name="free"/>{geoms}</body></worldbody>
<equality><joint joint1="j0" joint2="j1" polycoef="0 1 0 0 0" solref="0.004 1"/></equality>
<actuator><position joint="hx" kp="20000" kv="400"/><position joint="hy" kp="20000" kv="400"/>
<position joint="hz" kp="20000" kv="400"/><motor joint="j0"/><motor joint="j1"/></actuator></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    b = model.body("obj").id
    scale = np.clip(model.body_mass[b], *MASS_RANGE) / model.body_mass[b]
    if mass is not None:
        scale = mass / model.body_mass[b]
    model.body_mass[b] *= scale
    model.body_inertia[b] *= scale
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


class GraspSim:
    def __init__(self, parts, height, mass=None):
        import mujoco

        self.mj, self.model = mujoco, build(parts, height, mass)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.obj = m.body("obj").id
        self.hand = {m.geom(n).id for n in ("f0", "f1", "palm")}
        self.free = m.jnt_qposadr[m.joint("free").id]

    def _advance(self, seconds):
        self.mj.mj_step(self.model, self.data, nstep=int(round(seconds / self.model.opt.timestep)))

    def score(self, u, v):
        mj, m, d = self.mj, self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[0], d.qpos[1] = u, v
        mj.mj_forward(m, d)
        for c in d.contact:
            g = {int(c.geom1), int(c.geom2)}
            if g & self.hand and c.dist < -5e-4:
                return 0.0
        d.ctrl[:] = [u, v, 0, FORCE, FORCE]
        self._advance(T_CLOSE)
        for k in range(1, 8):                                  # smooth lift by 10 cm
            d.ctrl[2] = 0.10 * k / 7
            self._advance(T_LIFT / 7)
        if d.qpos[self.free + 2] < 0.05:
            return 0.0
        rel0 = d.qpos[self.free:self.free + 3] - np.array([d.qpos[0], d.qpos[1], d.qpos[2]])
        n = int(T_SHAKE / 0.01)
        for k in range(n):                                     # amplitude grows linearly; three axes
            t = (k + 1) / n
            a, w = 0.05 * t, 2 * np.pi * 5 * T_SHAKE * t
            d.ctrl[0], d.ctrl[1] = u + a * np.sin(w), v + a * np.sin(1.31 * w)
            d.ctrl[2] = 0.10 + 0.6 * a * np.sin(0.77 * w)
            self._advance(0.01)
            rel = d.qpos[self.free:self.free + 3] - np.array([d.qpos[0], d.qpos[1], d.qpos[2]])
            if np.linalg.norm(rel - rel0) > 0.03 or not np.isfinite(rel).all():
                return max(k / n, 0.02)
        return 1.0
