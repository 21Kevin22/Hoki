"""PREREG (58): CQBG with ONE privileged input weakened at a time.
A  shape='depth_box'  : each movable bystander's shape (twin collision geometry, fence points, guide points) = an axis-aligned box
                        fitted once (after the wait) to the agent camera's depth points of that object (object <-> pixel by the
                        simulator's segmentation image: still privileged). Position / orientation / physics stay true.
B  physics='default'  : in the twin only, every movable bystander weighs 0.2 kg in total (inertia scaled by the mass ratio,
                        i.e. the true shape with a uniform-density assumption) and all its geoms get MuJoCo's default friction.
E  percept='depth_seg': shape AND position from both cameras' depth + segmentation at every policy query (box; orientation
                        unknown -> identity), physics as B. The twin state of each movable bystander is the perceived box
                        centre (velocity 0); the fences / guide points are the box surface in WORLD coordinates.
Nothing here is used unless one of these params is set (all other conditions are unchanged)."""
import numpy as np
from scipy import ndimage
from stowsafe.libero_env import camera_views, back_project, estimate_table_height

MIN_PTS = 20            # fewer points -> the object is not seen in this frame
KEEP_FRAC = 0.5         # (E) fewer than this share of the most points ever seen -> keep the last box (occlusion by the arm)
MAX_SETTLE = 0.02      # a box that would move > 2 cm with the arm still has no support under it: float it (gravity compensated)
RAISED = 0.03           # lowest seen point more than 3 cm above the table -> the object rests on something: box from that point
MASS = 0.2
FRICTION = np.array([1.0, 0.005, 0.0001])
SOLREF, SOLIMP = [0.02, 1.0], [0.9, 0.95, 0.001, 0.5, 2.0]   # MuJoCo default contact softness (PREREG (58) 補足 3)
FAR = np.array([10.0, 10.0, 0.0])   # (E) never-seen objects: far from the table (as SafeLIBERO parks unused obstacles)


def subtree(m, root):
    out, stack = [], [root]
    while stack:
        b = stack.pop(); out.append(b)
        stack += [c for c in range(m.nbody) if m.body_parentid[c] == b and c != b]
    return out


def largest_cluster(P, vox=0.01):
    """Points of the largest 26-connected cluster of occupied 1 cm voxels (depth / segmentation mismatches at the object's
    outline throw single points far behind the object)."""
    if len(P) == 0:
        return P
    idx = np.floor((P - P.min(0)) / vox).astype(int)
    grid = np.zeros(idx.max(0) + 1, bool); grid[tuple(idx.T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    L = lab[tuple(idx.T)]
    return P[L == np.argmax(np.bincount(L, minlength=n + 1)[1:]) + 1]


def box_surface(lo, hi, spacing=0.01):
    """Points on the surface of the axis-aligned box [lo, hi] (world), ~spacing apart."""
    n = np.maximum(np.ceil((hi - lo) / spacing).astype(int) + 1, 2)
    ax = [np.linspace(lo[i], hi[i], n[i]) for i in range(3)]
    P = []
    for i in range(3):
        j, k = [a for a in range(3) if a != i]
        J, K = np.meshgrid(ax[j], ax[k], indexing="ij")
        for v in (lo[i], hi[i]):
            Q = np.zeros((J.size, 3)); Q[:, i] = v; Q[:, j] = J.ravel(); Q[:, k] = K.ravel(); P.append(Q)
    return np.unique(np.round(np.concatenate(P), 5), axis=0)


class Seen:
    """Per movable-bystander root: world points from depth + element segmentation (geom id -> body -> root)."""
    def __init__(self, env, roots, cams):
        self.env, self.m = env, env.sim.model._model
        self.roots, self.cams = list(roots), cams
        self.geom_root = np.array([self.m.body_rootid[self.m.geom_bodyid[g]] for g in range(self.m.ngeom)])
        self.table_z = None

    def points(self, obs):
        views = {v.name: v for v in camera_views(self.env, obs)}
        if self.table_z is None:                          # 1 cm bin of stowsafe's estimate, refined to the median height in it
            v0 = views["agentview"]; H0, W0 = v0.depth_m.shape
            r0, c0 = np.mgrid[0:H0, 0:W0]
            z0 = back_project(v0, r0.ravel(), c0.ravel())[:, 2]; z0 = z0[np.isfinite(z0)]
            zb = estimate_table_height(v0)
            self.table_z = float(np.median(z0[np.abs(z0 - zb) <= 0.005]))
        out = {r: [] for r in self.roots}
        for cam in self.cams:
            v = views[cam]
            seg = np.ascontiguousarray(obs[f"{cam}_segmentation_element"][..., 0][::-1])   # same orientation as camera_views' depth
            H, W = v.depth_m.shape
            rr, cc = np.mgrid[0:H, 0:W]
            sv = seg.ravel()
            ok = (sv >= 0) & (sv < self.m.ngeom)
            rootpix = np.full(sv.shape, -1); rootpix[ok] = self.geom_root[sv[ok]]
            for r in self.roots:
                sel = ndimage.binary_erosion((rootpix == r).reshape(H, W), np.ones((3, 3), bool)).ravel()   # drop edge pixels
                if sel.any():
                    P = back_project(v, rr.ravel()[sel], cc.ravel()[sel])
                    out[r].append(P[np.all(np.isfinite(P), 1)])
        return {r: largest_cluster(np.concatenate(L)) if L else np.zeros((0, 3)) for r, L in out.items()}

    def box(self, P):
        lo, hi = P.min(0).copy(), P.max(0).copy()
        if lo[2] - self.table_z < RAISED:
            lo[2] = self.table_z
        hi = np.maximum(hi, lo + 0.005)                    # never a flat box
        return lo, hi


class TwinEdit:
    """Edits the twin's MjModel for the movable bystander roots; restore() returns the original arrays (call per episode)."""
    FIELDS = ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_dataid", "geom_rbound", "geom_aabb", "geom_contype",
              "geom_conaffinity", "geom_friction", "body_mass", "body_inertia", "body_ipos", "body_iquat",
              "body_gravcomp", "geom_sameframe", "body_sameframe",
              "body_contype", "body_conaffinity", "geom_solref", "geom_solimp")

    def __init__(self, twin, roots):
        self.m = twin.sim.model._model
        self.twin, self.roots = twin, list(roots)
        self.orig = {f: getattr(self.m, f).copy() for f in self.FIELDS}
        self.orig_disable = int(self.m.opt.disableflags)
        self.sub = {r: subtree(self.m, r) for r in self.roots}
        self.geoms = {r: [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in self.sub[r]
                          and (self.orig["geom_contype"][g] or self.orig["geom_conaffinity"][g])] for r in self.roots}

    def restore(self):
        for f, v in self.orig.items():
            getattr(self.m, f)[...] = v
        self.m.opt.disableflags = self.orig_disable
        self.const()

    def const(self):
        """Recompute the model constants that depend on mass / inertia (body_invweight0, dof_invweight0 -> contact
        softness). Without this the twin keeps the TRUE masses' values after B / E edits (verifier, 2026-12-10).
        Overwrites the twin's data; every rollout resets the twin state first."""
        import mujoco
        mujoco.mj_setConst(self.m, self.twin.sim.data._data)

    def set_box(self, r, lo, hi, pose_of):
        """Replace root r's collision geometry by the world box [lo, hi]; pose_of(body) = (xpos, xmat) the chosen geom's body
        will have in the twin (true pose for A; perceived pose for E). Returns the geom used, or None (no collision geom)."""
        gs = self.geoms[r]
        if not gs:
            return None
        g = gs[0]
        m = self.m
        for k in gs:
            m.geom_contype[k] = 0; m.geom_conaffinity[k] = 0
        c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
        body_xpos, body_xmat = pose_of(int(m.geom_bodyid[g]))
        R = np.asarray(body_xmat).reshape(3, 3)
        m.geom_type[g] = 6                                # mjGEOM_BOX
        m.geom_dataid[g] = -1
        m.geom_size[g] = h
        m.geom_pos[g] = R.T @ (c - body_xpos)
        q = np.zeros(4)
        import mujoco
        mujoco.mju_mat2Quat(q, R.T.ravel())               # box axes = world axes
        m.geom_quat[g] = q
        m.geom_sameframe[g] = 0      # compile-time flag: if set, MuJoCo ignores geom_pos / geom_quat (audit 2026-12-10)
        m.geom_rbound[g] = float(np.linalg.norm(h))
        m.geom_aabb[g] = np.concatenate([np.zeros(3), h])
        m.geom_contype[g] = self.orig["geom_contype"][g] or 1
        m.geom_conaffinity[g] = self.orig["geom_conaffinity"][g] or 1
        self._body_filter(r)
        import mujoco
        m.opt.disableflags = int(m.opt.disableflags) | int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)   # body BVHs are compiled: stale now
        return g

    def hide(self, r):
        """(E) a never-seen object: no collision and gravity-compensated, so it stays where it is put (far away) and never
        counts as moved."""
        for g in self.geoms[r]:
            self.m.geom_contype[g] = 0; self.m.geom_conaffinity[g] = 0
        for b in self.sub[r]:
            self.m.body_gravcomp[b] = 1.0
        self._body_filter(r)

    def _body_filter(self, r):
        """body_contype / body_conaffinity are compile-time ORs of the body's geoms (broadphase filter): keep them in step."""
        m = self.m
        for b in self.sub[r]:
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            m.body_contype[b] = int(np.bitwise_or.reduce([int(m.geom_contype[g]) for g in gs])) if gs else 0
            m.body_conaffinity[b] = int(np.bitwise_or.reduce([int(m.geom_conaffinity[g]) for g in gs])) if gs else 0

    def set_box_physics(self, r, lo, hi):
        """(E) all of root r's mass (0.2 kg) on the root body at its origin (= the box centre), inertia of a uniform box."""
        m, h = self.m, hi - lo
        for b in self.sub[r]:
            m.body_mass[b] = 1e-6; m.body_inertia[b] = 1e-9
        m.body_mass[r] = MASS
        m.body_inertia[r] = MASS / 12.0 * np.array([h[1] ** 2 + h[2] ** 2, h[0] ** 2 + h[2] ** 2, h[0] ** 2 + h[1] ** 2])
        m.body_ipos[r] = 0.0; m.body_iquat[r] = [1.0, 0.0, 0.0, 0.0]
        m.body_sameframe[r] = 0      # 0 = always compute xipos from body_ipos (safe for any ipos)
        for b in self.sub[r]:
            m.body_gravcomp[b] = self.orig["body_gravcomp"][b]

    def set_default_physics(self):
        m = self.m
        for r in self.roots:
            tot = float(sum(self.orig["body_mass"][b] for b in self.sub[r]))
            s = MASS / tot if tot > 0 else 1.0
            for b in self.sub[r]:
                m.body_mass[b] = self.orig["body_mass"][b] * s
                m.body_inertia[b] = self.orig["body_inertia"][b] * s
            for g in range(m.ngeom):
                if m.geom_bodyid[g] in self.sub[r]:
                    m.geom_friction[g] = FRICTION
                    m.geom_solref[g] = SOLREF; m.geom_solimp[g] = SOLIMP
        self.const()


def lift_out(twin, state, geoms, robot_bodies, max_dz=0.05, tol=0.001):
    """Vertical lift (m) per box geom so that it does not start inside anything (e.g. a box_base standing on a stove: the
    box from the table height cuts 1.3 cm into the stove and the twin throws it 5 m; PREREG (58) 補足 3). From `state`, the
    deepest penetration of each box geom; robot contacts are ignored (a gripper cutting into a box is the case to predict);
    of two overlapping boxes only the upper one (higher centre) is lifted. Lift = depth + 0.5 mm if deeper than tol, at most
    max_dz (the caller caps the total over rounds at max_dz too)."""
    twin.sim.set_state_from_flattened(state); twin.sim.forward()
    m, d = twin.sim.model._model, twin.sim.data._data
    gs = set(geoms); deep = {g: 0.0 for g in geoms}
    for k in range(d.ncon):
        c = d.contact[k]; g1, g2 = int(c.geom1), int(c.geom2)
        if m.geom_bodyid[g1] in robot_bodies or m.geom_bodyid[g2] in robot_bodies:
            continue
        if g1 in gs and g2 in gs:
            hit = [g1 if d.geom_xpos[g1][2] >= d.geom_xpos[g2][2] else g2]
        else:
            hit = [g for g in (g1, g2) if g in gs]
        for g in hit:
            deep[g] = max(deep[g], -float(c.dist))
    return {g: (min(max_dz, deep[g] + 0.0005) if deep[g] > tol else 0.0) for g in geoms}


def null_rollout(twin, env, state, roots, grip, n):
    """Twin rollout of n steps with the arm holding still (zero delta, current gripper command) from `state`.
    Returns {root: displacement (3,) after n steps} and the max L1 displacement over the steps (the false-alarm check)."""
    from consequence import sync_internal
    twin.env.timestep = 0; twin.env.done = False
    twin.sim.set_state_from_flattened(state); twin.sim.forward()
    sync_internal(env, twin)
    d = twin.sim.data._data
    p0 = {r: d.xpos[r].copy() for r in roots}
    worst = 0.0
    for _ in range(n):
        twin.step([0.0] * 6 + [float(grip)])
        worst = max([worst] + [float(np.abs(d.xpos[r] - p0[r]).sum()) for r in roots])
    return {r: d.xpos[r] - p0[r] for r in roots}, worst
