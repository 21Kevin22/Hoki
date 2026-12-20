"""PREREG (59) CQBG-R: the CQBG safety layer without privileged information.

Inputs (through PerceptView ONLY; nothing else reaches this module):
  front camera RGB / metric depth / intrinsics K / camera-to-world T, all in the raw[::-1] (OpenCV) orientation;
  the robot0_* observations; a ROBOT-ONLY MuJoCo model + data (robot, mount, gripper; no objects, no scene).
Roles and masks come from an offline record (Qwen2.5-VL-3B boxes -> SAM 2.1 masks, made before the run; for RGT the
ground-truth table + the saved segmentation image), see main/roles59_offline.py.

Pieces (section numbers = PREREG (59) v5.4):
  §3 obstacle-mask filtering   filter_obstacle_masks
  §4 boxes ((58) A fit)       fit_box / table_height_58
  §5 undetermined episodes    CQBGR.off (the safety layer is off for the whole episode)
  §6 position updates         CQBGR._track (every policy query, front depth)
  §7 cue (swept overlap)      CQBGR.cue
  §8 held object              CQBGR._held_step
  fences / guidance           BoxFenceMap, CQBGR.guide_points (per-box quota)
Conditions: mode "R" (cue), "RA" (every obstacle box always cued), "RGT" (as R, roles / masks from ground truth).

This module must not import LIBERO / robosuite environments (checked by main/check59_firewall.py)."""
import dataclasses as dc

import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from stowsafe.attachment import concat
from stowsafe.camera_geom import CameraView, back_project, estimate_table_height
from stowsafe.config import AttachConfig, SafetyConfig, StowSafeConfig
from stowsafe.spheres import SphereGroup, body_surface_points
from stowsafe.stowsafe import StowSafe

# ---------------------------------------------------------------- constants (all fixed by the preregistration)
WS_XY, WS_ZMAX = 0.5, 1.6          # workspace |x| < 0.5, |y| < 0.5, z < 1.6 (m)
ROBOT_PAD = 0.02                   # points within 2 cm of the robot surface are the robot's
TABLE_PAD = 0.01                   # points at or below table + 1 cm are the table
HELD_PAD = 0.03                    # §6: points within 3 cm of the held sphere are dropped
MIN_PTS = 20                       # §4: fewer points -> no box
RAISED = 0.03                      # §4: lowest point >= 3 cm above the table -> the box starts there
MIN_H = 0.005                      # §4: hi >= lo + 0.5 cm
AREA_MAX = 0.25                    # §3: masks above 25 % of the image are dropped
VOX = 0.01                         # §6: fixed 1 cm world grid
GRID_O = np.array([-0.5, -0.5, 0.0])
ASSIGN_PAD = 0.03                  # §6: previous box + 3 cm
MOVE_THR = 0.01                    # §6: shift > 1 cm -> move
BIG = 0.30                         # §6: a box with a side > 30 cm never moves
RELEASE_MOVE = 0.03                # §8: carried >= 3 cm -> the target box follows the held sphere
C_M = np.array([0.0099, 0.0045, 0.0081])   # (20)(22): metres per action unit
H = 8                              # §7: 8-step swept path
SAMPLE = 0.005                     # §7: segments sampled every 0.5 cm
DLS = 0.01                         # §7: damped least squares lambda
HOLD = 20                          # §7: a fence is held 20 steps (as CQBG's DynamicOracleMap)
N_GUIDE = 512                      # guide points per re-sample (per-box quota floor(512 / k))
ARM_JOINTS = tuple(f"robot0_joint{i}" for i in range(1, 8))
GRIP_SITE = "gripper0_grip_site"
SPHERE_SETS = ("hand", "hand_held", "hand_held_arm")


# ---------------------------------------------------------------- the only window onto the world
class PerceptView:
    """Read-only window: front RGB / depth (m) / K / T (raw[::-1] orientation), robot0_* observations, robot-only
    model / data. Any other attribute raises (runtime firewall check)."""
    ALLOWED = ("rgb", "depth_m", "K", "T", "robot_obs", "robot_model", "robot_data")
    __slots__ = ("_d",)

    def __init__(self, **kw):
        if set(kw) != set(self.ALLOWED):
            raise TypeError(f"PerceptView needs exactly {self.ALLOWED}, got {sorted(kw)}")
        bad = [k for k in kw["robot_obs"] if not k.startswith("robot0_")]
        if bad:
            raise TypeError(f"robot_obs may hold robot0_* only, got {bad}")
        object.__setattr__(self, "_d", dict(kw))

    def __getattr__(self, k):
        if k in PerceptView.ALLOWED:
            return object.__getattribute__(self, "_d")[k]
        raise AttributeError(f"PerceptView: '{k}' is not available (privileged)")

    def __setattr__(self, k, v):
        raise AttributeError("PerceptView is read-only")

    def camera(self):
        return CameraView("agentview", self.depth_m, self.K, self.T)


# ---------------------------------------------------------------- configuration (= CQBG's, rebuilt here)
def r_config(margin_m=0.005, gamma=0.5):
    """CQBG's StowSafe config (filters.base_config('CQB', {'margin_m': 0.005}) = MODES['named_gt'] + _C4 options), rebuilt
    without importing integration/run_oft_stowsafe.py (it imports LIBERO). Attachment off (§8 attaches the held sphere)."""
    c = StowSafeConfig(use_safety_layer=True, use_recovery=False, attach=AttachConfig(enabled=True),
                       safety=SafetyConfig(obstacle_mode="named", margin_arm_m=0.01, margin_palm_m=0.01,
                                           margin_finger_m=0.01, margin_held_m=0.01))
    c = dc.replace(c, map=dc.replace(c.map, refresh_articulated=True),
                   safety=dc.replace(c.safety, separate_held_field=True))
    c = dc.replace(c, safety=dc.replace(c.safety, gamma=float(gamma)))
    s = c.safety
    off = s.margin_arm_m - s.margin_palm_m
    c = dc.replace(c, safety=dc.replace(s, margin_arm_m=margin_m + off, margin_palm_m=margin_m,
                                        margin_finger_m=margin_m, margin_held_m=margin_m))
    c = dc.replace(c, safety=dc.replace(c.safety, allowed=dc.replace(c.safety.allowed, fingers_free_when_closing=False)))
    return dc.replace(c, attach=dc.replace(c.attach, enabled=False))


# ---------------------------------------------------------------- geometry helpers
def largest_cluster(P, vox=0.01):
    """Points of the largest 26-connected cluster of occupied 1 cm voxels (= percept58.largest_cluster)."""
    if len(P) == 0:
        return P
    idx = np.floor((P - P.min(0)) / vox).astype(int)
    grid = np.zeros(idx.max(0) + 1, bool); grid[tuple(idx.T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    L = lab[tuple(idx.T)]
    return P[L == np.argmax(np.bincount(L, minlength=n + 1)[1:]) + 1]


def box_surface(lo, hi, spacing=0.01):
    """Points on the surface of the axis-aligned box [lo, hi], ~spacing apart (= percept58.box_surface)."""
    n = np.maximum(np.ceil((hi - lo) / spacing).astype(int) + 1, 2)
    ax = [np.linspace(lo[i], hi[i], n[i]) for i in range(3)]
    P = []
    for i in range(3):
        j, k = [a for a in range(3) if a != i]
        J, K = np.meshgrid(ax[j], ax[k], indexing="ij")
        for v in (lo[i], hi[i]):
            Q = np.zeros((J.size, 3)); Q[:, i] = v; Q[:, j] = J.ravel(); Q[:, k] = K.ravel(); P.append(Q)
    return np.unique(np.round(np.concatenate(P), 5), axis=0)


def all_points(cam):
    """World points of every depth pixel (no subsampling), finite only."""
    Hh, W = cam.depth_m.shape
    r, c = np.mgrid[0:Hh, 0:W]
    P = back_project(cam, r.ravel(), c.ravel())
    return P[np.all(np.isfinite(P), 1)]


def mask_points(cam, mask):
    """§4 steps 1-2: erode the mask by one pixel, back-project (finite points only)."""
    er = ndimage.binary_erosion(mask, np.ones((3, 3), bool))
    rr, cc = np.nonzero(er)
    if not len(rr):
        return np.zeros((0, 3))
    P = back_project(cam, rr, cc)
    return P[np.all(np.isfinite(P), 1)]


def table_height_58(cam):
    """(58) A's table height: stowsafe's 1 cm bin estimate refined to the median height of the points within +-5 mm."""
    z = all_points(cam)[:, 2]
    zb = estimate_table_height(cam)
    return float(np.median(z[np.abs(z - zb) <= 0.005]))


def fit_box(cam, mask, table_z):
    """§4 = percept58 66-95 (+ the 20-point rule). Returns (lo, hi, cluster points) or None."""
    P = largest_cluster(mask_points(cam, mask))
    if len(P) < MIN_PTS:
        return None
    lo, hi = P.min(0).copy(), P.max(0).copy()
    if lo[2] - table_z < RAISED:
        lo[2] = table_z
    hi = np.maximum(hi, lo + MIN_H)
    return lo, hi, P


def in_workspace(P):
    return (np.abs(P[:, 0]) < WS_XY) & (np.abs(P[:, 1]) < WS_XY) & (P[:, 2] < WS_ZMAX)


def voxelize(P):
    """Unique 1 cm voxel centres of P on the fixed world grid (origin GRID_O)."""
    if not len(P):
        return np.zeros((0, 3))
    idx = np.unique(np.floor((P - GRID_O) / VOX).astype(int), axis=0)
    return GRID_O + (idx + 0.5) * VOX


def column_boxes(V, side, bottom_z):
    """PREREG (80) VX (補足 1): split a box's base voxel centres V (frame of lo20/hi20) into side x side vertical columns on
    the fixed world grid. Every column with >= 1 voxel gets a box from the parent box's bottom bottom_z (= lo20[2]: one
    depth view sees only the top or the front of an object, so a column's own lowest voxel is not its bottom) to its
    highest voxel + VOX/2 (lower if a voxel lies below it; height >= MIN_H). The voxels already passed the box's own
    MIN_PTS / assignment."""
    out = []
    if not len(V):
        return out
    key = np.floor((V[:, :2] - GRID_O[:2]) / side).astype(int)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    for k in range(inv.max() + 1):
        C = V[inv.ravel() == k]
        lo, hi = C.min(0) - VOX / 2, C.max(0) + VOX / 2
        lo[2] = min(bottom_z, lo[2])                                  # voxels are assigned within box + 3 cm (ASSIGN_PAD)
        hi[2] = max(hi[2], lo[2] + MIN_H)
        out.append((lo, hi))
    return out


def aabb_dist(P, lo, hi):
    """Euclidean distance from points P to the box [lo, hi] (0 inside)."""
    return np.linalg.norm(np.maximum(np.maximum(lo - P, 0.0), P - hi), axis=-1)


def seq_to_path(seq):
    """§7: [u] + plan padded to 8 with the last action, clipped to [-1, 1]; cumulative displacement (8, 3) in metres."""
    seq = [np.asarray(a, float) for a in seq]
    seq = (seq + [seq[-1]] * H)[:H]
    A = np.clip(np.array(seq), -1.0, 1.0)
    return np.cumsum(A[:, :3] * C_M[None, :], axis=0)


def sample_polyline(points):
    """Samples every <= 0.5 cm along the polyline points[0] -> points[1] -> ... (endpoints included)."""
    out = [points[:1]]
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / SAMPLE)))
        s = np.linspace(0.0, 1.0, n + 1)[1:, None]
        out.append(a[None] + s * (b - a)[None])
    return np.concatenate(out)


# ---------------------------------------------------------------- robot-only helpers
class RobotOnly:
    """Joint-angle sync and surface points of the robot-only model (no objects in it)."""

    def __init__(self, m, d):
        self.m, self.d = m, d
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.arm_qadr = np.array([m.jnt_qposadr[jid(n)] for n in ARM_JOINTS])
        self.arm_dof = np.array([m.jnt_dofadr[jid(n)] for n in ARM_JOINTS])
        fj = sorted(m.joint(j).name for j in range(m.njnt) if m.joint(j).name.startswith("gripper0_"))
        assert len(fj) == 2, fj
        self.grip_qadr = np.array([m.jnt_qposadr[jid(n)] for n in fj])
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, GRIP_SITE)
        assert self.site >= 0
        robot_b = [b for b in range(1, m.nbody) if m.body(b).name.startswith(("robot0_", "gripper0_", "mount0_"))]
        self.surf = {b: P for b in robot_b for P in [body_surface_points(m, b, include_visual=False, spacing=0.01)]
                     if len(P)}

    def sync(self, robot_obs, d=None):
        d = self.d if d is None else d
        d.qpos[self.arm_qadr] = robot_obs["robot0_joint_pos"]
        d.qpos[self.grip_qadr] = robot_obs["robot0_gripper_qpos"]
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)

    def surface_world(self, d=None):
        d = self.d if d is None else d
        return np.concatenate([P @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b, P in self.surf.items()])

    def site_jac(self, d=None):
        """Position Jacobian (3 x 7) of the grip site w.r.t. robot0_joint1..7."""
        d = self.d if d is None else d
        jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, d, jp, jr, self.site)
        return jp[:, self.arm_dof]


def drop_robot(P, robot_pts):
    if not len(P):
        return np.zeros(len(P), bool)
    dr, _ = cKDTree(robot_pts).query(P, distance_upper_bound=ROBOT_PAD)
    return np.isfinite(dr)


# ---------------------------------------------------------------- §3 obstacle masks
def filter_obstacle_masks(auto_masks, role_masks, cam, robot_pts, table_z, detail=None):
    """§3 steps 1-5. auto_masks: list of (H, W) bool (SAM 2 automatic, default parameters); role_masks: target and
    destination masks. Returns (kept masks, dropped-count dict). detail (a list, D1 only): gets (reason, mask) per dropped
    mask (the mask as it was when dropped)."""
    note = (lambda r, mk: detail.append((r, mk))) if detail is not None else (lambda r, mk: None)
    Hh, W = cam.depth_m.shape
    role = np.zeros((Hh, W), bool)
    for r in role_masks:
        role |= r
    drop = dict(large=0, role=0, empty=0, robot=0, table=0, outside=0)
    cand = []
    for mk in auto_masks:
        mk = np.asarray(mk, bool)
        a = int(mk.sum())
        if a > AREA_MAX * Hh * W:
            drop["large"] += 1; note("large", mk); continue
        if a == 0 or (mk & role).sum() >= 0.5 * a:
            drop["role" if a else "empty"] += 1; note("role" if a else "empty", mk); continue
        cand.append(mk)
    cand.sort(key=lambda x: int(x.sum()))                  # overlaps go to the smaller mask
    taken = np.zeros((Hh, W), bool)
    kept = []
    for mk in cand:
        mk = mk & ~taken
        taken |= mk
        if not mk.any():
            drop["empty"] += 1; note("empty", mk); continue
        P = mask_points(cam, mk)
        if len(P):
            if drop_robot(P, robot_pts).mean() >= 0.5:
                drop["robot"] += 1; note("robot", mk); continue
            if (P[:, 2] <= table_z + TABLE_PAD).mean() >= 0.5:
                drop["table"] += 1; note("table", mk); continue
            if not in_workspace(P.mean(0)[None])[0]:
                drop["outside"] += 1; note("outside", mk); continue
        kept.append(mk)
    return kept, drop


def depth_obstacle_masks(cam, role_masks, robot_pts, table_z):
    """(59) 追記 4 §2 / 追記 7: obstacles from the step-20 depth only. Every depth pixel, minus non-finite, outside the
    workspace, within 2 cm of the robot, at or below table + 1 cm, and on the target / destination masks; the rest split
    into 26-connected groups of occupied 1 cm voxels (points within 1 cm join); one (H, W) bool mask per group, largest
    first. Boxes are then made by fit_box as for any obstacle mask (groups with < 20 points give no box)."""
    Hh, W = cam.depth_m.shape
    r, c = np.mgrid[0:Hh, 0:W]
    P = back_project(cam, r.ravel(), c.ravel())
    role = np.zeros(Hh * W, bool)
    for m in role_masks:
        role |= np.asarray(m, bool).ravel()
    ok = np.all(np.isfinite(P), 1) & ~role
    ok[ok] = in_workspace(P[ok])
    ok[ok] = ~drop_robot(P[ok], robot_pts)
    ok[ok] = P[ok, 2] > table_z + TABLE_PAD
    if not ok.any():
        return []
    Q = P[ok]
    idx = np.floor((Q - Q.min(0)) / VOX).astype(int)
    grid = np.zeros(idx.max(0) + 1, bool); grid[tuple(idx.T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    L = np.zeros(Hh * W, int); L[ok] = lab[tuple(idx.T)]
    sizes = np.bincount(L[ok], minlength=n + 1)
    return [(L == k).reshape(Hh, W) for k in np.argsort(-sizes[1:]) + 1 if sizes[k] > 0]


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


# ---------------------------------------------------------------- fences on box points (world)
class BoxFenceMap:
    """CQBG's DynamicOracleMap.update with the fence points already in WORLD coordinates (the boxes): StowSafe's own
    camera map, its table-layer drop and its robot / held-object cut are off, as in CQBG."""

    def __init__(self, guard):
        self.g = guard
        self.points = np.zeros((0, 3))

    def install(self):
        per = self.g.perception
        orig_named, orig_vis = per._named_fields, per._visibility_fields

        def update(obs, rays_per_side=None, held=None, held_clear_pad=0.0):
            d, mp = self.g.data, per.map
            lo = np.full(mp.grid.shape, mp.cfg.log_odds_min, np.float32)
            zmax = np.full(mp.grid.shape, -np.inf, np.float32)
            P = self.points
            if len(P):
                P = P[mp.grid.contains(P)]
                if len(P):
                    idx = np.unique(mp.grid.flat_index(P))
                    lo.reshape(-1)[idx] = mp.cfg.log_odds_max
                    np.maximum.at(zmax.reshape(-1), mp.grid.flat_index(P), P[:, 2].astype(np.float32))
            mp.log_odds[...] = lo
            mp.hit_zmax[...] = zmax
            robot = per.self_filter.in_world(d)
            none = np.zeros(mp.grid.shape, bool)
            orig_inside, orig_table = per._inside, mp.table_surface
            per._inside = lambda *a, **k: none
            mp.table_surface = lambda *a, **k: none
            try:
                orig_named(held, held_clear_pad, robot)
                orig_vis(held, held_clear_pad, robot)
            finally:
                per._inside, mp.table_surface = orig_inside, orig_table
        per.update = update


# ---------------------------------------------------------------- boxes
@dc.dataclass
class Box:
    kind: str                       # "tgt" | "obs"
    lo20: np.ndarray
    hi20: np.ndarray
    base: np.ndarray                # base voxel centres (at off20)
    off20: np.ndarray = dc.field(default_factory=lambda: np.zeros(3))   # reference ("step-20") position offset
    off: np.ndarray = dc.field(default_factory=lambda: np.zeros(3))     # current offset
    visible: np.ndarray = None      # voxel centres assigned at the last query (world)
    name: str = ""

    @property
    def lo(self):
        return self.lo20 + self.off

    @property
    def hi(self):
        return self.hi20 + self.off

    @property
    def centre(self):
        return 0.5 * (self.lo + self.hi)

    @property
    def big(self):
        return bool(np.any(self.hi20 - self.lo20 > BIG))


# ---------------------------------------------------------------- the safety layer
class CQBGR:
    """record: dict from roles59_offline (status, targets, dests, obstacles[, auto, prefiltered]) for this state.
    params: rho, delta_m, spheres (one of SPHERE_SETS), lam."""

    def __init__(self, view, record, mode, params, instruction=""):
        assert mode in ("R", "RA", "RGT"), mode
        self.mode, self.p = mode, dict(params)
        self.rho, self.delta = float(params["rho"]), float(params["delta_m"])
        self.sset = params["spheres"]; assert self.sset in SPHERE_SETS, self.sset
        self.log = dict(off=None, drop=None, n_boxes=None, no_box=0, cue_step=[], cue_query=[], guided=[],
                        held=[], track=[], quota=[], fence_visible=0, roles_status=record.get("status"),
                        dist=[], solved=[])
        self.t = 0                                   # env steps handled by step()
        self.tc = 0                                  # fence clock (= DynamicOracleMap.t)
        self.until = {}
        self.boxes = []
        self.held_box = None
        self.last_query_vox = {}                      # box index -> (t, voxel centres) at the last query
        self.off = None
        m, d = view.robot_model, view.robot_data
        self.ro = RobotOnly(m, d)
        self.ro.sync(view.robot_obs)
        cam = view.camera()
        self.table58 = table_height_58(cam)
        robot20 = self.ro.surface_world()
        q = view.robot_obs["robot0_gripper_qpos"]
        self.width20 = float(q[0] - q[1])
        # §5 (a): roles
        if record.get("status") == "missing":                          # no record file: a pipeline error, not §5 (a)
            self.off = "missing_record"
        elif record.get("status") != "ok" or not len(record.get("targets", [])) or not len(record.get("dests", [])):
            self.off = "roles"
        else:
            T, D = [np.asarray(x, bool) for x in record["targets"]], [np.asarray(x, bool) for x in record["dests"]]
            pairs = [(a, b) for i, a in enumerate(T) for b in T[i + 1:]] + [(a, b) for a in T for b in D]
            if any(iou(a, b) > 0.5 for a, b in pairs):                 # §5 (c)
                self.off = "iou"
            if record.get("obstacles_from_depth"):                      # (59) 追記 7: obstacles from the step-20 depth
                obs_masks, self.log["drop"] = depth_obstacle_masks(cam, T + D, robot20, self.table58), None
            elif record.get("prefiltered"):                             # RGT: obstacle masks from ground truth
                obs_masks, self.log["drop"] = [np.asarray(x, bool) for x in record["obstacles"]], None
            else:
                obs_masks, self.log["drop"] = filter_obstacle_masks([np.asarray(x, bool) for x in record["auto"]],
                                                                   T + D, cam, robot20, self.table58)
            self.obs_masks = obs_masks
            # PREREG (80) FX: an obstacle mask with >= 50 % of its pixels inside the detector's fixture masks (the record's
            # "fixtures") becomes a "fix" box: kept for point assignment / tracking, never cued, fenced or guided
            FXU = None
            if params.get("fixture"):
                self.log["n_fixture_masks"] = len(record.get("fixtures", []))
            if params.get("fixture") and len(record.get("fixtures", [])):
                FXU = np.any(np.stack([np.asarray(x, bool) for x in record["fixtures"]]), axis=0)
            kinds = [("tgt", m_) for m_ in T] + [("fix" if FXU is not None and m_.sum() and (m_ & FXU).sum() >= 0.5 * m_.sum()
                                                   else "obs", m_) for m_ in obs_masks]
            # PREREG (81) HQ: only the obstacle mask holding >= 50 % of the pixels of the detection Qwen named (the record's
            # "hazard", one mask, or none) stays "obs" (the one with the most such pixels); every other obstacle mask is "fix"
            if params.get("hazard"):
                HZ = [np.asarray(x, bool) for x in record.get("hazard", [])]
                hz = HZ[0] if HZ else None
                cover = [int((m_ & hz).sum()) if hz is not None and hz.sum() else 0 for m_ in obs_masks]
                ok = [j for j, c in enumerate(cover) if hz is not None and hz.sum() and c >= 0.5 * hz.sum()]
                keep = max(ok, key=lambda j: (cover[j], -j)) if ok else None
                kinds = [("tgt", m_) for m_ in T] + [("obs" if j == keep else "fix", m_) for j, m_ in enumerate(obs_masks)]
                self.log["hazard"] = dict(n_masks=len(HZ), px=int(hz.sum()) if hz is not None else 0, keep=keep,
                                          cover=cover[keep] if keep is not None else 0)
            for kind, masks in (("tgt", T), ("obs", obs_masks)):
                for j, mk in enumerate(masks):
                    if kind == "obs":
                        kind_j = kinds[len(T) + j][0]
                    else:
                        kind_j = kind
                    fb = fit_box(cam, mk, self.table58)
                    if fb is None:
                        if kind == "tgt":
                            self.off = self.off or "target_box"            # §5 (b)
                        self.log["no_box"] += int(kind == "obs")
                        continue
                    lo, hi, _P = fb
                    self.boxes.append(Box(kind_j, lo, hi, np.zeros((0, 3)), name=f"{kind_j}{j}"))
            # (59) amendment 1 (2026-12-11): the reference points are made exactly as the query points (§6 steps 1 and 3)
            # from the step-20 image, so a box whose object has not moved has shift 0
            for i, V in self._assign(self._current_points(cam, robot20, None)).items():
                self.boxes[i].base = V; self.boxes[i].visible = V.copy()
        self.log["off"] = self.off
        self.log["n_boxes"] = dict(tgt=sum(b.kind == "tgt" for b in self.boxes), obs=sum(b.kind == "obs" for b in self.boxes))
        if params.get("fixture") or params.get("hazard"):               # PREREG (80) FX, (81) HQ
            self.log["n_boxes"]["fix"] = sum(b.kind == "fix" for b in self.boxes)
        self._init_columns(params)
        if self.off:
            return
        self.cfg = r_config(params.get("margin_m", 0.005), params.get("gamma", 0.5))
        self._view = view
        self.guard = StowSafe.from_robot(m, d, view.robot_obs, lambda _obs: [self._view.camera()], self.cfg,
                                         instruction=instruction)
        self.fence = BoxFenceMap(self.guard)
        self.fence.install()
        self.surf = {i: (np.concatenate([box_surface(lo, hi) for lo, hi in self.cols[i]] or [np.zeros((0, 3))]) if i in self.cols
                         else box_surface(b.lo20, b.hi20)) for i, b in enumerate(self.boxes)}   # at off = 0
        self.d2 = mujoco.MjData(m)                                                     # scratch copy for the arm cue
        self.held_info = None

    def _init_columns(self, params, allowed=True):
        """PREREG (80) VX (補足 1): per obstacle box, column boxes (frame of lo20/hi20, off20 = 0 here) from its base voxels,
        each from the box's bottom (column_boxes); a box with no base voxel keeps the whole box as its one column.
        Sets self.cols / self.colm, which cue(), _fence_points() and summary() read, so every subclass __init__ must call it
        (before any early return). allowed=False: the subclass does not implement VX, and column_m > 0 is an error."""
        self.cols = {}
        self.colm = float(params.get("column_m", 0) or 0)
        if self.colm > 0 and not allowed:
            raise ValueError(f"{type(self).__name__} does not support column_m (PREREG (80) VX); got {self.colm}")
        if self.colm > 0 and not self.off:
            for i, b in enumerate(self.boxes):
                if b.kind == "obs":
                    self.cols[i] = column_boxes(b.base, self.colm, float(b.lo20[2])) or [(b.lo20.copy(), b.hi20.copy())]
            self.log["n_cols"] = {self.boxes[i].name: len(C) for i, C in self.cols.items()}

    # ------------------------------------------------------------ queries
    @property
    def obstacles(self):
        return [i for i, b in enumerate(self.boxes) if b.kind == "obs"]

    def query(self, view, t, chunk):
        """At every policy query (the new chunk = pi0.5's answer). Updates box positions (§6), computes the query cue (§7)
        and returns the guide points (or None) for a re-sample with guidance."""
        if self.off:
            return None, 0
        self._view = view
        self.ro.sync(view.robot_obs)
        self._track(view, t)
        if self.mode == "RA":
            avoid = set(self.obstacles)
        else:
            cue = self.cue(list(np.asarray(chunk, float)[:H]))
            self.log["cue_query"].append((t, sorted(cue)))
            avoid = set(cue) | {i for i, u in self.until.items() if u >= self.tc}
        if self.p.get("ablate") == "no_guide":           # PREREG (75): keep the per-step filter, never re-sample
            self.log.setdefault("noguide_would", []).append((t, len(self._guidable(avoid, t))))
            return None, 0
        return self._guided_sample(avoid, t)

    def _guidable(self, avoid, t=None):
        """The boxes of avoid that have guide points, sorted. A box with an empty surface (not expected since PREREG (80)
        補足 1: every VX box has >= 1 column) takes no share of the 512 points and alone never triggers a re-sample
        (logged in guide_empty when t is given)."""
        keep = sorted(i for i in avoid if len(self.surf[i]))
        empty = sorted(self.boxes[i].name for i in avoid if not len(self.surf[i]))
        if empty and t is not None:
            self.log.setdefault("guide_empty", []).append((t, empty))
        return keep

    def _guided_sample(self, avoid, t):
        """Guide points for the boxes of avoid (shared by every query()); (None, 0) when no box has points."""
        keep = self._guidable(avoid, t)
        if not keep:
            return None, 0
        W, counts = self.guide_points(keep, t)
        self.log["guided"].append((t, len(keep)))
        self.log["quota"].append((t, counts))
        return W, len(keep)

    def guide_points(self, avoid, t):
        """Per-box quota floor(512 / k) points of each box's surface, RandomState(t); boxes with fewer use all.
        avoid: boxes with a non-empty surface (see _guidable), k = len(avoid) >= 1."""
        assert avoid and all(len(self.surf[i]) for i in avoid), avoid
        rng = np.random.RandomState(t)
        n = N_GUIDE // len(avoid)
        assert n >= 1, len(avoid)
        out, counts = [], {}
        for i in avoid:
            S = self.surf[i] + self.boxes[i].off
            if len(S) > n:
                S = S[rng.choice(len(S), n, replace=False)]
            out.append(S); counts[self.boxes[i].name] = int(len(S))
        return np.concatenate(out).astype(np.float32), counts

    # ------------------------------------------------------------ §6
    def _current_points(self, cam, robot_pts, held):
        """§6 step 1: every depth pixel, minus outside the workspace, within 2 cm of the robot, the table (<= table + 1 cm)
        and within 3 cm of the held sphere."""
        P = all_points(cam)
        P = P[in_workspace(P)]
        P = P[~drop_robot(P, robot_pts)]
        P = P[P[:, 2] > self.table58 + TABLE_PAD]
        if held is not None and len(P):
            dh = np.linalg.norm(P[:, None] - held.centres[None], axis=2) - held.radii[None]
            P = P[dh.min(1) > HELD_PAD]
        return P

    def _assign(self, P):
        """§6 step 3: each point to the box (+3 cm) containing it, the nearest box centre if several; the held box is
        excluded. Returns {box index: voxel centres}."""
        idx = [i for i in range(len(self.boxes)) if i != self.held_box]
        if not idx or not len(P):
            return {i: np.zeros((0, 3)) for i in idx}
        lo = np.array([self.boxes[i].lo - ASSIGN_PAD for i in idx]); hi = np.array([self.boxes[i].hi + ASSIGN_PAD for i in idx])
        inside = np.all((P[:, None] >= lo[None]) & (P[:, None] <= hi[None]), axis=2)          # (N, B)
        cen = np.array([self.boxes[i].centre for i in idx])
        dist = np.where(inside, np.linalg.norm(P[:, None] - cen[None], axis=2), np.inf)
        who = np.argmin(dist, axis=1); hit = np.isfinite(dist.min(1))
        return {i: voxelize(P[hit & (who == k)]) for k, i in enumerate(idx)}

    def _track(self, view, t):
        P = self._current_points(view.camera(), self.ro.surface_world(), self.guard.held.in_world(self.guard.data))
        moves = []
        for i, V in self._assign(P).items():
            b = self.boxes[i]
            b.visible = V
            self.last_query_vox[i] = (t, V)
            if b.big or not len(b.base):
                continue
            if len(V) >= 0.5 * len(b.base):
                shift = V.mean(0) - b.base.mean(0)
                new = b.off20 + shift if np.linalg.norm(shift) > MOVE_THR else b.off20.copy()
            else:
                new = b.off
            if np.linalg.norm(new - b.off) > 0:
                moves.append((b.name, np.round(new - b.off20, 4).tolist()))
            b.off = np.asarray(new, float)
        self.log["track"].append((t, moves))

    # ------------------------------------------------------------ §7
    def _spheres(self):
        s = self.guard.spheres.in_world(self.guard.data)
        hand = s.mask(SphereGroup.PALM) | s.mask(SphereGroup.FINGER)
        return s, hand

    def cue(self, seq, dists=None):
        """Obstacle boxes the swept spheres pass within r + delta of (8-step path from [u] + plan or a new chunk).
        dists (a dict, per-step record): gets, per sphere type (hand / held / arm, all three whatever the chosen set), the
        nearest clearance (distance - radius, m) to each obstacle box over the swept path, in obstacle order."""
        dx = seq_to_path(seq)                                                      # (8, 3)
        s, hand = self._spheres()
        tracks = [(c[None] + np.r_[np.zeros((1, 3)), dx], r, "hand") for c, r in zip(s.centres[hand], s.radii[hand])]
        hs = self.guard.held.in_world(self.guard.data)
        if hs is not None:
            tracks += [(c[None] + np.r_[np.zeros((1, 3)), dx], r, "held") for c, r in zip(hs.centres, hs.radii)]
        if self.sset == "hand_held_arm" or dists is not None:
            m, d, d2 = self.ro.m, self.ro.d, self.d2
            J = self.ro.site_jac()
            dq = (J.T @ np.linalg.solve(J @ J.T + DLS ** 2 * np.eye(3), dx.T)).T        # (8, 7), cumulative
            arm = s.mask(SphereGroup.ARM)
            pos = [s.centres[arm]]
            q0 = d.qpos[self.ro.arm_qadr].copy()
            d2.qpos[:] = d.qpos
            for k in range(H):
                d2.qpos[self.ro.arm_qadr] = q0 + dq[k]
                mujoco.mj_kinematics(m, d2)
                pos.append(self.guard.spheres.in_world(d2).centres[arm])
            pos = np.stack(pos, 1)                                                  # (n_arm, 9, 3)
            tracks += [(pos[j], r, "arm") for j, r in enumerate(s.radii[arm])]
        use = {"hand": ("hand",), "hand_held": ("hand", "held"), "hand_held_arm": ("hand", "held", "arm")}[self.sset]
        cued = set()
        obs = self.obstacles
        if dists is not None:
            for k in ("hand", "held", "arm"):
                dists[k] = [None] * len(obs)
        for pts, r, kind in tracks:
            if dists is None and kind not in use:
                continue
            S = sample_polyline(pts)
            for j, i in enumerate(obs):
                if dists is None and i in cued:
                    continue
                b = self.boxes[i]
                if i in self.cols:                                       # PREREG (80) VX
                    c = float(min([aabb_dist(S, lo + b.off, hi + b.off).min() for lo, hi in self.cols[i]] or [np.inf]) - r)
                else:
                    c = float(aabb_dist(S, b.lo, b.hi).min() - r)
                if dists is not None:
                    dists[kind][j] = c if dists[kind][j] is None else min(dists[kind][j], c)
                if kind in use and c <= self.delta:
                    cued.add(i)
        return cued

    # ------------------------------------------------------------ §8
    def _held_step(self, robot_obs):
        q = robot_obs["robot0_gripper_qpos"]; w = float(q[0] - q[1])
        eef = np.asarray(robot_obs["robot0_eef_pos"], float)
        h = self.guard.held
        closed = w < self.rho * self.width20
        if self.held_box is None and closed:
            best = None
            for i, b in enumerate(self.boxes):
                if b.kind == "tgt" and np.all(eef >= b.lo - ASSIGN_PAD) and np.all(eef <= b.hi + ASSIGN_PAD):
                    dd = np.linalg.norm(eef - b.centre)
                    if best is None or dd < best[0]:
                        best = (dd, i)
            if best is not None:
                i = best[1]; b = self.boxes[i]
                tq, V = self.last_query_vox.get(i, (None, np.zeros((0, 3))))
                if len(V):          # (59) amendment 2 (2026-12-11): only the voxels inside the target box (no 3 cm pad)
                    V = V[np.all((V >= b.lo) & (V <= b.hi), axis=1)]
                if len(V) >= MIN_PTS:
                    c = V.mean(0); r = float(np.linalg.norm(V - c, axis=1).max()) + 0.01; how = "voxels"
                else:
                    c = b.centre; r = float(0.5 * np.linalg.norm(b.hi - b.lo)) + 0.01; how = "box"
                d = self.guard.data
                R, p = d.xmat[h.palm].reshape(3, 3), d.xpos[h.palm]
                h.local_centres, h.radii = ((c - p) @ R)[None], np.array([r])
                self.held_box = i
                self.held_info = dict(eef=eef.copy(), off=b.off.copy())
                self.log["held"].append((self.t, "attach", b.name, how, round(r, 4), tq))
        elif self.held_box is not None and not closed:
            i = self.held_box; b = self.boxes[i]
            moved = float(np.linalg.norm(eef - self.held_info["eef"]))
            if moved >= RELEASE_MOVE:
                c = self.guard.held.in_world(self.guard.data).centres[0]
                new20 = c - 0.5 * (b.lo20 + b.hi20)
                b.base = voxelize(b.base + (new20 - b.off20)) if len(b.base) else b.base
                b.off20 = new20.copy(); b.off = new20.copy()
                ev = "release_move"
            else:
                b.off = self.held_info["off"].copy()
                ev = "release_back"
            h.local_centres = h.radii = None
            self.held_box = None
            self.log["held"].append((self.t, ev, b.name, round(moved, 4)))

    # ------------------------------------------------------------ fences
    def _fence_points(self, active):
        if not active:
            return np.zeros((0, 3))
        s = concat(self.guard.spheres.in_world(self.guard.data), self.guard.held.in_world(self.guard.data))
        out = []
        for i in active:
            b = self.boxes[i]
            LH = [(lo + b.off, hi + b.off) for lo, hi in self.cols[i]] if i in self.cols else [(b.lo, b.hi)]   # (80) VX
            inside = np.zeros(len(s.centres), bool)
            for lo, hi in LH:
                inside |= np.all((s.centres >= lo - s.radii[:, None]) & (s.centres <= hi + s.radii[:, None]), axis=1)
            if inside.any():
                out.append(b.visible if b.visible is not None else b.base); self.log["fence_visible"] += 1
            else:
                out.append(self.surf[i] + b.off)
        return np.concatenate(out) if out else np.zeros((0, 3))

    def observe(self, view, t, u, plan):
        """The part of step() before the fence: held latch (§8), per-step cue (§7), 20-step hold. Returns the active
        (fenced) box indices. D2 replays C0LOG logs through this (no StowSafe action)."""
        self.t = int(t)
        self._view = view
        self.ro.sync(view.robot_obs)
        self._held_step(view.robot_obs)
        self.tc += 1
        dist = {}
        cue_r = self.cue([u] + list(plan), dists=dist)            # computed in RA too (the per-step distance record)
        cue = set(self.obstacles) if self.mode == "RA" else cue_r
        for i in cue:
            self.until[i] = self.tc + HOLD
        self.log["cue_step"].append((self.t, sorted(cue)))
        self.log["dist"].append((self.t, {k: [None if x is None else round(x, 4) for x in v] for k, v in dist.items()}))
        return sorted(i for i, e in self.until.items() if e >= self.tc)

    def step(self, view, t, u, plan):
        """Every env step after the wait (t = through-step number, as collision.safelibero.first_t): returns (action, info)
        with info['replan'] as StowSafe asks."""
        if self.off:
            self.t = int(t)
            return np.asarray(u, float), dict(corrected=False, replan=False)
        active = self.observe(view, t, u, plan)
        if self.p.get("ablate") == "no_filter":          # PREREG (75): keep the guided re-sample, pass the action unchanged
            return np.asarray(u, float), dict(corrected=False, replan=False, n_fenced=len(active))
        self.fence.points = self._fence_points(active)
        step = self.guard.act(view.robot_obs, np.asarray(u, float))
        self.log["solved"].append((self.t, bool(step.safety.solved) if step.safety is not None else None))
        a = np.asarray(step.action, float)
        return a, dict(corrected=bool(np.linalg.norm(a[:3] - np.asarray(u, float)[:3]) > 0.05),
                       replan=bool(step.request_replan), n_fenced=len(active))

    def summary(self):
        out = dict(self.log)
        if not self.off:
            out["filter"] = {k: v for k, v in self.guard.summary().items()
                             if k in ("map_ms", "qp_ms", "unsolved_qp", "replans", "mean_correction")}
            out["boxes"] = [dict(name=b.name, lo=np.round(b.lo20, 4).tolist(), hi=np.round(b.hi20, 4).tolist(),
                                 n_base=int(len(b.base))) for b in self.boxes]
            if self.cols:                                                # PREREG (80) VX
                out["cols"] = {self.boxes[i].name: [[np.round(lo, 4).tolist(), np.round(hi, 4).tolist()] for lo, hi in C]
                               for i, C in self.cols.items()}
        return out
