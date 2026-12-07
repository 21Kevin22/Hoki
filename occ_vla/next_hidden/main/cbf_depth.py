"""Chapter-5 point-cloud CBF, ported from the OpenVLA-OFT evaluation script to this project's pi0.5 closed loop
(PREREG draft PREREG_liberoocc_pi05_draft.md, condition CBF). Source of truth: adam's
Hoki/occ_vla/scripts/run_libero_occluded_oracle_headroom.py (md5 9e09b0cce65de6187724181aa628be84) run with the ch5
production flags `--conditions proactive_avoidance_depth --depth-row-flip-fix --cbf-exec-mode exec
--cbf-exclude-task-bodies` (paper_draft_view2026_cameraready_v2.md: final runs = queue_cbfdepth/jobs_v11.txt).
That configuration means, line for line in the source:
  cloud   : agentview depth (metric, get_real_depth_map) + instance segmentation, both row-flipped
            (DEPTH_ROW_FLIP_FIX), sampled every `stride` px, back-projected with inv(get_camera_transform_matrix);
            dropped: robot pixels (hide/reveal ids), obj_of_interest pixels (hide/reveal ids), task-body pixels
            (obj_of_interest, goal-predicate arguments,
            initial supports of obj_of_interest: cbf_task_body_seg_ids + instance-name ids, CBF_EXCLUDE_FIX implied),
            depth <= 1e-4 m or >= 1.2 m, and points within 0.02 m above the support plane (z mode of the first cloud
            of the episode, 5 mm bins + 2.5 mm).
  filter  : every executed step (CBF_EXEC_MODE == "exec"), current eef, fresh cloud:
            p' = eef + 0.05 a_xyz ; d = min ||P - p'|| - 0.01 ; if d < m (0.04):
            n = (p' - P_near)/|.| ; a_xyz += max(0, k (m - d) - a_xyz.n) n   (k = 2.0)
            rotation and gripper untouched; no clipping (as in the source).
The only change for pi0.5 is the render size: openpi's LIBERO client renders 256 px (ch5 rendered at OFT's 224), so
the default stride is 7 (~6 x 256/224: same angular spacing). Timing difference (no expected effect): the source computed
robot ids per episode right after set_init_state (before the wait) and target ids once per task on the default reset
placement; the port computes both per episode after the wait (instance-name ids cover the hide/reveal target ids either
way; the robot pose is the same). Known property of the ch5 design, kept: only the eef point is protected, so the gripper
or arm links can still touch an obstacle while h >= 0 (seen in main/smoke_liberoocc_episode.py). `stride` is a parameter; the unit test checks the
port against a verbatim copy of the source at the source's own settings."""
import numpy as np
from robosuite.utils.camera_utils import get_camera_transform_matrix, get_real_depth_map

SEG_KEY = "agentview_segmentation_instance"
DEPTH_KEY = "agentview_depth"
MARGIN, GAIN, STEP_M, POINT_R = 0.04, 2.0, 0.05, 0.01          # ch5 / source values (m, -, m per unit action, m)
MAX_RANGE, TABLE_CLEARANCE = 1.2, 0.02


def geoms_by_substring(sim, subs):
    """Source `geom_ids_for_body_substring`."""
    return [g for g in range(sim.model.ngeom)
            if any(s in (sim.model.body_id2name(sim.model.geom_bodyid[g]) or "").lower() for s in subs)]


def hide_reveal_ids(env, sim, geoms):
    """Source `find_segmentation_ids_for_bodies`: seg values whose pixel count drops below 10 % when `geoms`
    are made invisible."""
    if not geoms:
        return set()
    seg0 = env.env._get_observations(force_update=True)[SEG_KEY][::-1, ::-1, 0].copy()
    c0 = {int(v): int((seg0 == v).sum()) for v in np.unique(seg0)}
    alpha = sim.model.geom_rgba[geoms, 3].copy()
    sim.model.geom_rgba[geoms, 3] = 0.0; sim.forward()
    seg1 = env.env._get_observations(force_update=True)[SEG_KEY][::-1, ::-1, 0].copy()
    sim.model.geom_rgba[geoms, 3] = alpha; sim.forward()
    c1 = {int(v): int((seg1 == v).sum()) for v in np.unique(seg1)}
    return {v for v, c in c0.items() if v != 0 and c1.get(v, 0) < 0.1 * c}


def robot_seg_ids(env, sim):
    return hide_reveal_ids(env, sim, geoms_by_substring(sim, ("robot", "panda", "gripper", "mount")))


def task_body_seg_ids(env, target_names):
    """Source `cbf_task_body_seg_ids` + the CBF_EXCLUDE_FIX instance-name ids (seg value = instance index + 1)."""
    inst = list(env.env.model.instances_to_ids.keys())
    prob = getattr(env.env, "parsed_problem", {}) or {}
    names = set(target_names)
    for st in prob.get("goal_state", []):
        names.update(a for a in st[1:] if isinstance(a, str))
    for st in prob.get("initial_state", []):
        if len(st) == 3 and st[0] in ("on", "in") and st[1] in target_names:
            names.add(st[2])
    out = {}
    for n in names:
        owners = [i for i in inst if n == i or n.startswith(i + "_")]
        if owners:
            o = max(owners, key=len); out[o] = inst.index(o) + 1
    ids = set(out.values()) | {inst.index(n) + 1 for n in target_names if n in inst}
    return ids, out


def cloud(depth_raw, seg, sim, cam2world, exclude_ids, stride, table_z=None):
    """One step's obstacle cloud. `table_z` is a one-element list holding the episode's support-plane height
    (None until the first non-empty cloud, then fixed for the episode, as in the source)."""
    depth_raw = np.asarray(depth_raw)
    if depth_raw.ndim == 3:
        depth_raw = depth_raw[..., 0]
    depth_m = get_real_depth_map(sim, np.clip(depth_raw, 0.0, 1.0))
    seg = np.asarray(seg).squeeze()
    depth_m, seg = depth_m[::-1], seg[::-1]                                    # DEPTH_ROW_FLIP_FIX
    h, w = depth_m.shape[:2]
    rr, cc = np.meshgrid(np.arange(0, h, stride), np.arange(0, w, stride), indexing="ij")
    seg_sub, depth_sub = seg[rr, cc], depth_m[rr, cc]
    keep = ~np.isin(seg_sub, list(exclude_ids)) & (depth_sub > 1e-4) & (depth_sub < MAX_RANGE)
    if not np.any(keep):
        return np.zeros((0, 3))
    z = depth_sub[keep].astype(float)
    cam = np.stack([cc[keep].astype(float) * z, rr[keep].astype(float) * z, z, np.ones_like(z)], axis=-1)
    pts = (cam2world @ cam.T).T[:, :3]
    if table_z is not None and len(pts):
        if table_z[0] is None:
            hist, e = np.histogram(pts[:, 2], bins=np.arange(pts[:, 2].min(), pts[:, 2].max() + 0.01, 0.005))
            table_z[0] = float(e[int(np.argmax(hist))] + 0.0025)
        pts = pts[pts[:, 2] > table_z[0] + TABLE_CLEARANCE]
    return pts


def correct(action, eef, pts, margin=MARGIN, gain=GAIN):
    """Source execution-time correction. Returns (action, corrected, h_nominal)."""
    a = np.asarray(action, dtype=float).copy()
    if not len(pts):
        return a, False, None
    cand = np.asarray(eef, dtype=float) + a[:3] * STEP_M
    d = np.linalg.norm(pts - cand[None, :], axis=1) - POINT_R
    i = int(np.argmin(d))
    if d[i] >= margin:
        return a, False, float(d[i]) - margin
    v = cand - pts[i]
    nv = float(np.linalg.norm(v))
    n = v / nv if nv > 1e-6 else np.array([0.0, 0.0, 1.0])
    vmin = gain * (margin - float(d[i]))
    vn = float(np.dot(a[:3], n))
    if vn < vmin:
        a[:3] = a[:3] + (vmin - vn) * n
        return a, True, float(d[i]) - margin
    return a, False, float(d[i]) - margin


class _Stats:
    blockers = []


class _Guard:
    stats = _Stats()


class DepthCBF:
    """Drop-in for run_closed_loop's filter slot (act / last_replan / summary / guard.stats.blockers).
    Built on the settled scene (after the wait), like every other filter. Never asks for a re-plan (the source
    corrects the popped action only and keeps the queued chunk)."""

    def __init__(self, env, obs, target_names, stride=7, margin=MARGIN, gain=GAIN):
        sim = env.sim
        h, w = np.asarray(obs[DEPTH_KEY]).shape[:2]
        self.sim, self.stride, self.margin, self.gain = sim, int(stride), float(margin), float(gain)
        self.cam2world = np.linalg.inv(get_camera_transform_matrix(sim, "agentview", h, w))
        self.robot_ids = robot_seg_ids(env, sim)
        tids, self.task_bodies = task_body_seg_ids(env, list(target_names))
        self.target_ids = hide_reveal_ids(env, sim, geoms_by_substring(sim, [n.lower() for n in target_names]))
        self.exclude = self.robot_ids | self.target_ids | tids
        self.table_z = [None]
        self.last_replan = False
        self.guard = _Guard()
        self.n_checked = self.n_corrected = 0
        self.npts = []
        self.corr_norm = []

    def act(self, obs, u):
        pts = cloud(obs[DEPTH_KEY], obs[SEG_KEY], self.sim, self.cam2world, self.exclude, self.stride, self.table_z)
        a, c, h = correct(u, obs["robot0_eef_pos"], pts, self.margin, self.gain)
        self.n_checked += 1; self.npts.append(len(pts))
        if c:
            self.n_corrected += 1; self.corr_norm.append(float(np.linalg.norm(a[:3] - np.asarray(u, float)[:3])))
        return a, {"corrected": c, "h": h}

    def summary(self):
        return dict(replans=0, mean_correction=round(float(np.mean(self.corr_norm)), 4) if self.corr_norm else 0.0,
                    cbf_checked=self.n_checked, cbf_corrected=self.n_corrected,
                    mean_points=round(float(np.mean(self.npts)), 1) if self.npts else 0.0,
                    table_z=self.table_z[0], robot_ids=sorted(self.robot_ids), task_bodies=self.task_bodies)
