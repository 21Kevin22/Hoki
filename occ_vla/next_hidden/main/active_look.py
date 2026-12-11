"""PREREG (62) (drafts/PREREG_62_active_look_draft.md): "go and look" for hidden objects on LIBERO-Occ, frozen pi0.5.
Plugs into run_closed_loop's filter slot (act / last_replan / summary / guard.stats.blockers), like main/cbf_gated.py.
Nothing in run_closed_loop.py / run_liberoocc.py / cbf_depth.py is changed.

Visible (one object): >= VIS_PX pixels of its instance id in the agentview OR the wrist segmentation (256 x 256).
Trigger: some object of interest is not visible for TRIG consecutive executed steps (counted after the 10-step wait).
No trigger for COOLDOWN steps after a look ends; at most MAX_LOOKS per episode.
Look (both conditions, same motion):
  1. lift the hand straight up to the goal height (goal z = max(occluder top, object z) + RISE)
  2. move to the goal point: a_xyz = clip((goal - eef) / PATH_SCALE, -1, 1), rotation 0, gripper = the last executed one
  3. stop within REACH m of the goal or after MOVE_MAX steps for that point; then HOLD steps of zero motion
  4. ask for a re-plan (last_replan): the loop drops the queued chunk and queries pi0.5 again
LOOKO (upper bound, uses the true object position): one goal point above the object; occluder = nearest to the object.
LOOKS (proposed, no true position): the occluder nearest to the hand (from depth + segmentation, same privilege as the
  CBF); up to 3 points above its far edge (away from the agentview camera), its left edge and its right edge, in that
  order; the look ends at the first point where the wrist camera sees the object (>= VIS_PX), else after the third.
pi0.5 keeps being queried while looking (its actions are not executed); that is the loop's normal refill.
Review fixes before the md5 (2026-12-11, no run yet):
  - an object stops counting for the trigger once the gripper has touched it (raw MuJoCo contact between gripper
    geoms and the object's geoms); objects already put away (drawer, caddy...) do not pull the arm away
  - occluder instance ids equal to an object-of-interest id are dropped (recorded in occluder_dropped)
  - one MOVE_MAX budget per point, lift + move together; the lift never moves the hand down"""
import numpy as np
from robosuite.utils.camera_utils import get_camera_transform_matrix, get_real_depth_map
from cbf_depth import geoms_by_substring, _Guard, DEPTH_KEY, SEG_KEY, MAX_RANGE
from cbf_gated import PATH_SCALE

WRIST_SEG_KEY = "robot0_eye_in_hand_segmentation_instance"
VIS_PX, TRIG, COOLDOWN, MAX_LOOKS = 20, 40, 60, 3
RISE, REACH, MOVE_MAX, HOLD = 0.15, 0.02, 60, 5
ROBOT_SUBS = ("robot", "panda", "gripper", "mount")
GRIPPER_SUBS = ("gripper",)


def split_ids(targets, occ_ids):
    """Drop occluder instance ids that are also object-of-interest ids. Returns (kept, dropped)."""
    tset = {i for i in targets.values() if i is not None}
    return {i: b for i, b in occ_ids.items() if i not in tset}, {i: b for i, b in occ_ids.items() if i in tset}


def instance_id(inst_names, body_or_obj):
    """Segmentation value of the instance owning a body / object name (instance index + 1), or None."""
    owners = [i for i in inst_names if body_or_obj == i or body_or_obj.startswith(i + "_")]
    if not owners:
        return None
    return inst_names.index(max(owners, key=len)) + 1


def visible_px(seg, ids):
    seg = np.asarray(seg).squeeze()
    return int(np.isin(seg, list(ids)).sum()) if ids else 0


def unseen_update(run, counts_agent, counts_wrist, vis_px=VIS_PX):
    """run: dict name -> consecutive unseen steps; counts_*: dict name -> pixels. Returns the updated dict."""
    return {n: (0 if (counts_agent[n] >= vis_px or counts_wrist[n] >= vis_px) else run.get(n, 0) + 1) for n in counts_agent}


def points_from_seg(depth_raw, seg, sim, cam2world, keep_ids, stride):
    """Same back-projection as cbf_depth.cloud (row flip, metric depth, MAX_RANGE), keeping only `keep_ids` pixels."""
    depth_raw = np.asarray(depth_raw)
    if depth_raw.ndim == 3:
        depth_raw = depth_raw[..., 0]
    depth_m = get_real_depth_map(sim, np.clip(depth_raw, 0.0, 1.0))[::-1]
    seg = np.asarray(seg).squeeze()[::-1]
    h, w = depth_m.shape[:2]
    rr, cc = np.meshgrid(np.arange(0, h, stride), np.arange(0, w, stride), indexing="ij")
    s, z = seg[rr, cc], depth_m[rr, cc]
    keep = np.isin(s, list(keep_ids)) & (z > 1e-4) & (z < MAX_RANGE)
    if not np.any(keep):
        return np.zeros((0, 3))
    z = z[keep].astype(float)
    cam = np.stack([cc[keep].astype(float) * z, rr[keep].astype(float) * z, z, np.ones_like(z)], axis=-1)
    return (cam2world @ cam.T).T[:, :3]


def occluder_top(pts):
    return float(np.percentile(pts[:, 2], 95))


def edge_points(pts, cam_xy):
    """Far / left / right edge points (xy) of an occluder cloud, seen from the camera at cam_xy."""
    c = pts[:, :2].mean(axis=0)
    d = c - np.asarray(cam_xy, float)[:2]
    d = d / (np.linalg.norm(d) + 1e-9)
    n = np.array([-d[1], d[0]])
    rel = pts[:, :2] - c[None, :]
    return [c + d * float(np.max(rel @ d)), c + n * float(np.max(rel @ n)), c - n * float(np.max(rel @ -n))]


def move_action(eef, goal, grip, lift_only=False):
    """One step toward `goal`: xyz = clip(diff / PATH_SCALE, -1, 1) (z only while lifting), rotation 0."""
    diff = np.asarray(goal, float) - np.asarray(eef, float)
    if lift_only:
        diff = np.array([0.0, 0.0, max(0.0, diff[2])])    # lift only goes up
    a = np.zeros(7)
    a[:3] = np.clip(diff / PATH_SCALE, -1.0, 1.0)
    a[6] = grip
    return a


class ActiveLook:
    def __init__(self, env, obs, target_names, occluders, oracle=False, stride=7):
        sim = env.sim
        self.sim, self.env, self.stride, self.oracle = sim, env, int(stride), bool(oracle)
        h, w = np.asarray(obs[DEPTH_KEY]).shape[:2]
        self.cam2world = np.linalg.inv(get_camera_transform_matrix(sim, "agentview", h, w))
        self.cam_xy = np.asarray(sim.data.cam_xpos[sim.model.camera_name2id("agentview")], float)[:2]
        inst = list(env.env.model.instances_to_ids.keys())
        self.targets = {n: instance_id(inst, n) for n in target_names}
        occ_ids = {}
        for b in occluders:
            i = instance_id(inst, b)
            if i is not None:
                occ_ids.setdefault(i, []).append(b)
        self.occ_ids, self.occ_dropped = split_ids(self.targets, occ_ids)
        self.robot_geoms = set(geoms_by_substring(sim, ROBOT_SUBS))
        self.gripper_geoms = set(geoms_by_substring(sim, GRIPPER_SUBS))
        self.obj_geoms = {n: {g for g in range(sim.model.ngeom)
                              if instance_id(inst, sim.model.body_id2name(sim.model.geom_bodyid[g]) or "") == i}
                          for n, i in self.targets.items() if i is not None}
        self.touched = set()
        occ_set = set(occluders)
        self.occ_geoms = {g for g in range(sim.model.ngeom) if sim.model.body_id2name(sim.model.geom_bodyid[g]) in occ_set}
        self.last_replan = False
        self.guard = _Guard()
        self.t = 0
        self.run = {}
        self.cool = 0
        self.grip = -1.0
        self.look = None                       # dict while looking
        self.looks = []                        # one record per look
        self.n_look_steps = self.n_look_contact = 0

    # --- perception --------------------------------------------------------------------------------------------
    def counts(self, obs):
        """Pixels per object with a known instance id (objects without one are never counted, so never trigger)."""
        ids = {n: i for n, i in self.targets.items() if i is not None and n not in self.touched}
        ca = {n: visible_px(obs[SEG_KEY], {i}) for n, i in ids.items()}
        cw = {n: visible_px(obs[WRIST_SEG_KEY], {i}) for n, i in ids.items()}
        return ca, cw

    def occluder_clouds(self, obs):
        out = {}
        for i in self.occ_ids:
            p = points_from_seg(obs[DEPTH_KEY], obs[SEG_KEY], self.sim, self.cam2world, {i}, self.stride)
            if len(p):
                out[i] = p
        return out

    def true_pos(self, name):
        bid = getattr(self.env.env, "obj_body_id", {}).get(name)
        if bid is None:
            for cand in (name + "_main", name):
                try:
                    bid = self.sim.model.body_name2id(cand); break
                except Exception:
                    pass
        return None if bid is None else np.asarray(self.sim.data.body_xpos[bid], float).copy()

    def _scan(self):
        """(robot touches an occluder, names of objects of interest the gripper touches), raw MuJoCo data."""
        d = self.sim.data._data                 # as collisions.py
        occ, touched = False, set()
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.robot_geoms and g2 in self.occ_geoms) or (g2 in self.robot_geoms and g1 in self.occ_geoms):
                occ = True
            for a, b in ((g1, g2), (g2, g1)):
                if a in self.gripper_geoms:
                    touched.update(n for n, gs in self.obj_geoms.items() if b in gs)
        return occ, touched

    # --- look planning -------------------------------------------------------------------------------------------
    def plan_goals(self, obs, name, eef):
        clouds = self.occluder_clouds(obs)
        rec = dict(t=self.t, obj=name, goals=[], occ=None, found_at=None, no_occ_points=not clouds, true_pos=None)
        if self.oracle:
            p = self.true_pos(name)
            rec["true_pos"] = None if p is None else [round(float(x), 4) for x in p]
            if p is None:
                return rec
            top = p[2]
            if clouds:
                i = min(clouds, key=lambda k: np.linalg.norm(clouds[k][:, :2].mean(0) - p[:2]))
                rec["occ"] = self.occ_ids[i][0]; top = max(top, occluder_top(clouds[i]))
            rec["goals"] = [[float(p[0]), float(p[1]), float(top + RISE)]]
            return rec
        if not clouds:
            return rec
        i = min(clouds, key=lambda k: np.linalg.norm(clouds[k][:, :2].mean(0) - np.asarray(eef)[:2]))
        rec["occ"] = self.occ_ids[i][0]
        top = occluder_top(clouds[i])
        z = top + RISE                          # LOOKS does not know the object's z: occluder top only (PREREG (62) note)
        rec["goals"] = [[float(e[0]), float(e[1]), float(z)] for e in edge_points(clouds[i], self.cam_xy)]
        return rec

    # --- filter slot ---------------------------------------------------------------------------------------------
    def act(self, obs, u):
        self.last_replan = False
        u = np.asarray(u, float)
        eef = np.asarray(obs["robot0_eef_pos"], float)
        occ_contact, touched = self._scan()
        self.touched |= touched
        ca, cw = self.counts(obs)
        self.run = unseen_update(self.run, ca, cw)
        if self.look is None:
            if self.cool > 0:                  # PREREG (62): the 60 steps after a look are not counted
                self.cool -= 1; self.run = {}
            elif len(self.looks) < MAX_LOOKS and self.run and max(self.run.values()) >= TRIG:
                name = max(self.run, key=lambda n: self.run[n])
                rec = self.plan_goals(obs, name, eef)
                self.looks.append(rec)
                if rec["goals"]:
                    self.look = dict(rec=rec, k=0, phase="lift", n=0, hold=0)
                else:
                    self.cool = COOLDOWN; self.run = {}
            if self.look is None:
                self.grip = float(u[6])
                self.t += 1
                return u, {"corrected": False, "look": False}
        # looking
        L = self.look
        rec, goal = L["rec"], np.asarray(L["rec"]["goals"][L["k"]], float)
        if rec["obj"] in self.touched:         # PREREG (62) 補足 2: the hand touched the object being looked for -> end the look now
            rec["steps"] = self.t - rec["t"] + 1
            rec["wrist_px_end"] = None
            rec["ended_by_touch"] = True
            self.look, self.cool, self.run = None, COOLDOWN, {}
            self.last_replan = True
            a = np.zeros(7); a[6] = self.grip
            self.t += 1
            return a, {"corrected": True, "look": True}
        self.n_look_steps += 1
        self.n_look_contact += occ_contact
        if L["phase"] == "lift" and eef[2] >= goal[2] - REACH:
            L["phase"] = "move"                # already high enough: no lift step (n carries over: one budget)
        if L["phase"] == "lift":
            a = move_action(eef, goal, self.grip, lift_only=True)
            L["n"] += 1
            if L["n"] >= MOVE_MAX:
                L["phase"], L["hold"] = "hold", 0
        elif L["phase"] == "move":
            a = move_action(eef, goal, self.grip)
            L["n"] += 1
            if np.linalg.norm(goal - eef) < REACH or L["n"] >= MOVE_MAX:
                L["phase"], L["hold"] = "hold", 0
        else:
            a = np.zeros(7); a[6] = self.grip
            L["hold"] += 1
            if L["hold"] >= HOLD:
                seen = cw[rec["obj"]] >= VIS_PX
                last = L["k"] + 1 >= len(rec["goals"])
                if seen and rec["found_at"] is None:
                    rec["found_at"] = L["k"]
                if self.oracle or seen or last:
                    rec["steps"] = self.t - rec["t"] + 1
                    rec["wrist_px_end"] = int(cw[rec["obj"]])
                    self.look, self.cool, self.run = None, COOLDOWN, {}
                    self.last_replan = True
                else:
                    L["k"] += 1; L["phase"], L["n"] = "move", 0
        self.t += 1
        return a, {"corrected": True, "look": True}

    def summary(self):
        return dict(replans=sum(1 for r in self.looks if "steps" in r), mean_correction=0.0,
                    looks=len(self.looks), found=sum(r["found_at"] is not None for r in self.looks),
                    no_goal=sum(not r["goals"] for r in self.looks), look_steps=self.n_look_steps,
                    look_contact_steps=self.n_look_contact, oracle=self.oracle,
                    targets={n: i for n, i in self.targets.items()},
                    occluder_ids={int(i): b for i, b in self.occ_ids.items()},
                    occluder_dropped={int(i): b for i, b in self.occ_dropped.items()},
                    touched=sorted(self.touched),
                    ended_by_touch=sum(bool(r.get("ended_by_touch")) for r in self.looks),
                    detail=[{k: v for k, v in r.items()} for r in self.looks])
