"""PREREG (59): the env side of CQBG-R (OUTSIDE the firewall module cqbgr.py). Builds, from the env, only what cqbgr may see:
  robot_only_model(env)     LIBERO MountedPanda(idn=0) + RethinkMount + PandaGripper, base pose copied from env's robot0_base
  make_view(env, obs, ...)  PerceptView: front RGB / metric depth / K / T in the raw[::-1] orientation, robot0_* observations
                            (wrist-camera keys removed), the robot-only model / data
  load_record / save_record (roles59_io.py) the offline roles / masks record of one state (roles59_offline.py)
  C0Log                     PREREG (59) D2 C0LOG extra logs (true cue, chunks, joints, query-step depth, two-finger contact)"""
import hashlib

import mujoco
import numpy as np
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map

from cqbgr import PerceptView
from roles59_io import load_record, save_record   # noqa: F401  (re-exported)

CAM = "agentview"


def robot_only_model(env=None, base=None):
    """Robot-only MjModel / MjData (the same parts as the env's robot); base placed at env's robot0_base pose, or at
    base = (xpos, xquat) (offline, from the step-20 render's saved robot0_base pose)."""
    from libero.libero.envs.robots.mounted_panda import MountedPanda
    from robosuite.models.grippers import gripper_factory
    from robosuite.models.mounts import mount_factory
    r = MountedPanda(idn=0)
    r.add_mount(mount_factory("RethinkMount", idn=0))
    r.add_gripper(gripper_factory("PandaGripper", idn=0))
    m = r.get_model(mode="mujoco")
    br = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")
    assert br >= 0 and m.body_parentid[br] == 0, "robot0_base must hang from the world in the robot-only model"
    if base is None:
        M, D = env.sim.model._model, env.sim.data._data
        be = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")
        assert be >= 0
        base = (D.xpos[be], D.xquat[be])
    m.body_pos[br] = base[0]
    m.body_quat[br] = base[1]
    return m, mujoco.MjData(m)


def robot_obs(obs):
    return {k: np.array(v, copy=True) for k, v in obs.items() if k.startswith("robot0_") and "eye_in_hand" not in k}


def camera(env, obs):
    """(rgb, depth_m, K, T) of the front camera, raw[::-1] (OpenCV) orientation."""
    sim = env.sim
    raw = obs[f"{CAM}_depth"]
    Hh, W = raw.shape[:2]
    depth = np.ascontiguousarray(get_real_depth_map(sim, raw)[..., 0][::-1]).astype(np.float64)
    rgb = np.ascontiguousarray(obs[f"{CAM}_image"][::-1])
    return rgb, depth, get_camera_intrinsic_matrix(sim, CAM, Hh, W), get_camera_extrinsic_matrix(sim, CAM)


def make_view(env, obs, m, d):
    rgb, depth, K, T = camera(env, obs)
    return PerceptView(rgb=rgb, depth_m=depth, K=K, T=T, robot_obs=robot_obs(obs), robot_model=m, robot_data=d)


def md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def robot_pose_md5(xpos, xquat):
    """md5 of the robot bodies' (robot0_* / gripper0_* / mount0_*, body-id order) world pose: [xpos | xquat] float64.
    Same bodies / order as render59_step20.py saves (body_xpos / body_xquat), for check 2."""
    return md5(np.concatenate([np.asarray(xpos, np.float64), np.asarray(xquat, np.float64)], axis=1))


def env_robot_pose_md5(env):
    m, d = env.sim.model._model, env.sim.data._data
    rb = [b for b in range(m.nbody) if m.body(b).name.startswith(("robot0_", "gripper0_", "mount0_"))]
    return robot_pose_md5(d.xpos[rb], d.xquat[rb])


class C0Log:
    """PREREG (59) D2: C0's actions, plus the logs needed to compute CQBG-R's cues offline."""

    def __init__(self, env, cqb, rec):
        self.env, self.cqb, self.rec = env, cqb, rec
        M = env.sim.model._model
        self.base = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")
        self.m = M
        self.L = dict(t=[], u=[], q=[], gq=[], eef=[], base_pos=[], base_quat=[], true_cue=[], touch=[],
                      chunk_t=[], chunk=[], depth_t=[], depth=[], plan=[], plan_n=[])

    def query(self, t, obs, chunk):
        self.L["chunk_t"].append(t); self.L["chunk"].append(np.asarray(chunk, np.float32))
        _, depth, _, _ = camera(self.env, obs)
        dd = depth.astype(np.float16)
        dd[~np.isfinite(depth)] = np.nan
        self.L["depth_t"].append(t); self.L["depth"].append(dd)

    def before_step(self, t, obs, u, plan):
        d = self.env.sim.data._data
        moved = self.cqb.predict(self.env.sim.get_state().flatten().copy(), u, list(plan))
        L = self.L
        L["t"].append(t); L["u"].append(np.asarray(u, np.float32))
        P = np.full((8, 7), np.nan, np.float32)                 # the rest of the plan (what CQBG's predict / R's cue get)
        P[:min(len(plan), 8)] = np.asarray(plan, np.float32).reshape(-1, 7)[:8]
        L["plan"].append(P); L["plan_n"].append(len(plan))
        L["q"].append(np.asarray(obs["robot0_joint_pos"], np.float64)); L["gq"].append(np.asarray(obs["robot0_gripper_qpos"], np.float64))
        L["eef"].append(np.asarray(obs["robot0_eef_pos"], np.float64))
        L["base_pos"].append(d.xpos[self.base].copy()); L["base_quat"].append(d.xquat[self.base].copy())
        L["true_cue"].append(sorted(self.m.body(b).name for b in moved))

    def after_step(self):
        self.L["touch"].append(sorted(self.rec._held()))     # roots touched by both fingers (after env.step)

    def save(self, path, cam):
        L = self.L
        _, _, K, T = cam
        np.savez_compressed(path, t=np.array(L["t"]), u=np.array(L["u"]), q=np.array(L["q"]), gq=np.array(L["gq"]),
                            eef=np.array(L["eef"]), base_pos=np.array(L["base_pos"]), base_quat=np.array(L["base_quat"]),
                            true_cue=np.array(["|".join(x) for x in L["true_cue"]]),
                            touch=np.array(["|".join(x) for x in L["touch"]]),
                            chunk_t=np.array(L["chunk_t"]), plan=np.array(L["plan"]), plan_n=np.array(L["plan_n"]),
                            chunk=np.stack(L["chunk"]) if L["chunk"] else np.zeros((0, 0, 7), np.float32),
                            depth_t=np.array(L["depth_t"]), depth=np.array(L["depth"]), K=K, T=T)


def offline_cqbgr(step20_npz, record, mode="R", params=None):
    """CQBG-R's step-20 setup rebuilt offline from a render59_step20.py file (same depth / K / T / robot0_* obs / robot base
    pose the run sees, check 2) and a roles record: boxes, off reason (§5). Returns (CQBGR, robot-only model, data, npz).
    The off reason and the boxes do not depend on rho / delta / spheres (defaults below)."""
    from cqbgr import CQBGR
    S20 = np.load(step20_npz) if isinstance(step20_npz, str) else step20_npz
    names = list(S20["body_names"]); ib = names.index("robot0_base")
    m, d = robot_only_model(base=(S20["body_xpos"][ib], S20["body_xquat"][ib]))
    robs = {k[4:]: S20[k] for k in S20.files if k.startswith("obs_robot0_")}
    view = PerceptView(rgb=None, depth_m=S20["depth"], K=S20["K"], T=S20["T"], robot_obs=robs, robot_model=m, robot_data=d)
    r = CQBGR(view, record, mode, params or dict(rho=0.7, delta_m=0.0, spheres="hand", lam=0.1), str(S20["instruction"]))
    return r, m, d, S20
