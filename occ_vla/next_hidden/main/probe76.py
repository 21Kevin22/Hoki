"""PREREG (76) draft v3, stage 0 PROBE (not a gate, not counted; probe seeds 959_000+): can the scripted door opening of
main/gen69_g3_check.py reach BOTH doors when microwave_2 is stacked on microwave_1 in the G3 layout?

Scene main/bddl_76/G76.bddl (= G3 + chocolate_pudding_1 instead of cream cheese + white_yellow_mug_1 + microwave_2).
Env76 patches after every reset: both door glasses opaque, microwave_2 moved on top of microwave_1 (+0.19 m, as (42)).
Per probe state: render both cameras at start, then open_mw(upper) -> return_arm -> open_mw(lower) -> return_arm.
Only module globals of gen69_g3_check (MW, BAR, OBJ) and Ep.__init__ (object name) are patched at runtime; no file edited.
  python main/probe76.py --seeds 959000-959002 --order upper,lower --tag p0
"""
import argparse, collections, json, os, pathlib, sys, time
import numpy as np, mujoco, cv2
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main")); sys.path.insert(0, str(HERE / "scripts"))
import run_abl70 as R
import gen69_g3_check as g3
from libero.libero.envs import OffScreenRenderEnv

BDDL = str(HERE / "main" / "bddl_76" / "G76.bddl")
OBJ = "chocolate_pudding_1"
MWS = {"lower": "microwave_1", "upper": "microwave_2"}
STACK_DZ = 0.19
CAMS = ["agentview", "robot0_eye_in_hand"]
R.MAX_STEPS_RUN = 10 ** 6


def ep_init(self, env, obs, client, video):          # run_abl70.Ep.__init__ with the object name as a variable
    self.env, self.obs, self.client, self.video = env, obs, client, video
    m, d = env.sim.model._model, env.sim.data._data
    self.m, self.d = m, d
    self.jq = {k: m.joint(f"{R.CAB}_{k}_level").qposadr[0] for k in ("top", "middle", "bottom")}
    self.cb = m.body(f"{OBJ}_main").id
    self.k, self.done, self.log = 0, False, []
    self.rec = collections.defaultdict(list)
    self.R_down = self.grip_R()
    rb = env.robots[0]
    self.arm_idx = list(rb._ref_joint_pos_indexes) + list(rb._ref_gripper_joint_pos_indexes)
    self.arm_vel = list(rb._ref_joint_vel_indexes) + list(rb._ref_gripper_joint_vel_indexes)
    self.q_start = d.qpos[self.arm_idx].copy()
    self.z0 = float(d.xpos[self.cb][2]); self.zmax = self.z0
    self.eef_start = obs["robot0_eef_pos"].copy()
    self.k_ret = 0


R.Ep.__init__ = ep_init


class Env76(OffScreenRenderEnv):
    def reset(self):
        super().reset()
        m, d = self.env.sim.model._model, self.env.sim.data._data
        for w in MWS.values():
            m.mat_rgba[m.material(f"{w}_micro_window").id, 3] = 1.0
        b1, b2 = m.body("microwave_1_main").id, m.body("microwave_2_main").id
        m.body_pos[b2] = m.body_pos[b1] + np.array([0.0, 0.0, STACK_DZ]); m.body_quat[b2] = m.body_quat[b1]
        mujoco.mj_forward(m, d)
        return self.env._get_observations(force_update=True)


def make_env(res=256):
    return Env76(bddl_file_name=BDDL, camera_heights=res, camera_widths=res, camera_names=CAMS,
                 camera_segmentations="element", horizon=10 ** 7)


class G76Ep(g3.G3Ep):
    """G3Ep with the insert depth onto the door bar as an argument ((42) add. 4: upper 0.012, lower -0.005).
    open_mw below is gen69_g3_check.G3Ep.open_mw copied verbatim except -0.005 -> bar_dy."""
    rot, BAR_NAME = staticmethod(g3.rot), None

    def open_mw(self, door_deg=100.0, wrist_k=0.3, widen_deg=90.0, bar_dy=-0.005, clear_back=False):
        m, d, V, L, W = self.m, self.d, self.V, self.L, self.W
        R_fwd = self.R_fwd; k0 = self.k
        hinge = d.xanchor[self.djid].copy(); bar0 = d.geom_xpos[m.geom(g3.BAR).id].copy()
        self.goto2(bar0 + V([0, -0.10, 0]), g3.G_OPEN, "open_mw:pre", R_fwd, n=200)
        self.goto2(bar0 + V([0, bar_dy, 0]), g3.G_OPEN, "open_mw:insert", R_fwd, n=80)
        self.hold(g3.G_CLOSE, 15, "open_mw:pinch")
        for th in np.radians(np.linspace(3, door_deg, 40)):
            Rz = g3.rot("z", -th)
            self.goto2(hinge + Rz @ (bar0 + V([0, bar_dy, 0]) - hinge), g3.G_CLOSE, "open_mw:arc", g3.rot("z", -wrist_k * th) @ R_fwd,
                       tol=0.01, n=8, gain=0.8, rot_tol=0.1)
        self.hold(g3.G_CLOSE, 5, "open_mw:arc")
        self.hold(g3.G_OPEN, 10, "open_mw:release")
        Rz = g3.rot("z", self.door())
        self.goto2(self.eef() + Rz @ V([0, -0.08, 0]), g3.G_OPEN, "open_mw:retreat", self.grip_R(), n=60)
        self.ph["door_deg_before_widen"] = self.door_deg()
        if widen_deg > 0 and self.door_deg() < widen_deg:      # push it wider from the inner side (check_s5_mw_cpu v2 rev 1)
            edge = d.geom_xpos[m.geom(g3.BAR).id].copy()
            hl = L(d.xanchor[self.djid].copy()); rr, z_l = 0.20, hl[2]
            u = lambda th: np.array([np.cos(th), -np.sin(th), 0.0]); nn = lambda th: np.array([np.sin(th), np.cos(th), 0.0])
            th0 = -self.door(); p_ = hl + rr * u(th0) + 0.05 * nn(th0)
            l_ = L(self.eef()); l_[1] = L(edge)[1] - 0.12
            self.goto2(W(l_), g3.G_OPEN, "open_mw:around_door", R_fwd, n=150)
            self.goto2(W(np.array([p_[0], L(self.eef())[1], z_l])), g3.G_CLOSE, "open_mw:widen_pre", R_fwd, n=120)
            self.goto2(W(np.array([p_[0], p_[1], z_l])), g3.G_CLOSE, "open_mw:widen_pre", R_fwd, n=80)
            for th in np.radians(np.linspace(np.degrees(th0) + 2, widen_deg + 4, 12)):
                q_ = hl + rr * u(th) + 0.03 * nn(th); q_[2] = z_l
                self.goto2(W(q_), g3.G_CLOSE, "open_mw:widen", R_fwd, tol=0.01, n=10, gain=0.8, rot_tol=0.2)
            l_ = L(self.eef()); l_[1] = L(edge)[1] - 0.12
            self.goto2(W(l_), g3.G_OPEN, "open_mw:widen_back", R_fwd, n=120)
        # (new) leave the door in Cartesian space back to the episode-start hand position (budgeted) before return_arm:
        # the joint-space return_arm straight from the handle swept the arm through the open door (dbg3: 94 -> 76 deg, 103 -> 63 deg)
        if clear_back:     # (76 stage 0, 2nd deviation) upper door: back straight out toward the robot before crossing to the start
            self.goto2(np.array([self.eef()[0], self.eef_start[1], self.eef()[2]]), g3.G_OPEN, "open_mw:clear_back", R_fwd, n=120, tol=0.02, rot_tol=0.2)
        self.goto2(self.eef_start, g3.G_OPEN, "open_mw:clear", self.R_down, n=150, tol=0.02, rot_tol=0.2)
        self.ph["door_deg"] = self.door_deg()
        self.ph["door_open_pred"] = bool(g3.eval_predicate_fn("open", self.env.env.object_states_dict[g3.MW]))
        self.ph["open_steps"] = self.k - k0



BAR_DY = {"lower": -0.005, "upper": 0.012}


def set_mw(name):
    g3.MW, g3.BAR, g3.OBJ = name, f"{name}_g14", OBJ


def make_ep(env, obs, vw, mw):
    set_mw(mw)
    return G76Ep(env, obs, None, vw)


def pen_mm(d):
    return round(float(-min([d.contact[i].dist for i in range(d.ncon)] + [0.0])) * 1000, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="959000-959002"); ap.add_argument("--order", default="upper,lower")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    out = HERE / "main" / "runs" / f"probe76_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    env = make_env()
    lo, hi = map(int, a.seeds.split("-"))
    for seed in range(lo, hi + 1):
        t0 = time.time()
        env.seed(seed); np.random.seed(seed)
        obs = env.reset()
        for _ in range(R.WAIT):
            obs, *_ = env.step(R.DUMMY)
        m, d = env.sim.model._model, env.sim.data._data
        res = dict(seed=seed, order=a.order, pen_mm_start=pen_mm(d),
                   mw_pos={k: d.body(f"{w}_main").xpos.round(3).tolist() for k, w in MWS.items()},
                   door_deg_start={k: round(float(np.degrees(-d.qpos[m.joint(f"{w}_microjoint").qposadr[0]])), 2) for k, w in MWS.items()},
                   steps=[])
        for cam in CAMS:
            cv2.imwrite(str(out / f"s{seed}_{cam}_start.png"), cv2.cvtColor(obs[f"{cam}_image"][::-1, ::-1], cv2.COLOR_RGB2BGR))
        vw = cv2.VideoWriter(str(out / f"s{seed}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (448, 224))
        for which in a.order.split(","):
            ep = make_ep(env, obs, vw, MWS[which])
            k0 = ep.k
            try:
                ep.open_mw(bar_dy=BAR_DY[which])
                deg = ep.door_deg(); ph = dict(ep.ph)
                ret = ep.return_arm()
            except Exception as e:                     # noqa: BLE001 (probe: record and continue)
                deg, ph, ret = ep.door_deg(), dict(ep.ph), dict(error=repr(e))
            obs = ep.obs
            res["steps"].append(dict(mw=which, door_deg=deg, steps=ep.k - k0 - ep.k_ret, steps_return=ep.k_ret, ph=ph, ret=ret,
                                     contacts_robot_mw_end=ep.robot_mw_contacts(), pen_mm=pen_mm(d)))
            for cam in CAMS:
                cv2.imwrite(str(out / f"s{seed}_{cam}_after_{which}.png"), cv2.cvtColor(obs[f"{cam}_image"][::-1, ::-1], cv2.COLOR_RGB2BGR))
        vw.release()
        res["door_deg_end"] = {k: round(float(np.degrees(-d.qpos[m.joint(f"{w}_microjoint").qposadr[0]])), 2) for k, w in MWS.items()}
        res["wall_s"] = round(time.time() - t0, 1)
        json.dump(res, open(out / f"s{seed}.json", "w"), indent=1, default=str)
        print(json.dumps({k: res[k] for k in ("seed", "pen_mm_start", "door_deg_start", "door_deg_end", "wall_s")}),
              [(s["mw"], s["door_deg"], s["steps"]) for s in res["steps"]], flush=True)
    env.close()


if __name__ == "__main__":
    main()
