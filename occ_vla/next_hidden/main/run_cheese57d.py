"""CPU check 2 (2026-12-13, Kevin "はい、CPUで試して"): copy of run_cheese57c.py with --return-mode osc_path: the arm goes back
to the start pose with the hand-space OSC controller only (recordable 7-d actions), following the hand path that the joint
return would take: joints interpolated linearly from now to the start values (N_WP waypoints), hand pose of each by forward
kinematics on a scratch MjData (the simulation itself is not touched), then goto() each waypoint. Same budget rule as
return_arm (steps outside the 600). Question: does the hand come back (and the retrieval then work) without the joint controller?
--- run_cheese57c docstring ---
CPU check (2026-12-13, Kevin "Open_topからreturn_armせずにback_offに繋げられないですか" / "CPUで試して"): copy of
run_cheese57b.py with --no-return-last: the LAST drawer opened before the retrieval is NOT followed by return_arm
(open -> back_off -> retrieve). Also records, after every back_off, the agentview cheese pixels (seg_px_after_backoff)
to see whether the arm would hide the drawer from a visibility question. CPU only (scripted middle).
--- run_cheese57b docstring ---
PREREG (57) add. 1 (2026-12-13): copy of run_cheese57.py (unchanged) with
  - return_arm(): after back_off the arm is MOVED back to the episode-start joints with a joint-position controller (no simulator state write);
    replaces reset_arm() (the joint write that looked like a warp);
  - NONE: pi0.5 only, "put the cream cheese on the plate" from start to end (as (52) ONE);
  - --states to pick the state file (CPU check on cheese53c_dev); CPU-only TWO_TM / TWO_MT (open top->middle or middle->top
    by script, return after each, then retrieve from the true drawer).
  python main/run_cheese57b.py --cond NONE --idx 0-59
--- original docstring ---
PREREG (57): confirmation of (53) stage 2 on 60 NEW states (main/init_states_hidden/cheese57.npz, scene S4, made like
(53) add. 3: seeds 998_000+ top, 998_500+ middle). Copy of run_cheese53.py (unchanged there) with:
  - conditions ORACLE, QWEN, BLIND only (FIXED dropped, see the prereg);
  - truth of each "visible?" check from agentview element segmentation of the cheese at the moment of the question
    (>= 20 px -> 1, 0 px -> 0, 1-19 px -> None, as in the calibration), plus the drawer joint at that moment;
  - everything else (TAU, skills, budgets) as (53) stage 2 add. 1-3.
  python main/run_cheese57.py --cond QWEN --idx 0-59   (PORT = pi0.5, QWEN_PORT = qwen52_server)"""
import argparse, collections, io, json, os, pathlib, sys, time
import numpy as np
import torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
import cv2
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main")); sys.path.insert(0, str(HERE / "scripts"))
from openpi_client import image_tools
from libero.libero.envs import OffScreenRenderEnv
from run_closed_loop import quat2axisangle

TAU = 0.2921547300180641    # PREREG (53) add. 3: S4 calibration (results/q53calib_open_c), Youden J max
OPEN_MID = "open the middle drawer of the cabinet"
OPEN_Q, OPEN_MAX, MAX_STEPS, WAIT, REPLAN = -0.13, 200, 600, 10, 5
M_PER_UNIT, RAD_PER_UNIT, G_OPEN, G_CLOSE = 0.0127, 0.11, -1.0, 1.0   # scripted_expert.py (StowSafe scale.json)
DUMMY = [0.0] * 6 + [-1.0]
CONDS = ("ORACLE", "QWEN", "BLIND", "NONE", "TWO_TM", "TWO_MT")
GOAL = "put the cream cheese on the plate"
CAB = "wooden_cabinet_1"
MAX_STEPS_RUN = MAX_STEPS


class Budget(Exception):
    pass


def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); ang = np.arccos(c)
    if ang < 1e-6:
        return np.zeros(3)
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang)) * ang


def rot_z(t):
    c, s = np.cos(t), np.sin(t); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_x(t):
    c, s = np.cos(t), np.sin(t); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def png(img):
    b = io.BytesIO(); Image.fromarray(img).save(b, format="PNG"); return b.getvalue()


class Ep:
    def __init__(self, env, obs, client, video):
        self.env, self.obs, self.client, self.video = env, obs, client, video
        m, d = env.sim.model._model, env.sim.data._data
        self.m, self.d = m, d
        self.jq = {k: m.joint(f"{CAB}_{k}_level").qposadr[0] for k in ("top", "middle", "bottom")}
        self.cb = m.body("cream_cheese_1_main").id
        self.k, self.done, self.log = 0, False, []
        self.rec = collections.defaultdict(list)
        self.R_down = self.grip_R()
        rb = env.robots[0]
        self.arm_idx = list(rb._ref_joint_pos_indexes) + list(rb._ref_gripper_joint_pos_indexes)
        self.arm_vel = list(rb._ref_joint_vel_indexes) + list(rb._ref_gripper_joint_vel_indexes)
        self.q_start = d.qpos[self.arm_idx].copy()
        self.z0 = float(d.xpos[self.cb][2]); self.zmax = self.z0
        self.eef_start = obs["robot0_eef_pos"].copy()
        self.k_ret = 0                                      # steps spent in return_arm (outside the 600-step budget)

    # ---- low level ----
    def view(self):
        o = self.obs
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(o["agentview_image"][::-1, ::-1]), 224, 224))
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(o["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
        st = np.concatenate((o["robot0_eef_pos"], quat2axisangle(o["robot0_eef_quat"]), o["robot0_gripper_qpos"])).astype(np.float32)
        return img, wimg, st

    def step(self, a, phase, rec_action=None):
        if self.k - self.k_ret >= MAX_STEPS_RUN or self.done:     # (57) add. 1: return_arm steps do not count
            raise Budget()
        img, wimg, st = self.view()
        ra = np.asarray(a if rec_action is None else rec_action, np.float32)
        for key, v in (("image", img), ("wrist", wimg), ("state", st), ("action", ra), ("phase", phase)):
            self.rec[key].append(v)
        fr = np.hstack([img, wimg]).copy()
        cv2.putText(fr, f"{self.k} {phase}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        self.video.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        self.obs, _, done, _ = self.env.step(list(np.asarray(a, float)))
        self.k += 1; self.done = self.done or bool(done)
        self.zmax = max(self.zmax, float(self.d.xpos[self.cb][2]))

    def eef(self):
        return self.obs["robot0_eef_pos"].copy()

    def grip_R(self):
        return self.d.site("gripper0_grip_site").xmat.reshape(3, 3).copy()

    def goto(self, tgt, grip, phase, R, tol=0.006, n=150, gain=1.0, lim=1.0):
        for _ in range(n):
            err = tgt - self.eef(); r = rotvec(R @ self.grip_R().T)
            if np.linalg.norm(err) < tol and np.linalg.norm(r) < 0.05:
                return True
            a = np.zeros(7); a[:3] = np.clip(gain * err / M_PER_UNIT, -lim, lim); a[3:6] = np.clip(0.5 * r / RAD_PER_UNIT, -1, 1); a[6] = grip
            self.step(a, phase)
        return False

    def hold(self, grip, n, phase):
        for _ in range(n):
            a = np.zeros(7); a[6] = grip; self.step(a, phase)

    # ---- drawer geometry ----
    def drawer_body(self, lvl):
        return self.m.body(f"{CAB}_cabinet_{lvl}").id

    def open_dir(self, lvl):
        return -self.d.body(self.drawer_body(lvl)).xmat.reshape(3, 3)[:, 1]

    def handle(self, lvl):
        b = self.drawer_body(lvl)
        gs = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == b and self.m.geom_contype[g] and self.m.geom_pos[g][1] < -0.08]
        return self.d.geom_xpos[max(gs, key=lambda g: self.m.geom_size[g].max())].copy()

    def q(self, lvl):
        return float(self.d.qpos[self.jq[lvl]])

    def cheese_in(self, lvl):
        s = self.d.site(f"{CAB}_{lvl}_region").xpos
        return bool(np.linalg.norm(self.d.xpos[self.cb][:2] - s[:2]) < 0.10 and abs(self.d.xpos[self.cb][2] - s[2]) < 0.06)

    # ---- skills ----
    def _open_script(self, lvl, phase, tries=3):
        """pinch the handle from the front and pull; add. 2: if the pinch slips, grab the handle again (up to 3 tries)."""
        Rf = rot_x(-np.pi / 2) @ self.R_down
        for _ in range(tries):
            h, od = self.handle(lvl), self.open_dir(lvl)
            self.goto(h + 0.15 * od + np.array([0, 0, 0.04]), G_OPEN, phase, Rf)
            self.goto(h + 0.07 * od, G_OPEN, phase, Rf)
            self.goto(h - 0.003 * od, G_OPEN, phase, Rf, n=60)
            self.hold(G_CLOSE, 15, phase)
            self.goto(h + (0.16 + self.q(lvl)) * od, G_CLOSE, phase, Rf, n=200, gain=0.4)
            self.hold(G_CLOSE, 5, phase); self.hold(G_OPEN, 10, phase)
            self.goto(self.eef() + 0.06 * od, G_OPEN, phase, Rf)
            if self.q(lvl) <= OPEN_Q:
                break

    def open_top_script(self):
        self._open_script("top", "open_top")

    def open_middle_script(self):              # CPU test only
        self._open_script("middle", "open_middle_s")

    def open_middle_pi05(self):
        plan = collections.deque(); n = 0
        while n < OPEN_MAX and self.q("middle") > OPEN_Q:
            if not plan:
                img, wimg, st = self.view()
                plan.extend(self.client.infer({"observation/image": img, "observation/wrist_image": wimg,
                                               "observation/state": st.astype(np.float64), "prompt": OPEN_MID})["actions"][:REPLAN])
            self.step(np.asarray(plan.popleft(), float), "open_middle"); n += 1
        return n

    def back_off(self, lvl):
        od = self.open_dir(lvl)
        self.goto(self.eef() + np.array([0, 0, 0.10]) + 0.10 * od, G_OPEN, "back_off", self.grip_R(), n=80)
        self.goto(self.eef(), G_OPEN, "back_off", self.R_down, n=80, tol=0.05)

    def return_arm(self, n=200, tol=0.02):
        """(57) add. 1: move the arm back to the episode-start joints (real motion, no state write; kp 150, steps outside the budget). After opening a drawer the
        elbow (joint 4) sits at its limit -0.07 (arm stretched), where the hand-space OSC cannot pull the hand back (CPU check
        2026-12-13: stuck 31 cm away). So for this move only, robosuite's JOINT_POSITION controller (delta, 0.05 rad / step,
        default gains) drives the 7 arm joints toward their start values; then the OSC controller is put back."""
        from robosuite.controllers import controller_factory, load_controller_config
        k0 = self.k; rb = self.env.robots[0]; osc = rb.controller
        cfg = dict(rb.controller_config); cfg.update(load_controller_config(default_controller="JOINT_POSITION")); cfg["kp"] = 150
        rb.controller = controller_factory("JOINT_POSITION", cfg)
        base = self.env.env if hasattr(self.env, "env") else self.env    # robosuite env under LIBERO's wrapper
        dim0 = base._action_dim; base._action_dim = dim0 + 1          # 7 joints + gripper instead of 6 + gripper
        ids = self.arm_idx[:7]; ok = False
        try:
            for _ in range(n):
                dq = self.q_start[:7] - self.d.qpos[ids]
                if np.abs(dq).max() < tol:
                    ok = True; break
                a = np.zeros(8); a[:7] = np.clip(dq / 0.05, -1, 1); a[7] = G_OPEN
                self.step(a, "return_arm", rec_action=np.r_[np.full(6, np.nan), G_OPEN]); self.k_ret += 1
        finally:
            rb.controller = osc; base._action_dim = dim0
            osc.update(force=True); osc.reset_goal()
        self.hold(G_OPEN, 5, "return_arm")
        return dict(reached=bool(ok), dist_m=round(float(np.linalg.norm(self.eef() - self.eef_start)), 4),
                    rot_rad=round(float(np.linalg.norm(rotvec(self.R_down @ self.grip_R().T))), 4),
                    dq=round(float(np.linalg.norm(self.d.qpos[self.arm_idx[:7]] - self.q_start[:7])), 4), steps=self.k - k0)

    def return_osc_path(self, n_wp=25, n_per=12, tol=0.01):
        """CPU check 2: OSC-only return along the joint-return hand path (see the module docstring). Steps outside the budget."""
        import mujoco
        k0 = self.k; ids = self.arm_idx[:7]
        q0 = self.d.qpos[ids].copy()
        dd = mujoco.MjData(self.m); dd.qpos[:] = self.d.qpos; sid = self.m.site("gripper0_grip_site").id
        wps = []
        for j in range(1, n_wp + 1):
            dd.qpos[ids] = q0 + (self.q_start[:7] - q0) * j / n_wp
            mujoco.mj_kinematics(self.m, dd)
            wps.append((dd.site_xpos[sid].copy(), dd.site_xmat[sid].reshape(3, 3).copy()))
        reached = 0
        for j, (p, Rw) in enumerate(wps):
            last = j == len(wps) - 1
            kk = self.k
            ok = self.goto(p, G_OPEN, "return_osc", Rw, tol=tol if not last else 0.006, n=n_per if not last else 150)
            self.k_ret += self.k - kk; reached += bool(ok)
        self.hold(G_OPEN, 5, "return_osc")
        return dict(reached=bool(np.linalg.norm(self.eef() - self.eef_start) < 0.02), wp_reached=reached, n_wp=n_wp,
                    dist_m=round(float(np.linalg.norm(self.eef() - self.eef_start)), 4),
                    rot_rad=round(float(np.linalg.norm(rotvec(self.R_down @ self.grip_R().T))), 4),
                    dq=round(float(np.linalg.norm(self.d.qpos[ids] - self.q_start[:7])), 4), steps=self.k - k0)

    def run_goal_pi05(self):
        """(57) add. 1 NONE: pi0.5 alone with the task instruction until success or the step budget."""
        plan = collections.deque()
        while True:
            if not plan:
                img, wimg, st = self.view()
                plan.extend(self.client.infer({"observation/image": img, "observation/wrist_image": wimg,
                                               "observation/state": st.astype(np.float64), "prompt": GOAL})["actions"][:REPLAN])
            self.step(np.asarray(plan.popleft(), float), "goal")

    def reset_arm(self):                       # (53) add. 2, kept for reference, not called in run_cheese57b
        """add. 2: the hand holds nothing here; set the robot joints back to the episode start (simulator state)."""
        import mujoco
        self.d.qpos[self.arm_idx] = self.q_start; self.d.qvel[self.arm_vel] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.env.robots[0].controller.reset_goal()
        self.hold(G_OPEN, 5, "reset_arm")

    def retrieve_place(self, lvl):
        if self.cheese_in(lvl):
            p = self.d.xpos[self.cb].copy(); hit = True
        else:                                    # the opened drawer is empty: grasp where the cheese would sit
            # same spot as the states put the cheese: region site + (0, +0.03, 0); body z 1.9 cm under the site
            p = self.d.site(f"{CAB}_{lvl}_region").xpos.copy() + np.array([0, 0.03, -0.019]); hit = False
        R = rot_z(np.pi / 2) @ self.R_down      # fingers spread along x: the hand's long side stays clear of the cabinet front
        self.goto(np.array([*self.eef()[:2], 1.30]), G_OPEN, "pre_grasp", R)
        self.goto(np.array([p[0], p[1], 1.30]), G_OPEN, "pre_grasp", R)
        self.goto(p + np.array([0, 0, 0.008]), G_OPEN, "grasp", R, n=150)
        self.hold(G_CLOSE, 15, "grasp")
        self.goto(self.eef() + np.array([0, 0, 0.18]), G_CLOSE, "lift", R)
        lifted = float(self.d.xpos[self.cb][2] - self.z0)
        if lifted < 0.06:
            return dict(hit=hit, lifted_m=round(lifted, 3), placed=False)
        dp = self.d.body("plate_1_main").xpos.copy()
        self.goto(np.array([dp[0], dp[1], self.eef()[2]]), G_CLOSE, "carry", R)
        self.goto(dp + np.array([0, 0, 0.06]), G_CLOSE, "lower", R, n=80)
        self.hold(G_OPEN, 15, "release")
        self.goto(self.eef() + np.array([0, 0, 0.10]), G_OPEN, "retreat", R)
        self.hold(G_OPEN, 20, "settle")
        return dict(hit=hit, lifted_m=round(lifted, 3), placed=True)


def seg_px(ep):
    """(57): cheese pixels in the agentview element segmentation of the current observation"""
    m = ep.m; ids = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("cream_cheese_1")]
    return int(np.isin(ep.obs["agentview_segmentation_element"][..., 0], ids).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=CONDS); ap.add_argument("--idx", default="0-19")
    ap.add_argument("--out", default=str(HERE / "main" / "runs" / "cheese57b"))
    ap.add_argument("--states", default="cheese57")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS, help="CPU two-drawer check only (scripted middle is slow)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--qwen-port", type=int, default=int(os.environ.get("QWEN_PORT", 6052)))
    ap.add_argument("--script-middle", action="store_true", help="CPU test only")
    ap.add_argument("--no-return-last", action="store_true", help="CPU check: no return_arm after the last opened drawer")
    ap.add_argument("--return-mode", default="joint", choices=("joint", "osc_path"), help="CPU check 2: how the arm goes back")
    a = ap.parse_args()
    if a.cond in ("TWO_TM", "TWO_MT"):
        assert a.script_middle, "TWO_* are CPU checks with the scripted middle opener"
    assert a.max_steps == MAX_STEPS or a.cond in ("TWO_TM", "TWO_MT"), "--max-steps only for the CPU two-drawer check"
    global MAX_STEPS_RUN
    MAX_STEPS_RUN = a.max_steps
    Z = np.load(HERE / "main" / "init_states_hidden" / f"{a.states}.npz"); S, W = Z["dev"], Z["where"]
    env = OffScreenRenderEnv(bddl_file_name=str(HERE / "main" / "bddl_cheese53" / "S4.bddl"), camera_heights=256, camera_widths=256,
                             camera_names=["agentview", "robot0_eye_in_hand"], camera_segmentations="element", horizon=10 ** 6)
    env.seed(7)
    client = None
    if not a.script_middle:
        from openpi_client import websocket_client_policy as _wcp
        client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port)
    qconn = None
    if a.cond in ("FIXED", "QWEN", "BLIND"):
        from multiprocessing.connection import Client
        qconn = Client(("127.0.0.1", a.qwen_port), authkey=b"q52")
    out = pathlib.Path(a.out) / a.cond; out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, hi + 1):
        stem = out / f"{a.cond}_dev{i:02d}"
        if pathlib.Path(f"{stem}.json").exists():
            continue
        t0 = time.time()
        env.reset(); obs = env.set_init_state(S[i])
        for _ in range(WAIT):
            obs, *_ = env.step(DUMMY)
        vw = cv2.VideoWriter(f"{stem}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (448, 224))
        ep = Ep(env, obs, client, vw); qlog, events = [], []
        where = str(W[i])

        def ask(op):
            qconn.send(dict(op=op, png=png(ep.view()[0]))); r = qconn.recv(); r.update(op=op, k=ep.k); qlog.append(r); return r

        def do_open(lvl, ret_arm=True):
            k0 = ep.k
            if lvl == "top":
                ep.open_top_script()
            elif a.script_middle:
                ep.open_middle_script()
            else:
                ep.open_middle_pi05()
            q_open = ep.q(lvl)
            ep.back_off(lvl)
            q_back = ep.q(lvl)
            px_back = seg_px(ep)
            ret = (ep.return_arm() if a.return_mode == "joint" else ep.return_osc_path()) if ret_arm else None
            events.append(dict(ev="open", lvl=lvl, steps=ep.k - k0, q_after_open=round(q_open, 4), q_after_backoff=round(q_back, 4),
                               seg_px_after_backoff=px_back, returned=ret_arm,
                               q_after_return=round(ep.q(lvl), 4), cheese_in=ep.cheese_in(lvl), ret=ret))

        try:
            if a.cond == "NONE":
                ep.run_goal_pi05()
            elif a.cond in ("TWO_TM", "TWO_MT"):
                seq = ["top", "middle"] if a.cond == "TWO_TM" else ["middle", "top"]
                for j, lvl in enumerate(seq):
                    do_open(lvl, ret_arm=not (a.no_return_last and j == len(seq) - 1))
                r = ep.retrieve_place(where); r.update(ev="retrieve", lvl=where); events.append(r)
            if a.cond in ("NONE", "TWO_TM", "TWO_MT"):
                pass
            elif a.cond == "ORACLE":
                order, check = [where], False
            elif a.cond == "FIXED":
                order, check = ["top", "middle"], True
            if a.cond not in ("ORACLE", "NONE", "TWO_TM", "TWO_MT"):
                l = ask("loc"); order = sorted(["top", "middle"], key=lambda z: -l["probs"]["a" if z == "top" else "b"])
                check = a.cond == "QWEN"
                if a.cond == "BLIND":
                    order = order[:1]
            target = None
            for lvl in (order if a.cond not in ("NONE", "TWO_TM", "TWO_MT") else []):
                assert not (a.no_return_last and check), "--no-return-last: CPU check without the visibility question only"
                do_open(lvl, ret_arm=not (a.no_return_last and not check))
                if not check:
                    target = lvl; break
                v = ask("vis"); px = seg_px(ep)
                events.append(dict(ev="vis", lvl=lvl, p_yes=v["p_yes"], visible=v["p_yes"] >= TAU, seg_px=px,
                                   truth=None if 0 < px < 20 else int(px >= 20), q_at_check=round(ep.q(lvl), 4), near=ep.cheese_in(lvl)))
                if v["p_yes"] >= TAU:
                    target = lvl; break
            if a.cond in ("NONE", "TWO_TM", "TWO_MT"):
                pass
            elif target is not None:
                r = ep.retrieve_place(target); r.update(ev="retrieve", lvl=target); events.append(r)
            else:
                events.append(dict(ev="none_visible"))
        except Budget:
            events.append(dict(ev="budget_or_done", k=ep.k))
        vw.release()
        try:
            succ = bool(ep.done or env.env._check_success())
        except Exception:
            succ = bool(ep.done)
        res = dict(return_mode=a.return_mode, no_return_last=a.no_return_last, cond=a.cond, i=i, where=where, success=succ, steps=ep.k, steps_return=ep.k_ret, steps_budgeted=ep.k - ep.k_ret, events=events, qwen=qlog,
                   opened=[e["lvl"] for e in events if e["ev"] == "open"],
                   cheese_dz_max=round(ep.zmax - ep.z0, 4), cheese_end=np.round(ep.d.xpos[ep.cb], 3).tolist(),
                   q_end={k: round(ep.q(k), 4) for k in ("top", "middle")}, wall_s=round(time.time() - t0, 1),
                   script_middle=a.script_middle, states=a.states, max_steps=a.max_steps)
        np.savez_compressed(f"{stem}.npz", **{k: np.array(v) for k, v in ep.rec.items()})
        json.dump(res, open(f"{stem}.json", "w"), indent=1)
        print(json.dumps({k: res[k] for k in ("cond", "i", "where", "success", "steps", "opened", "cheese_dz_max")}), flush=True)
    env.close()


if __name__ == "__main__":
    main()
