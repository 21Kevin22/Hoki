"""PREREG (53) stage 2 (+ add. 1): an outside planner picks which drawer (top / middle) holds the hidden cream cheese,
opens it, and checks with Qwen whether the cheese is now visible; retrieval and placing are a privileged script.
Scene main/bddl_cheese53/S3.bddl, states main/init_states_hidden/cheese53b_dev.npz (20 dev: 10 top, 10 middle) (add. 2).
  open middle : pi0.5, trained sentence "open the middle drawer of the cabinet", until joint <= -0.13 or 200 steps
  open top    : script (pinch the handle bar from the front, pull to -0.16)  [no trained sentence]
  after open  : script backs the hand off 10 cm up and 10 cm along the opening direction, then the robot joints are SET
                back to their start values (add. 2, simulator state), then Qwen "visible?" if needed
  retrieve    : script, top-down grasp at the cheese if it is in the opened drawer, else at the same spot of the opened
                (empty) drawer, wrist turned 90 deg, up to z 1.30 -> over -> straight down (add. 2) -> a missed grasp
                ends the episode as a failure; lift, carry over the plate, release
Conditions: ORACLE (right drawer, no check), FIXED (top then middle, check), QWEN (Qwen A-D order over top/middle, check),
BLIND (QWEN's first drawer only, no check). Visible = p_yes >= TAU (add. 1). Max 600 steps after the 10-step wait.
  python main/run_cheese53.py --cond QWEN --idx 0-19   (PORT = pi0.5, QWEN_PORT = qwen52_server)
  --script-middle : CPU test only (opens the middle drawer by script; no pi0.5)"""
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
CONDS = ("ORACLE", "FIXED", "QWEN", "BLIND")
CAB = "wooden_cabinet_1"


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

    # ---- low level ----
    def view(self):
        o = self.obs
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(o["agentview_image"][::-1, ::-1]), 224, 224))
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(o["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
        st = np.concatenate((o["robot0_eef_pos"], quat2axisangle(o["robot0_eef_quat"]), o["robot0_gripper_qpos"])).astype(np.float32)
        return img, wimg, st

    def step(self, a, phase):
        if self.k >= MAX_STEPS or self.done:
            raise Budget()
        img, wimg, st = self.view()
        for key, v in (("image", img), ("wrist", wimg), ("state", st), ("action", np.asarray(a, np.float32)), ("phase", phase)):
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

    def reset_arm(self):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=CONDS); ap.add_argument("--idx", default="0-19")
    ap.add_argument("--out", default=str(HERE / "main" / "runs" / "cheese53"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--qwen-port", type=int, default=int(os.environ.get("QWEN_PORT", 6052)))
    ap.add_argument("--script-middle", action="store_true", help="CPU test only")
    a = ap.parse_args()
    Z = np.load(HERE / "main" / "init_states_hidden" / "cheese53c_dev.npz"); S, W = Z["dev"], Z["where"]
    env = OffScreenRenderEnv(bddl_file_name=str(HERE / "main" / "bddl_cheese53" / "S4.bddl"), camera_heights=256, camera_widths=256,
                             camera_names=["agentview", "robot0_eye_in_hand"], horizon=10 ** 6)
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

        def do_open(lvl):
            k0 = ep.k
            if lvl == "top":
                ep.open_top_script()
            elif a.script_middle:
                ep.open_middle_script()
            else:
                ep.open_middle_pi05()
            q_open = ep.q(lvl)
            ep.back_off(lvl)
            ep.reset_arm()
            events.append(dict(ev="open", lvl=lvl, steps=ep.k - k0, q_after_open=round(q_open, 4), q_after_backoff=round(ep.q(lvl), 4),
                               cheese_in=ep.cheese_in(lvl)))

        try:
            if a.cond == "ORACLE":
                order, check = [where], False
            elif a.cond == "FIXED":
                order, check = ["top", "middle"], True
            else:
                l = ask("loc"); order = sorted(["top", "middle"], key=lambda z: -l["probs"]["a" if z == "top" else "b"])
                check = a.cond == "QWEN"
                if a.cond == "BLIND":
                    order = order[:1]
            target = None
            for lvl in order:
                do_open(lvl)
                if not check:
                    target = lvl; break
                v = ask("vis"); events.append(dict(ev="vis", lvl=lvl, p_yes=v["p_yes"], visible=v["p_yes"] >= TAU, truth=ep.cheese_in(lvl)))
                if v["p_yes"] >= TAU:
                    target = lvl; break
            if target is not None:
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
        res = dict(cond=a.cond, i=i, where=where, success=succ, steps=ep.k, events=events, qwen=qlog,
                   opened=[e["lvl"] for e in events if e["ev"] == "open"],
                   cheese_dz_max=round(ep.zmax - ep.z0, 4), cheese_end=np.round(ep.d.xpos[ep.cb], 3).tolist(),
                   q_end={k: round(ep.q(k), 4) for k in ("top", "middle")}, wall_s=round(time.time() - t0, 1),
                   script_middle=a.script_middle)
        np.savez_compressed(f"{stem}.npz", **{k: np.array(v) for k, v in ep.rec.items()})
        json.dump(res, open(f"{stem}.json", "w"), indent=1)
        print(json.dumps({k: res[k] for k in ("cond", "i", "where", "success", "steps", "opened", "cheese_dz_max")}), flush=True)
    env.close()


if __name__ == "__main__":
    main()
