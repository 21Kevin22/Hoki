"""(47) improvement, step 1 (CPU, no policy): can a scripted expert put the bowl into the OPENED middle drawer of the
LIBERO-Goal cabinet? The drawer is opened by setting its joint (step 2 replaces this by pi0.5's own
"open the middle drawer of the cabinet"). Privileged state (true bowl / drawer positions).

Grasp: gripper turned 90 deg about z so the fingers spread along world x, pinch the bowl rim on its -x side,
lift, carry so the bowl centre is over the middle drawer region, lower, release, retreat up.
Success = LIBERO's In(bowl, wooden_cabinet_1_middle_region) (env done with main/bddl_drawer47/M.bddl).

python scripts/expert47_put.py --states H1 --idx 0-9 [--open-q -0.16] [--video DIR]
"""
import argparse, json, os, sys
import numpy as np
import torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
import mujoco
from libero.libero.envs import OffScreenRenderEnv

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M_PER_UNIT, RAD_PER_UNIT = 0.0127, 0.11
OPEN, CLOSE = -1.0, 1.0
DUMMY = [0.0] * 6 + [-1.0]
RIM = 0.045            # bowl centre -> rim (bowl xy extent ~ 9.4 cm)
GRIP_DZ = 0.022        # grip site height above the bowl's lowest point when pinching the rim
CLOSE_N, LIFT_LIM = 15, 0.6   # steps holding the close command; translation limit while carrying
# grasp style: ROT=True: fingers along x, pinch the -x rim (first try). ROT=False: default orientation (fingers along y),
# pinch the rim on side SIDE*y like pi0.5 does in T3 (M3 replay: eef - bowl centre ~ (0, +0.045..0.055, +0.01..0.04)).
# PY: bowl centre target = middle region site + (0, PY, 0) when placing.
ROT, SIDE, PY = True, 1.0, 0.0


def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); ang = np.arccos(c)
    if ang < 1e-6:
        return np.zeros(3)
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang)) * ang


def rotz(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class R:
    def __init__(self, env, frames=None):
        self.env, self.frames, self.k, self.done = env, frames, 0, False
        self.m, self.d = env.sim.model._model, env.sim.data._data

    def step(self, a):
        self.obs, _, done, _ = self.env.step(list(a)); self.k += 1; self.done = self.done or done
        if self.frames is not None and self.k % 4 == 0:
            self.frames.append(np.concatenate([self.obs[f"{c}_image"][::-1, ::-1] for c in ("agentview", "robot0_eye_in_hand")], 1))

    def eef(self):
        return self.obs["robot0_eef_pos"].copy()

    def gR(self):
        return self.d.site("gripper0_grip_site").xmat.reshape(3, 3).copy()

    def goto(self, tgt, grip, Rt, tol=0.006, n=150, lim=1.0):
        for _ in range(n):
            err = tgt - self.eef(); r = rotvec(Rt @ self.gR().T)
            if np.linalg.norm(err) < tol and np.linalg.norm(r) < 0.05:
                return True
            a = np.zeros(7); a[:3] = np.clip(err / M_PER_UNIT, -lim, lim)
            a[3:6] = np.clip(0.5 * r / RAD_PER_UNIT, -1, 1); a[6] = grip
            self.step(a)
        return False

    def hold(self, grip, n):
        for _ in range(n):
            a = np.zeros(7); a[6] = grip; self.step(a)


def run(env, state, open_q, frames=None):
    env.reset(); env.set_init_state(state)
    r = R(env, frames)
    for _ in range(10):
        r.step(DUMMY)
    m, d = r.m, r.d
    if open_q is not None:
        ja = m.joint("wooden_cabinet_1_middle_level").qposadr[0]
        d.qpos[ja] = open_q; mujoco.mj_forward(m, d)
        for _ in range(10):
            r.step(DUMMY)
    bowl = m.body("akita_black_bowl_1_main").id
    bg = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == m.body_rootid[bowl]]
    pts = np.array([d.geom_xpos[g] for g in bg])
    c = (pts.min(0) + pts.max(0)) / 2; zlow = pts.min(0)[2]
    Rt = rotz(np.pi / 2) @ r.gR() if ROT else r.gR()
    off = np.array([-RIM, 0.0, 0.0]) if ROT else np.array([0.0, SIDE * RIM, 0.0])
    g0 = np.array([c[0], c[1], 0.0]) + off
    ok = {}
    ok["above"] = r.goto(np.array([g0[0], g0[1], zlow + 0.15]), OPEN, Rt)
    ok["down"] = r.goto(np.array([g0[0], g0[1], zlow + GRIP_DZ]), OPEN, Rt, n=120)
    r.hold(CLOSE, CLOSE_N)
    ok["lift"] = r.goto(np.array([g0[0], g0[1], 1.17]), CLOSE, Rt, lim=LIFT_LIM)
    lift_z = float(d.xpos[bowl][2])
    site = d.site("wooden_cabinet_1_middle_region").xpos.copy()
    tgt = np.array([site[0], site[1] + PY, 0.0]) + off
    ok["carry"] = r.goto(np.array([tgt[0], tgt[1], 1.17]), CLOSE, Rt, lim=LIFT_LIM)
    ok["lower"] = r.goto(np.array([tgt[0], tgt[1], 0.995 + GRIP_DZ + 0.012]), CLOSE, Rt, lim=0.5, n=120)
    r.hold(OPEN, 15)
    ok["retreat"] = r.goto(np.array([tgt[0], tgt[1], 1.20]), OPEN, Rt)
    r.hold(OPEN, 10)
    bp = d.xpos[bowl].copy()
    return dict(done=bool(r.done), steps=r.k, ok=ok, bowl_lifted_dz=round(lift_z - float(c[2]), 3),
                bowl_end=bp.round(3).tolist(), bowl_minus_site=(bp - site).round(3).tolist(),
                mid_q=round(float(d.qpos[m.joint("wooden_cabinet_1_middle_level").qposadr[0]]), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="H1"); ap.add_argument("--idx", default="0-9")
    ap.add_argument("--open-q", type=float, default=-0.16); ap.add_argument("--video", default="")
    a = ap.parse_args()
    S = np.load(os.path.join(HERE, "main", "init_states_hidden", "drawer47_dev.npz"))[a.states]
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(HERE, "main", "bddl_drawer47", "M.bddl"),
                             camera_heights=128 if a.video else 32, camera_widths=128 if a.video else 32, horizon=10 ** 6)
    env.seed(7); env.reset()
    lo, hi = map(int, a.idx.split("-"))
    n_ok = 0
    for i in range(lo, hi + 1):
        fr = [] if a.video else None
        res = run(env, S[i], a.open_q, fr)
        n_ok += res["done"]
        print(json.dumps(dict(states=a.states, i=i, **res)), flush=True)
        if a.video:
            import imageio
            os.makedirs(a.video, exist_ok=True)
            imageio.mimwrite(os.path.join(a.video, f"{a.states}_{i:02d}.mp4"), fr, fps=10)
    print(f"done {n_ok}/{hi - lo + 1}", flush=True)


if __name__ == "__main__":
    main()
