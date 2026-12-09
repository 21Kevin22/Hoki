"""(47) improvement, step 1b: hybrid demonstrations for "open the middle drawer and put the bowl inside".
  phase 1  pi0.5, trained sentence "open the middle drawer of the cabinet"   until the middle drawer joint <= OPEN_Q
  phase 1b script: back the open hand out of the handle and return to the start pose (probe 1: without it, 0/6 grasps)
  phase 2  pi0.5, trained sentence "put the bowl on the plate"               until the bowl is lifted LIFT_DZ above its start
  phase 3  script (privileged bowl / drawer positions): keep the grasp, lift, carry over the middle drawer region, lower,
           release, retreat.
Success = LIBERO's In(bowl, middle drawer region) (main/bddl_drawer47/M.bddl). Dev states only (drawer47_dev.npz).
Records, for every executed step, what pi0.5 would see (224 agentview / wrist, 8-dim state) and the executed action,
so the episode can later be relabelled with the single sentence "open the middle drawer and put the bowl inside".
Same client preprocessing as run_closed_loop.py (openpi main.py). No safety layer.

python main/demo47_hybrid.py --states H1 --idx 0-2 --out main/runs/demo47_probe   (pi0.5 server on PORT)
"""
import argparse, json, os, pathlib, sys, time, collections
import numpy as np
import torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main")); sys.path.insert(0, str(HERE / "scripts"))
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _wcp
from libero.libero.envs import OffScreenRenderEnv
from run_closed_loop import quat2axisangle      # same 8-dim state as the main-line client
import expert47_put as E

S1, S2 = "open the middle drawer of the cabinet", "put the bowl on the plate"
OPEN_Q, LIFT_DZ = -0.13, 0.06
MAX1, MAX2, REPLAN, WAIT = 250, 250, 5, 10
DUMMY = [0.0] * 6 + [-1.0]
FLOOR_BOWL_Z = 0.993            # bowl body z resting on the opened middle drawer floor (CPU test, done cases)


class Rec:
    def __init__(self, env):
        self.env = env; self.steps = collections.defaultdict(list); self.k = 0; self.done = False

    def view(self, obs):
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
        st = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])).astype(np.float32)
        return img, wimg, st

    def step(self, obs, a, phase):
        img, wimg, st = self.view(obs)
        for k, v in (("image", img), ("wrist", wimg), ("state", st), ("action", np.asarray(a, np.float32)), ("phase", phase)):
            self.steps[k].append(v)
        obs, _, done, _ = self.env.step(list(a)); self.k += 1; self.done = self.done or bool(done)
        return obs


def policy_phase(rec, obs, client, prompt, stop, nmax, phase):
    plan = collections.deque(); n = 0
    while n < nmax and not stop():
        if not plan:
            img, wimg, st = rec.view(obs)
            chunk = client.infer({"observation/image": img, "observation/wrist_image": wimg, "observation/state": st.astype(np.float64),
                                  "prompt": prompt})["actions"]
            plan.extend(chunk[:REPLAN])
        obs = rec.step(obs, np.asarray(plan.popleft(), float), phase); n += 1
    return obs, n, bool(stop())


def home_phase(rec, obs, env, home_pos, home_R):
    """p1b (script): after pi0.5 opens the drawer its hand sits at the handle, a pose from which pi0.5's
    "put the bowl on the plate" never descends to the bowl (probe 1: 0/6, gripper never closes).  Back the open hand
    out (+y, the opening direction, and up), then return to the episode's start pose, from which pi0.5 grasps the bowl (M3 replay)."""
    d = env.sim.data._data
    grip_R = lambda: d.site("gripper0_grip_site").xmat.reshape(3, 3).copy()
    st = {"obs": obs}

    def goto(tgt, Rt, lim, n=150, tol=0.008):
        for _ in range(n):
            err = tgt - st["obs"]["robot0_eef_pos"]; r = E.rotvec(Rt @ grip_R().T)
            if np.linalg.norm(err) < tol and np.linalg.norm(r) < 0.08:
                return True
            a = np.zeros(7); a[:3] = np.clip(err / E.M_PER_UNIT, -lim, lim); a[3:6] = np.clip(0.5 * r / E.RAD_PER_UNIT, -1, 1); a[6] = E.OPEN
            st["obs"] = rec.step(st["obs"], a, "p1b_home")
        return False

    e = st["obs"]["robot0_eef_pos"].copy(); R0 = grip_R()
    ok = {"back": goto(np.array([e[0], e[1] + 0.03, e[2] + 0.10]), R0, 0.4)}   # +y = the drawer-opening direction (probe 2: -y pushed it back to q -0.10)
    ok["home"] = goto(np.asarray(home_pos, float), home_R, 0.5)
    return st["obs"], ok


def script_phase(rec, obs, env):
    m, d = env.sim.model._model, env.sim.data._data
    b = m.body("akita_black_bowl_1_main").id
    grip_R = lambda: d.site("gripper0_grip_site").xmat.reshape(3, 3).copy()
    Rt = grip_R(); off = obs["robot0_eef_pos"] - d.xpos[b]
    st = {"obs": obs}

    def goto(tgt, grip, lim, n=150, tol=0.006):
        for _ in range(n):
            err = tgt - st["obs"]["robot0_eef_pos"]; r = E.rotvec(Rt @ grip_R().T)
            if np.linalg.norm(err) < tol and np.linalg.norm(r) < 0.05:
                return True
            a = np.zeros(7); a[:3] = np.clip(err / E.M_PER_UNIT, -lim, lim); a[3:6] = np.clip(0.5 * r / E.RAD_PER_UNIT, -1, 1); a[6] = grip
            st["obs"] = rec.step(st["obs"], a, "script")
        return False

    def hold(grip, n):
        for _ in range(n):
            a = np.zeros(7); a[6] = grip; st["obs"] = rec.step(st["obs"], a, "script")

    site = d.site("wooden_cabinet_1_middle_region").xpos.copy()
    # Place in the middle of the part of the drawer that sticks out of the cabinet (open from above), not at the region
    # centre: the drawer is often pushed back a little, and then the region centre is under the cabinet top
    # (probe 2: bowl stopped on wooden_cabinet_1_base).  Cabinet front = max y of the cabinet frame boxes (-0.160);
    # drawer front plate = site y + 0.089 (rigid offset, measured at q = -0.16).
    gb = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "wooden_cabinet_1_base" and m.geom_type[g] == 6]
    cab_front = max(float(d.geom_xpos[g][1] + np.abs(d.geom_xmat[g].reshape(3, 3)[1]) @ m.geom_size[g]) for g in gb)
    drawer_front = float(site[1]) + 0.089
    exposed = drawer_front - cab_front
    tgt = np.array([site[0] + off[0], 0.5 * (cab_front + drawer_front) + off[1], 0.0])
    e = st["obs"]["robot0_eef_pos"]
    ok = {"up": goto(np.array([e[0], e[1], 1.17]), E.CLOSE, 0.3)}
    ok["carry"] = goto(np.array([tgt[0], tgt[1], 1.17]), E.CLOSE, 0.3)
    ok["lower"] = goto(np.array([tgt[0], tgt[1], FLOOR_BOWL_Z + off[2] + 0.015]), E.CLOSE, 0.3)
    hold(E.OPEN, 15)
    ok["retreat"] = goto(np.array([tgt[0], tgt[1], 1.20]), E.OPEN, 0.6)
    hold(E.OPEN, 5)
    ok["exposed_m"] = round(exposed, 3)
    return st["obs"], ok, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="H1"); ap.add_argument("--idx", default="0-2")
    ap.add_argument("--out", default=str(HERE / "main" / "runs" / "demo47_probe"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    a = ap.parse_args()
    S = np.load(HERE / "main" / "init_states_hidden" / "drawer47_dev.npz")[a.states]
    env = OffScreenRenderEnv(bddl_file_name=str(HERE / "main" / "bddl_drawer47" / "M.bddl"), camera_heights=256, camera_widths=256,
                             camera_names=["agentview", "robot0_eye_in_hand"], horizon=10 ** 6)
    env.seed(7)
    client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, hi + 1):
        stem = out / f"{a.states}_dev{i:02d}"
        if pathlib.Path(f"{stem}.json").exists():
            continue
        t0 = time.time()
        env.reset(); obs = env.set_init_state(S[i])
        m, d = env.sim.model._model, env.sim.data._data
        for _ in range(WAIT):
            obs, *_ = env.step(DUMMY)
        rec = Rec(env)
        home_pos = obs["robot0_eef_pos"].copy(); home_R = d.site("gripper0_grip_site").xmat.reshape(3, 3).copy()
        jm, jt = m.joint("wooden_cabinet_1_middle_level").qposadr[0], m.joint("wooden_cabinet_1_top_level").qposadr[0]
        b = m.body("akita_black_bowl_1_main").id; z0 = float(d.xpos[b][2])
        obs, n1, ok1 = policy_phase(rec, obs, client, S1, lambda: d.qpos[jm] <= OPEN_Q, MAX1, "p1_open")
        q_after1 = float(d.qpos[jm])
        ok2 = False; n2 = 0; sres = {}; off = None; hres = {}
        if ok1:
            obs, hres = home_phase(rec, obs, env, home_pos, home_R)
            obs, n2, ok2 = policy_phase(rec, obs, client, S2, lambda: d.xpos[b][2] >= z0 + LIFT_DZ, MAX2, "p2_grasp")
        q_before_script = float(d.qpos[jm])
        if ok2:
            obs, sres, off = script_phase(rec, obs, env)
        site = d.site("wooden_cabinet_1_middle_region").xpos
        res = dict(states=a.states, i=i, success=bool(rec.done), steps=rec.k, p1_ok=ok1, p1_steps=n1, mid_q_after_p1=round(q_after1, 4), home=hres, mid_q_before_script=round(q_before_script, 4),
                   p2_ok=ok2, p2_steps=n2, script=sres, grip_off=None if off is None else np.round(off, 3).tolist(),
                   mid_q_end=round(float(d.qpos[jm]), 4), top_q_end=round(float(d.qpos[jt]), 4),
                   bowl_minus_site=np.round(d.xpos[b] - site, 3).tolist(), wall_s=round(time.time() - t0, 1))
        np.savez_compressed(f"{stem}.npz", image=np.array(rec.steps["image"]), wrist=np.array(rec.steps["wrist"]),
                            state=np.array(rec.steps["state"]), action=np.array(rec.steps["action"]), phase=np.array(rec.steps["phase"]))
        json.dump(res, open(f"{stem}.json", "w"), indent=1)
        print(json.dumps(res), flush=True)
    env.close()


if __name__ == "__main__":
    main()
