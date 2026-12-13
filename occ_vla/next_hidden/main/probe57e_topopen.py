"""CPU probe (2026-12-13, Kevin "はい、CPUで上段の開け方を探して"): find a way to open the TOP drawer and then retrieve + place
with hand-space (OSC) actions only (no joint-controller return), so that demos are recordable as 7-d actions.
Uses run_cheese57d.Ep (scripted skills). Each --variant opens the top drawer its way, then (optionally) moves the hand
with OSC, then runs the scripted retrieve_place. Records joint 4 (elbow) and the hand distance to the start pose.
  python main/probe57e_topopen.py --variant lift --idx 0-9 --out <dir>"""
import argparse, json, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_cheese57d as R
import cv2

def joints(ep):
    return [round(float(v), 3) for v in ep.d.qpos[ep.arm_idx[:7]]]

def open_top_var(ep, var):
    lvl, phase = "top", "open_top"
    Rf = R.rot_x(-np.pi / 2) @ ep.R_down
    pull = {"mt_lift": 0.16, "mt_up20": 0.16, "mt_up30": 0.16, "orig": 0.16, "short": 0.06, "lift": 0.16, "short_lift": 0.06, "lift_back": 0.16}[var]
    for _ in range(3):
        h, od = ep.handle(lvl), ep.open_dir(lvl)
        ep.goto(h + 0.15 * od + np.array([0, 0, 0.04]), R.G_OPEN, phase, Rf)
        ep.goto(h + 0.07 * od, R.G_OPEN, phase, Rf)
        ep.goto(h - 0.003 * od, R.G_OPEN, phase, Rf, n=60)
        ep.hold(R.G_CLOSE, 15, phase)
        ep.goto(h + (pull + ep.q(lvl)) * od, R.G_CLOSE, phase, Rf, n=200, gain=0.4)
        ep.hold(R.G_CLOSE, 5, phase); ep.hold(R.G_OPEN, 10, phase)
        ep.goto(ep.eef() + 0.06 * od, R.G_OPEN, phase, Rf)
        if ep.q(lvl) <= R.OPEN_Q:
            break

def after(ep, var, log):
    od = ep.open_dir("top")
    log.append(("after_open", joints(ep), round(float(np.linalg.norm(ep.eef() - ep.eef_start)), 3), np.round(ep.eef(), 3).tolist()))
    ep.back_off("top")
    log.append(("after_backoff", joints(ep), round(float(np.linalg.norm(ep.eef() - ep.eef_start)), 3), np.round(ep.eef(), 3).tolist()))
    if var in ("lift", "short_lift"):
        ep.goto(ep.eef() + np.array([0, 0, 0.15]), R.G_OPEN, "move_up", ep.R_down, n=120)
        ep.goto(ep.eef_start, R.G_OPEN, "move_start", ep.R_down, n=200)
    elif var == "lift_back":
        ep.goto(ep.eef() + np.array([0, 0, 0.15]) + 0.10 * od, R.G_OPEN, "move_up", ep.R_down, n=120)
        ep.goto(ep.eef_start, R.G_OPEN, "move_start", ep.R_down, n=200)
    log.append(("before_retrieve", joints(ep), round(float(np.linalg.norm(ep.eef() - ep.eef_start)), 3), np.round(ep.eef(), 3).tolist()))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True); ap.add_argument("--idx", default="0-9"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Z = np.load(R.HERE / "main" / "init_states_hidden" / "cheese53c_dev.npz"); S, W = Z["dev"], Z["where"]
    env = R.OffScreenRenderEnv(bddl_file_name=str(R.HERE / "main" / "bddl_cheese53" / "S4.bddl"), camera_heights=256, camera_widths=256,
                               camera_names=["agentview", "robot0_eye_in_hand"], camera_segmentations="element", horizon=10 ** 6)
    env.seed(7)
    out = pathlib.Path(a.out) / a.variant; out.mkdir(parents=True, exist_ok=True)
    R.MAX_STEPS_RUN = 1500
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, hi + 1):
        want = "middle" if a.variant == "mid_up20" else "top"
        if str(W[i]) != want:
            continue
        env.reset(); obs = env.set_init_state(S[i])
        for _ in range(R.WAIT):
            obs, *_ = env.step(R.DUMMY)
        vw = cv2.VideoWriter(str(out / f"dev{i:02d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (448, 224))
        ep = R.Ep(env, obs, None, vw); log = [("start", joints(ep), 0.0, np.round(ep.eef(), 3).tolist())]
        res = dict(i=i, variant=a.variant)
        try:
            if a.variant == "mid_up20":         # demo path for a middle cheese: open middle, same exit as mt_up20, retrieve
                ep._open_script("middle", "open_middle_s"); res["q_mid"] = round(ep.q("middle"), 4)
                od = ep.open_dir("middle")
                ep.goto(ep.eef() + 0.04 * od, R.G_OPEN, "back_off", ep.grip_R(), n=40)
                ep.goto(ep.eef() + np.array([0, 0, 0.20]), R.G_OPEN, "back_off", ep.grip_R(), n=120)
                log.append(("after_mid_backoff", joints(ep), round(float(np.linalg.norm(ep.eef() - ep.eef_start)), 3), np.round(ep.eef(), 3).tolist()))
                ep.goto(ep.eef_start, R.G_OPEN, "move_start", ep.R_down, n=200)
                log.append(("before_retrieve", joints(ep), round(float(np.linalg.norm(ep.eef() - ep.eef_start)), 3), np.round(ep.eef(), 3).tolist()))
                r = ep.retrieve_place("middle"); res["retrieve"] = r
            elif a.variant.startswith("mt_"):     # demo path for a top cheese: middle first (empty), then top, OSC only
                ep._open_script("middle", "open_middle_s"); res["q_mid"] = round(ep.q("middle"), 4)
                od = ep.open_dir("middle")
                if a.variant == "mt_lift":
                    ep.back_off("middle")
                else:                            # mt_up20 / mt_up30: small step out of the drawer front, then straight up
                    up = 0.20 if a.variant == "mt_up20" else 0.30
                    ep.goto(ep.eef() + 0.04 * od, R.G_OPEN, "back_off", ep.grip_R(), n=40)
                    ep.goto(ep.eef() + np.array([0, 0, up]), R.G_OPEN, "back_off", ep.grip_R(), n=120)
                log.append(("after_mid_backoff", joints(ep), round(float(np.linalg.norm(ep.eef() - ep.eef_start)), 3), np.round(ep.eef(), 3).tolist()))
                if a.variant == "mt_lift":
                    ep.goto(ep.eef() + np.array([0, 0, 0.15]), R.G_OPEN, "move_up", ep.R_down, n=120)
                ep.goto(ep.eef_start, R.G_OPEN, "move_start", ep.R_down, n=200)
                log.append(("after_mid_return", joints(ep), round(float(np.linalg.norm(ep.eef() - ep.eef_start)), 3), np.round(ep.eef(), 3).tolist()))
                a_var = "lift"
            else:
                a_var = a.variant
            if a.variant != "mid_up20":
                open_top_var(ep, a_var); res["q_top"] = round(ep.q("top"), 4)
                after(ep, a_var, log)
                r = ep.retrieve_place("top"); res["retrieve"] = r
        except R.Budget:
            res["retrieve"] = "budget_or_done"
        vw.release()
        res.update(success=bool(ep.done or env.env._check_success()), steps=ep.k, log=log)
        json.dump(res, open(out / f"dev{i:02d}.json", "w"), indent=1)
        print(json.dumps({k: res.get(k) for k in ("i", "variant", "success", "steps", "q_mid", "q_top")}), [(x[0], x[1][3], x[2]) for x in log], flush=True)

if __name__ == "__main__":
    main()
