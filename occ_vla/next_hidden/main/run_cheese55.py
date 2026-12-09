"""PREREG (55): open the drawer that holds the cream cheese by script (scene S4), back off, set the robot joints back to the
start values ((53) add. 2), move the open hand (wrist turned 90 deg, like (53)) to 10 cm above a hand-off point p, then
hand over to frozen pi0.5 with the scene sentence "put the cream cheese on the plate" (<= 400 pi0.5 steps, <= 800 in all).
Conditions (stage 0): H-GT (p = true cheese position, privileged), H-NONE (no approach: pi0.5 from the start pose).
Stage 1 (H-Qwen, H-Molmo: p from a VLM box / point + agentview depth) is added after stage 0, as preregistered.
Reuses run_cheese53.Ep (not edited).
  python main/run_cheese55.py --cond H-GT --idx 0-19 [--states cheese53c_dev]   (PORT = pi0.5 server)"""
import argparse, collections, json, os, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_cheese53 as R
import cv2

R.MAX_STEPS = 800                       # (55): 800 steps in all (Ep.step reads the module global)
PI_MAX = 400
PROMPT = "put the cream cheese on the plate"
CONDS = ("H-GT", "H-NONE")


def approach(ep, p):
    """open hand, wrist 90 deg ((53) retrieve_place): up to z 1.30, over p, down to p + 10 cm"""
    Rg = R.rot_z(np.pi / 2) @ ep.R_down
    ep.goto(np.array([*ep.eef()[:2], 1.30]), R.G_OPEN, "approach", Rg)
    ep.goto(np.array([p[0], p[1], 1.30]), R.G_OPEN, "approach", Rg)
    ok = ep.goto(p + np.array([0, 0, 0.10]), R.G_OPEN, "approach", Rg, n=150)
    return dict(ok=bool(ok), eef=np.round(ep.eef(), 4).tolist(), target=np.round(p + np.array([0, 0, 0.10]), 4).tolist())


def run_pi05(ep, n_max):
    plan, n = collections.deque(), 0
    while n < n_max:
        if not plan:
            img, wimg, st = ep.view()
            plan.extend(ep.client.infer({"observation/image": img, "observation/wrist_image": wimg,
                                         "observation/state": st.astype(np.float64), "prompt": PROMPT})["actions"][:R.REPLAN])
        ep.step(np.asarray(plan.popleft(), float), "pi05"); n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=CONDS); ap.add_argument("--idx", default="0-19")
    ap.add_argument("--states", default="cheese53c_dev")
    ap.add_argument("--out", default=str(R.HERE / "main" / "runs" / "cheese55"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--fake-pi", action="store_true", help="CPU test only: zero actions instead of pi0.5")
    a = ap.parse_args()
    Z = np.load(R.HERE / "main" / "init_states_hidden" / f"{a.states}.npz"); S, W = Z["dev"], Z["where"]
    env = R.OffScreenRenderEnv(bddl_file_name=str(R.HERE / "main" / "bddl_cheese53" / "S4.bddl"), camera_heights=256,
                               camera_widths=256, camera_names=["agentview", "robot0_eye_in_hand"], horizon=10 ** 6)
    env.seed(7)
    if a.fake_pi:
        class _Fake:
            def infer(self, _):
                return {"actions": np.tile(np.array(R.DUMMY, float), (10, 1))}
        client = _Fake(); a.out = a.out + "_fake"
    else:
        from openpi_client import websocket_client_policy as _wcp
        client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port)
    out = pathlib.Path(a.out) / a.states / a.cond; out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, hi + 1):
        stem = out / f"{a.cond}_{i:02d}"
        if pathlib.Path(f"{stem}.json").exists():
            continue
        t0 = time.time()
        env.reset(); obs = env.set_init_state(S[i])
        for _ in range(R.WAIT):
            obs, *_ = env.step(R.DUMMY)
        vw = cv2.VideoWriter(f"{stem}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (448, 224))
        ep = R.Ep(env, obs, client, vw); where = str(W[i]); events = []
        k_ho = 0
        try:
            ep._open_script(where, f"open_{where}")
            events.append(dict(ev="open", lvl=where, q=round(ep.q(where), 4)))
            ep.back_off(where); ep.reset_arm()
            k_ho = ep.k
            if a.cond == "H-GT":
                p = ep.d.xpos[ep.cb].copy(); r = approach(ep, p); r.update(ev="approach", p=np.round(p, 4).tolist()); events.append(r)
            events.append(dict(ev="handoff", k=ep.k, cheese_in=ep.cheese_in(where)))
            k_ho = ep.k
            n = run_pi05(ep, PI_MAX); events.append(dict(ev="pi05", steps=n))
        except R.Budget:
            events.append(dict(ev="budget_or_done", k=ep.k))
        vw.release()
        try:
            succ = bool(ep.done or env.env._check_success())
        except Exception:
            succ = bool(ep.done)
        res = dict(cond=a.cond, states=a.states, i=i, where=where, success=succ, steps=ep.k, pi05_steps=ep.k - k_ho,
                   events=events, cheese_dz_max=round(ep.zmax - ep.z0, 4), lifted=bool(ep.zmax - ep.z0 >= 0.02),
                   cheese_end=np.round(ep.d.xpos[ep.cb], 3).tolist(), wall_s=round(time.time() - t0, 1))
        np.savez_compressed(f"{stem}.npz", **{k: np.array(v) for k, v in ep.rec.items()})
        json.dump(res, open(f"{stem}.json", "w"), indent=1)
        print(json.dumps({k: res[k] for k in ("cond", "i", "where", "success", "steps", "pi05_steps", "lifted")}), flush=True)
    env.close()


if __name__ == "__main__":
    main()
