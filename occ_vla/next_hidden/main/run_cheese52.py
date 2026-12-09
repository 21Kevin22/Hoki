"""PREREG (52): take the cream cheese out of the CLOSED middle drawer and put it on the plate (frozen pi0.5, no safety layer).
Scene main/bddl_cheese52/S.bddl (= (51) P without the bowl), goal On(cream_cheese_1, plate_1).
States main/init_states_hidden/cheese52_dev.npz (dev 10). Max 600 steps after the 10-step wait.
  ONE     "put the cream cheese on the plate" throughout
  LOC     "take the cream cheese out of the middle drawer and put it on the plate" throughout
  ORACLE  "open the middle drawer of the cabinet" until middle joint <= -0.13 (or 200 steps), then the task sentence
  QWEN    planner (main/qwen52_server.py on another GPU): visible? (p_yes >= 0.5) -> task sentence; else most likely
          unopened place A/B/C/D -> open sentence until that joint <= -0.13 (or 200 steps) -> ask visible again;
          D or all 3 opened -> task sentence. No Qwen calls after the switch to the task sentence.
Same client preprocessing as run_closed_loop.py / demo47_hybrid.py. The drawer joints are read from the simulator
(privileged, same for ORACLE and QWEN), only to end an "open" phase and for the records.
  python main/run_cheese52.py --cond QWEN --idx 0-9   (pi0.5 server on PORT; QWEN also needs QWEN_PORT)"""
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
from openpi_client import websocket_client_policy as _wcp
from libero.libero.envs import OffScreenRenderEnv
from run_closed_loop import quat2axisangle

TASK = "put the cream cheese on the plate"
LOC_S = "take the cream cheese out of the middle drawer and put it on the plate"
OPEN = {"a": ("top", "open the top drawer of the cabinet"), "b": ("middle", "open the middle drawer of the cabinet"),
        "c": ("bottom", "open the bottom drawer of the cabinet")}
OPEN_Q, OPEN_MAX, MAX_STEPS, WAIT, REPLAN, LIFT_DZ, VIS_T = -0.13, 200, 600, 10, 5, 0.06, 0.5
DUMMY = [0.0] * 6 + [-1.0]
CONDS = ("ONE", "LOC", "ORACLE", "QWEN")


class Ep:
    def __init__(self, env, client, video):
        self.env, self.client = env, client
        m, d = env.sim.model._model, env.sim.data._data
        self.m, self.d = m, d
        self.jq = {k: m.joint(f"wooden_cabinet_1_{k}_level").qposadr[0] for k in ("top", "middle", "bottom")}
        self.cb = m.body("cream_cheese_1_main").id
        self.k, self.done, self.log = 0, False, []
        self.qmin = {k: 0.0 for k in self.jq}
        self.z0 = float(d.xpos[self.cb][2]); self.zmax = self.z0
        self.video = video

    def view(self, obs):
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
        st = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])).astype(np.float32)
        return img, wimg, st

    def run(self, obs, prompt, stop, nmax, phase):
        plan = collections.deque(); n = 0
        while n < nmax and self.k < MAX_STEPS and not self.done and not stop():
            img, wimg, st = self.view(obs)
            if not plan:
                chunk = self.client.infer({"observation/image": img, "observation/wrist_image": wimg,
                                           "observation/state": st.astype(np.float64), "prompt": prompt})["actions"]
                plan.extend(chunk[:REPLAN])
            fr = np.hstack([img, wimg]).copy()
            cv2.putText(fr, f"{self.k} {phase}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            self.video.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            obs, _, done, _ = self.env.step(list(np.asarray(plan.popleft(), float)))
            self.k += 1; n += 1; self.done = self.done or bool(done)
            for j, a in self.jq.items():
                self.qmin[j] = min(self.qmin[j], float(self.d.qpos[a]))
            self.zmax = max(self.zmax, float(self.d.xpos[self.cb][2]))
        self.log.append(dict(phase=phase, prompt=prompt, steps=n, end_k=self.k,
                             q={j: round(float(self.d.qpos[a]), 4) for j, a in self.jq.items()}))
        return obs


def png(img):
    b = io.BytesIO(); Image.fromarray(img).save(b, format="PNG"); return b.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=CONDS); ap.add_argument("--idx", default="0-9")
    ap.add_argument("--out", default=str(HERE / "main" / "runs" / "cheese52"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--qwen-port", type=int, default=int(os.environ.get("QWEN_PORT", 6052)))
    ap.add_argument("--max-steps", type=int, default=600, help="smoke only")
    a = ap.parse_args()
    global MAX_STEPS
    MAX_STEPS = a.max_steps
    S = np.load(HERE / "main" / "init_states_hidden" / "cheese52_dev.npz")["dev"]
    env = OffScreenRenderEnv(bddl_file_name=str(HERE / "main" / "bddl_cheese52" / "S.bddl"), camera_heights=256, camera_widths=256,
                             camera_names=["agentview", "robot0_eye_in_hand"], horizon=10 ** 6)
    env.seed(7)
    client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port)
    qconn = None
    if a.cond == "QWEN":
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
        ep = Ep(env, client, vw); qlog = []
        if a.cond == "ONE":
            obs = ep.run(obs, TASK, lambda: False, MAX_STEPS, "task")
        elif a.cond == "LOC":
            obs = ep.run(obs, LOC_S, lambda: False, MAX_STEPS, "task")
        elif a.cond == "ORACLE":
            jm = ep.jq["middle"]
            obs = ep.run(obs, OPEN["b"][1], lambda: ep.d.qpos[jm] <= OPEN_Q, OPEN_MAX, "open_middle")
            obs = ep.run(obs, TASK, lambda: False, MAX_STEPS, "task")
        else:
            opened = []
            while ep.k < MAX_STEPS and not ep.done:
                img = ep.view(obs)[0]
                qconn.send(dict(op="vis", png=png(img))); v = qconn.recv(); v.update(op="vis", k=ep.k); qlog.append(v)
                if v["p_yes"] >= VIS_T or len(opened) == 3:
                    break
                qconn.send(dict(op="loc", png=png(img))); l = qconn.recv(); l.update(op="loc", k=ep.k); qlog.append(l)
                cand = {k: p for k, p in l["probs"].items() if k == "d" or k not in opened}
                pick = max(cand, key=cand.get); l["pick"] = pick
                if pick == "d":
                    break
                name, sent = OPEN[pick]; ja = ep.jq[name]
                obs = ep.run(obs, sent, lambda: ep.d.qpos[ja] <= OPEN_Q, OPEN_MAX, f"open_{name}")
                opened.append(pick)
            obs = ep.run(obs, TASK, lambda: False, MAX_STEPS, "task")
        vw.release()
        d = ep.d
        res = dict(cond=a.cond, i=i, success=bool(ep.done), steps=ep.k,
                   opened_middle=ep.qmin["middle"] <= OPEN_Q, qmin={k: round(v, 4) for k, v in ep.qmin.items()},
                   lifted=ep.zmax - ep.z0 >= LIFT_DZ, cheese_dz_max=round(ep.zmax - ep.z0, 4),
                   cheese_end=np.round(d.xpos[ep.cb], 3).tolist(), phases=ep.log, qwen=qlog, wall_s=round(time.time() - t0, 1))
        json.dump(res, open(f"{stem}.json", "w"), indent=1)
        print(json.dumps({k: res[k] for k in ("cond", "i", "success", "steps", "opened_middle", "lifted", "cheese_dz_max")}), flush=True)
    env.close()


if __name__ == "__main__":
    main()
