"""PREREG (30) gate 0: safety-layer-free pi0.5 on the DEV clutter states T{1,2,5}@k2 diag 0-9; at every policy query, record
which depth cluster each (layer, head) of the action->image attention would pick (3-query smoothing, Percept.pick_target)
and the true target cluster (scoring only: the cluster holding most true target surface points within 1.5 cm).
Server: guided_server.py with OCC_ATTN=1. Usage: python main/gate30.py --task T2 --idx 0-9 [--port 8000]
Writes main/runs/GATE30/<task>_diag<NN>.npz (hit[Q,18,8], held[Q], sep[Q], ncl[Q]) + .json."""
import os, sys, json, argparse, pathlib, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from libero.libero.envs import OffScreenRenderEnv
from scipy.spatial import cKDTree
from robosuite.utils.transform_utils import quat2axisangle
from openpi_client import image_tools, websocket_client_policy as _wcp
from tasks import TASKS, MAX_STEPS, bddl_path
from parts import TaskParts
from collisions import CollisionRecorder
from stowsafe.spheres import body_surface_points
from percept30 import Percept
HERE = pathlib.Path(__file__).resolve().parents[1]
DUMMY = [0.0] * 6 + [-1.0]; REPLAN = 5; NL, NH = 18, 8

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task"); ap.add_argument("--idx", default="0-9")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000))); a = ap.parse_args()
    suite, ti, lang = TASKS[a.task]
    states = np.load(HERE / "main" / "init_states_diag" / f"{a.task}_k2.npz")["diag"]
    env = OffScreenRenderEnv(bddl_file_name=str(HERE / "main" / "bddl_clutter" / f"{a.task}_k2.bddl"), camera_heights=256, camera_widths=256,
                             camera_depths=True, camera_names=["agentview", "robot0_eye_in_hand"], horizon=MAX_STEPS[suite] + 50)
    env.seed(7)
    for k in range(60):
        try:
            client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port); break
        except TimeoutError:
            time.sleep(10)
    out = HERE / "main" / "runs" / "GATE30"; out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, hi + 1):
        stem = out / f"{a.task}_diag{i:02d}"
        if pathlib.Path(f"{stem}.json").exists():
            continue
        env.reset(); obs = env.set_init_state(states[i])
        for _ in range(10):
            obs, *_ = env.step(DUMMY)
        m, d = env.sim.model._model, env.sim.data._data
        rec = CollisionRecorder(TaskParts(a.task, m, d), m, d)
        tgt = {b: P for b in range(m.nbody) if rec.obj_root(b) in rec.p.target_roots and not rec.is_robot[b]
               for P in [body_surface_points(m, b, include_visual=False, spacing=0.01)] if len(P)}
        per = Percept(env, rec); pers = [[Percept.__new__(Percept) for _ in range(NH)] for _ in range(NL)]
        for row in pers:
            for p in row:
                p.hist = []
        H, HELD, SEP, NCL = [], [], [], []
        t, done, plan = 0, False, []
        while t < MAX_STEPS[suite] and not done:
            if not plan:
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
                el = {"observation/image": img, "observation/wrist_image": wimg, "prompt": lang,
                      "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))}
                r = client.infer(el); plan = list(r["actions"][:REPLAN]); A = np.asarray(r["attn"], np.float32)   # (18, 8, 256)
                cl = per.clusters(obs)
                T = np.concatenate([P @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b, P in tgt.items()])
                cnt = [int(np.isfinite(cKDTree(c["points"]).query(T, distance_upper_bound=0.015)[0]).sum()) for c in cl]
                true = int(np.argmax(cnt)) if cl and max(cnt) > 0 else -1
                hit = np.zeros((NL, NH), bool)
                for L in range(NL):
                    for h in range(NH):
                        k, _ = Percept.pick_target(pers[L][h], cl, A[L, h])
                        hit[L, h] = (k == true) and true >= 0
                # separation: true target's cluster contains no point within 1 cm of any bystander surface? -> use bystander-in-cluster test
                sep = True
                if true >= 0:
                    for b in rec.bystanders:
                        Pb = body_surface_points(m, b, include_visual=False, spacing=0.01)
                        if len(Pb):
                            W = Pb @ d.xmat[b].reshape(3, 3).T + d.xpos[b]
                            if np.isfinite(cKDTree(cl[true]["points"]).query(W, distance_upper_bound=0.01)[0]).sum() > 5:
                                sep = False; break
                H.append(hit); HELD.append(bool(rec._held())); SEP.append(sep and true >= 0); NCL.append(len(cl))
            obs, _, done, _ = env.step(np.asarray(plan.pop(0), float).tolist()); t += 1
        np.savez_compressed(f"{stem}.npz", hit=np.array(H), held=np.array(HELD), sep=np.array(SEP), ncl=np.array(NCL))
        pre = ~np.array(HELD)
        res = dict(task=a.task, idx=i, success=bool(done), steps=t, queries=len(H), pre_grasp=int(pre.sum()),
                   hit_12_3_pre=float(np.array(H)[pre][:, 12, 3].mean()) if pre.any() else None, sep_pre=float(np.array(SEP)[pre].mean()) if pre.any() else None)
        json.dump(res, open(f"{stem}.json", "w")); print(json.dumps(res), flush=True)

main()
