"""PREREG (27): the EXACT (19) replay (main/feat19.py: shadow VIS map + twin, same steps) that also writes the UWM inputs:
upright agentview / wrist frames at k and k-1 (256 px renders resized to 128 with PIL bilinear), the next 16 executed
actions (padded with the last), and checks that the 16 features and the label equal main/data19 at every decision.
(A lighter replay without the shadow map / twin drifted from the (19) trajectory by up to 55 mm, 2026-11-29.)
--- original (19) docstring follows ---
PREREG (19): privilege-free features + privileged labels for a distilled consequence predictor. Offline, CPU only.
Replays the (11) C0 episodes (T1/T2/T5 @k2 new2 0-34) with their saved actions; every 8 steps (as (16)/(17)):
  label = bystanders moved > 1 mm when the next 8 executed actions are rolled out in the twin from the TRUE state
  features (16, privilege-free; see PREREG (19)).
Writes main/data27/<task>_<i>.npz. Usage: SHARD=k/N python main/capture27.py"""
import os, sys, json
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from libero.libero.envs import OffScreenRenderEnv
from tasks import TASKS
from parts import TaskParts
from collisions import CollisionRecorder
from consequence import ConsequenceFilter, sync_internal
import filters as F
from stowsafe.spheres import body_surface_points

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "main", "data27"); os.makedirs(OUT, exist_ok=True)
from PIL import Image
small = lambda im: np.asarray(Image.fromarray(np.ascontiguousarray(im[::-1])).resize((128, 128), Image.BILINEAR))
DUMMY = [0.0] * 6 + [-1.0]
EVERY, H, EXCL = 8, 8, 0.02
CHECK = os.environ.get("CHECK") == "1"
jobs = [(t, i) for i in range(35) for t in ("T1", "T2", "T5")]
k_, n_ = map(int, os.environ.get("SHARD", "0/1").split("/"))
if CHECK:
    jobs, k_, n_ = [("T1", 0)], 0, 1


def world(d, bodies, P):
    L = [P[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in bodies if b in P]
    return np.concatenate(L) if L else np.zeros((0, 3))


def strip(C, pts):
    if not len(C) or not len(pts):
        return C
    dist, _ = cKDTree(pts).query(C, distance_upper_bound=EXCL)
    return C[~np.isfinite(dist)]


for task, i in jobs[k_::n_]:
    outp = os.path.join(OUT, f"{task}_{i:02d}.npz")
    ref = {r["t"]: r for r in json.load(open(os.path.join(HERE, "main", "data19", f"{task}_{i:02d}.json")))["records"]}
    if os.path.exists(outp) and not CHECK:
        continue
    bddl = os.path.join(HERE, "main", "bddl_clutter", f"{task}_k2.bddl"); lang = TASKS[task][2]
    st = np.load(os.path.join(HERE, "main", "init_states_diag", f"{task}_k2_new2_stable.npz"))["diag"][i]
    A = np.load(os.path.join(HERE, "main", "runs", "C0_main11", f"{task}_k2_new2{i:02d}.npz"))["a"]
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256, camera_depths=True,
                             camera_names=["agentview", "robot0_eye_in_hand"], horizon=10 ** 7)
    twin = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=8, camera_widths=8, horizon=10 ** 7)
    env.seed(7); twin.seed(7); twin.reset()
    env.reset(); obs = env.set_init_state(st)
    for _ in range(10):
        obs, *_ = env.step(DUMMY)
    m, d = env.sim.model._model, env.sim.data._data
    rec = CollisionRecorder(TaskParts(task, m, d), m, d)
    shadow = F.make_filter("VIS", env, obs, task, {"margin_m": 0.0, "gamma": 0.5}, lang)
    cq = ConsequenceFilter(twin, task, env)
    td = twin.sim.data._data
    byst_adr = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == 0 and m.jnt_bodyid[j] in set(rec.bystanders)]
    robot_b = [b for b in range(m.nbody) if rec.is_robot[b]]
    tgt_b = [b for b in range(m.nbody) if rec.obj_root(b) in rec.p.target_roots]
    keep_b = [b for b in range(1, m.nbody) if not rec.is_robot[b] and b not in rec.bystanders and not rec.is_table[b]
              and (rec.obj_root(b) in rec.p.target_roots | rec.p.dest_roots or rec.root_name[b].startswith(rec.p.container_root))]
    P = {b: body_surface_points(m, b, include_visual=False, spacing=0.01) for b in set(robot_b + tgt_b + keep_b)}
    P = {b: p for b, p in P.items() if len(p)}
    eef = next(b for b in robot_b if m.body(b).name.endswith("eef")) if any(m.body(b).name.endswith("eef") for b in robot_b) else robot_b[-1]
    recs = []
    prev_obs = obs
    CAP = {k: [] for k in ("t", "agent", "agent_prev", "wrist", "wrist_prev", "actions", "label")}
    for k, a in enumerate(A):
        shadow.act(obs, np.zeros(7))
        if k % EVERY == 0 and k + H <= len(A):
            seq = [A[k + j] for j in range(H)]
            s_true = env.sim.get_state().flatten().copy()
            true = sorted(m.body(b).name for b in cq.predict(s_true, seq[0], seq[1:]))
            mp = shadow.guard.perception.map
            occ = mp.occupied & ~mp.table_surface()
            C0 = mp.grid.centres[occ.reshape(-1)]
            robot_now = world(d, robot_b, P)
            C_all = strip(C0, world(d, keep_b, P))
            C_ex = strip(C_all, robot_now)
            grip = float(np.sum(np.abs(obs["robot0_gripper_qpos"])))
            e0 = d.xpos[eef].copy()
            s = s_true.copy()
            for n, adr in enumerate(byst_adr):
                s[1 + adr:1 + adr + 3] = (5.0 + n, 5.0, 0.5)
            twin.env.timestep = 0; twin.env.done = False
            twin.sim.set_state_from_flattened(s); twin.sim.forward(); sync_internal(env, twin)
            steps, path, prev = [], 0.0, e0
            for j in range(H):
                twin.step(np.clip(np.asarray(seq[j], float), -1, 1).tolist())
                steps.append(world(td, robot_b + tgt_b, P))
                path += float(np.linalg.norm(td.xpos[eef] - prev)); prev = td.xpos[eef].copy()
            S = np.concatenate(steps)
            tS = cKDTree(S)
            dex = tS.query(C_ex)[0] if len(C_ex) else np.array([np.inf])
            dall = tS.query(C_all)[0] if len(C_all) else np.array([np.inf])
            first = 9
            if len(C_ex):
                tC = cKDTree(C_ex)
                for j, Sj in enumerate(steps):
                    if tC.query(Sj, distance_upper_bound=0.02)[0].min() <= 0.02:
                        first = j + 1; break
            dnow = float(cKDTree(C_all).query(robot_now)[0].min()) if len(C_all) else np.inf
            cap = lambda x: float(min(x, 1.0))
            act = np.asarray(seq, float)
            f = dict(min_ex=cap(dex.min()), min_all=cap(dall.min()),
                     **{f"n{r}": int((dex <= r / 100 + 1e-9).sum()) for r in (1, 2, 3, 4, 6)},
                     first2=first, now_dist=cap(dnow), n_vox=int(len(C_all)), path=path, eef_z=float(e0[2]), grip=grip,
                     act_mag=float(np.linalg.norm(act[:, :3], axis=1).mean()), grip_cmd=float(act[0, 6]),
                     held=float(grip > 0.002 and act[0, 6] > 0))
            recs.append(dict(t=k, true=true, f=f))
            r0 = ref[k]
            assert r0["true"] == true and all(abs(r0["f"][q] - f[q]) < 1e-6 for q in f), (task, i, k)
            CAP["t"].append(k); CAP["label"].append(bool(true))
            CAP["actions"].append(np.array([A[min(k + j, len(A) - 1)] for j in range(16)]))
            CAP["agent"].append(small(obs["agentview_image"])); CAP["agent_prev"].append(small(prev_obs["agentview_image"]))
            CAP["wrist"].append(small(obs["robot0_eye_in_hand_image"])); CAP["wrist_prev"].append(small(prev_obs["robot0_eye_in_hand_image"]))
            if CHECK:
                print(recs[-1], flush=True)
                if len(recs) == 3:
                    ref = {r["t"]: r["true"] for r in json.load(open(os.path.join(HERE, "main", "data16", "T1_00.json")))["records"]}
                    print("labels match (16):", all(ref[r["t"]] == r["true"] for r in recs)); sys.exit(0)
        prev_obs = obs
        obs, *_ = env.step(np.asarray(a, float).tolist())
    assert len(CAP["t"]) == len(ref)
    np.savez_compressed(outp, **{q: np.array(v) for q, v in CAP.items()})
    print(task, i, len(recs), flush=True)
    env.close(); twin.close()
