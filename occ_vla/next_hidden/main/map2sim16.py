"""PREREG (16): can a simulator assembled from the 3-D map predict CQB's consequences? Offline, CPU only.
Replays (11) C0 episodes (clutter T1/T2/T5 @k2, new2 states 0-9) with the saved executed actions. A VIS safety layer runs
in SHADOW mode only to build the camera occupancy map (its action is never executed). Every 8 steps:
  * L1 estimate: for every movable body (known shape = its true surface points, TRUE orientation), its position is
    tracked by translation-only ICP onto the map's occupied voxel centres (5 iterations, matches within 3 cm, >= 5 matches);
    a body is added when >= 5 of its points (at its true pose) lie within 3 cm of occupied voxels (detector assumption);
    bodies never seen are removed from the estimated sim (moved far away);
  * the next 8 executed actions are rolled out in the twin from the TRUE state and from the ESTIMATED state (CQB's
    ConsequenceFilter.predict), giving the sets of bystanders moved > 1 mm.
Writes main/data16/<task>_<i>.json. Usage: SHARD=k/N python main/map2sim16.py"""
import os, sys, json
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from libero.libero.envs import OffScreenRenderEnv
from tasks import TASKS, bddl_path
from parts import TaskParts
from collisions import CollisionRecorder
from consequence import ConsequenceFilter
import filters as F
from stowsafe.spheres import body_surface_points

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "main", "data16"); os.makedirs(OUT, exist_ok=True)
DUMMY = [0.0] * 6 + [-1.0]
EVERY, H, R_MATCH, MIN_MATCH = 8, 8, 0.03, 5
jobs = [(t, i) for t in ("T1", "T2", "T5") for i in range(10)]
k_, n_ = map(int, os.environ.get("SHARD", "0/1").split("/"))

for task, i in jobs[k_::n_]:
    outp = os.path.join(OUT, f"{task}_{i:02d}.json")
    if os.path.exists(outp):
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
    free = {}
    for j in range(m.njnt):
        if m.jnt_type[j] == 0:
            b = m.jnt_bodyid[j]
            if not rec.is_robot[b]:
                free[b] = m.jnt_qposadr[j]
    pts = {b: body_surface_points(m, b, include_visual=False, spacing=0.01) for b in free}
    pts = {b: p for b, p in pts.items() if len(p)}
    est, seen_ever = {}, set()
    recs = []
    for k, a in enumerate(A):
        shadow.act(obs, np.zeros(7))
        if k % EVERY == 0 and k + H <= len(A):
            mp = shadow.guard.perception.map
            occ = mp.occupied & ~mp.table_surface()
            C = mp.grid.centres[occ.reshape(-1)]
            tree = cKDTree(C) if len(C) else None
            errs = {}
            for b, P in pts.items():
                R = d.xmat[b].reshape(3, 3)
                if tree is None:
                    continue
                if b not in est:                                   # detector assumption: start at the true pose if seen
                    dist, _ = tree.query(P @ R.T + d.xpos[b], distance_upper_bound=R_MATCH)
                    if np.isfinite(dist).sum() >= MIN_MATCH:
                        est[b] = d.xpos[b].copy(); seen_ever.add(b)
                    continue
                p = est[b].copy()
                for _ in range(5):
                    W = P @ R.T + p
                    dist, idx = tree.query(W, distance_upper_bound=R_MATCH)
                    ok = np.isfinite(dist)
                    if ok.sum() < MIN_MATCH:
                        break
                    p = p + (C[idx[ok]] - W[ok]).mean(0)
                est[b] = p
                errs[m.body(b).name] = round(float(np.linalg.norm(p - d.xpos[b]) * 1000), 1)
            s_true = env.sim.get_state().flatten().copy()
            s_est = s_true.copy()
            far = 0
            for b, adr in free.items():
                q0 = 1 + adr                                       # flattened state = [time, qpos, qvel]
                if b in est:
                    s_est[q0:q0 + 3] = est[b]
                else:
                    s_est[q0:q0 + 3] = (5.0 + far, 5.0, 0.5); far += 1
            seq = [A[k + j] for j in range(H)]
            mt = cq.predict(s_true, seq[0], seq[1:])
            me = cq.predict(s_est, seq[0], seq[1:])
            recs.append(dict(t=k, true=sorted(m.body(b).name for b in mt), est=sorted(m.body(b).name for b in me),
                             err_mm=errs, n_est=len(est)))
        obs, *_ = env.step(np.asarray(a, float).tolist())
    json.dump(dict(task=task, idx=i, records=recs, never_seen=sorted(m.body(b).name for b in pts if b not in seen_ever)),
              open(outp, "w"))
    print(task, i, len(recs), flush=True)
    env.close(); twin.close()
