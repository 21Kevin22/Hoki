"""PREREG (17): swept-volume (SV) consequence prediction from the 3-D map. Offline, CPU only.
Replays the same 30 (11) C0 episodes and decision times as (16) (main/map2sim16.py). At each decision:
  * the robot's next 8 executed actions are rolled out in the twin from the true state with ALL bystanders removed
    (robot joints are measurable; target / destination / container poses are known, as in CQB / VIS);
  * the robot's collision-surface points and the target object's surface points (1 cm) over the 8 steps form the swept set;
  * bystander voxels = VIS occupancy map (2 cm, depth + FK) occupied, minus the table surface, minus voxels within 2 cm of
    the target / destination / container surfaces or of the robot's current surface;
  * min distance from the swept set to bystander-voxel centres is stored (prediction: <= delta, primary delta = 2 cm).
Ground truth = main/data16/<task>_<i>.json "true" at the same t. Writes main/data17/<task>_<i>.json.
Usage: SHARD=k/N [CHECK=1] python main/sweep17.py   (CHECK=1: first 3 decisions of T1 0, prints, writes nothing)"""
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
OUT = os.path.join(HERE, "main", "data17"); os.makedirs(OUT, exist_ok=True)
DUMMY = [0.0] * 6 + [-1.0]
EVERY, H, EXCL = 8, 8, 0.02
CHECK = os.environ.get("CHECK") == "1"
jobs = [(t, i) for t in ("T1", "T2", "T5") for i in range(10)]
k_, n_ = map(int, os.environ.get("SHARD", "0/1").split("/"))
if CHECK:
    jobs, k_, n_ = [("T1", 0)], 0, 1


def world(m, d, bodies, P):
    return np.concatenate([P[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in bodies if b in P] or [np.zeros((0, 3))])


for task, i in jobs[k_::n_]:
    outp = os.path.join(OUT, f"{task}_{i:02d}.json")
    if os.path.exists(outp) and not CHECK:
        continue
    truth = {r["t"]: r["true"] for r in json.load(open(os.path.join(HERE, "main", "data16", f"{task}_{i:02d}.json")))["records"]}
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
    cq = ConsequenceFilter(twin, task, env)                         # used for its warm-up only
    tm, td = twin.sim.model._model, twin.sim.data._data
    byst_adr = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == 0 and m.jnt_bodyid[j] in set(rec.bystanders)]
    robot_b = [b for b in range(m.nbody) if rec.is_robot[b]]
    tgt_b = [b for b in range(m.nbody) if rec.obj_root(b) in rec.p.target_roots]
    keep_b = [b for b in range(1, m.nbody) if not rec.is_robot[b] and b not in rec.bystanders
              and not rec.is_table[b] and (rec.obj_root(b) in rec.p.target_roots | rec.p.dest_roots
                                           or rec.root_name[b].startswith(rec.p.container_root))]
    P = {b: body_surface_points(m, b, include_visual=False, spacing=0.01) for b in set(robot_b + tgt_b + keep_b)}
    P = {b: p for b, p in P.items() if len(p)}
    recs = []
    for k, a in enumerate(A):
        shadow.act(obs, np.zeros(7))
        if k % EVERY == 0 and k + H <= len(A):
            mp = shadow.guard.perception.map
            occ = mp.occupied & ~mp.table_surface()
            C = mp.grid.centres[occ.reshape(-1)]
            ex = np.concatenate([world(m, d, keep_b, P), world(m, d, robot_b, P)])
            if len(C) and len(ex):
                dist, _ = cKDTree(ex).query(C, distance_upper_bound=EXCL)
                C = C[~np.isfinite(dist)]
            s = env.sim.get_state().flatten().copy()
            for n, adr in enumerate(byst_adr):                      # bystanders removed from the robot-only rollout
                s[1 + adr:1 + adr + 3] = (5.0 + n, 5.0, 0.5)
            twin.env.timestep = 0; twin.env.done = False
            twin.sim.set_state_from_flattened(s); twin.sim.forward(); sync_internal(env, twin)
            sweep = []
            for j in range(H):
                twin.step(np.clip(np.asarray(A[k + j], float), -1, 1).tolist())
                sweep.append(world(tm, td, robot_b + tgt_b, P))
            S = np.concatenate(sweep)
            md = float(cKDTree(C).query(S)[0].min()) if len(C) else float("inf")
            if k not in truth:
                raise SystemExit(f"decision t={k} not in data16 ({task} {i})")
            recs.append(dict(t=k, true=truth[k], min_dist_m=round(md, 4), n_byst_vox=int(len(C)), n_sweep=int(len(S))))
            if CHECK:
                print(recs[-1], "robot pts/step", len(world(tm, td, robot_b, P)), "target pts", len(world(tm, td, tgt_b, P)),
                      "eef now", np.round(d.xpos[[b for b in robot_b if m.body(b).name.endswith("eef")][0]], 3) if any(m.body(b).name.endswith("eef") for b in robot_b) else "-", flush=True)
                if len(recs) == 3:
                    sys.exit(0)
        obs, *_ = env.step(np.asarray(a, float).tolist())
    if len(recs) != len(truth):
        raise SystemExit(f"decision count mismatch {len(recs)} vs {len(truth)} ({task} {i})")
    json.dump(dict(task=task, idx=i, records=recs), open(outp, "w"))
    print(task, i, len(recs), flush=True)
    env.close(); twin.close()
