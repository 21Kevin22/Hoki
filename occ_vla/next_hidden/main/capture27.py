"""PREREG (27): CPU replay of the (19) episodes (C0_main11, T1/T2/T5 @k2 new2 0-34) writing, at the same decision times as
main/data19 (every 8 steps, k + 8 <= len(A)): upright 128 px agentview / wrist frames at k and k-1, the next 16 executed
actions (padded with the last), the eef position (checked against the recorded run) and the (19) label.
Writes main/data27/<task>_<i>.npz. Usage: SHARD=k/N python main/capture27.py"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from libero.libero.envs import OffScreenRenderEnv
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "main", "data27"); os.makedirs(OUT, exist_ok=True)
DUMMY = [0.0] * 6 + [-1.0]
EVERY, H, HU = 8, 8, 16
jobs = [(t, i) for i in range(35) for t in ("T1", "T2", "T5")]
k_, n_ = map(int, os.environ.get("SHARD", "0/1").split("/"))
for task, i in jobs[k_::n_]:
    outp = os.path.join(OUT, f"{task}_{i:02d}.npz")
    if os.path.exists(outp):
        continue
    lab = {r["t"]: bool(r["true"]) for r in json.load(open(os.path.join(HERE, "main", "data19", f"{task}_{i:02d}.json")))["records"]}
    st = np.load(os.path.join(HERE, "main", "init_states_diag", f"{task}_k2_new2_stable.npz"))["diag"][i]
    run = np.load(os.path.join(HERE, "main", "runs", "C0_main11", f"{task}_k2_new2{i:02d}.npz"))
    A, E = run["a"], run["eef"]
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(HERE, "main", "bddl_clutter", f"{task}_k2.bddl"), camera_heights=128,
                             camera_widths=128, camera_names=["agentview", "robot0_eye_in_hand"], horizon=10 ** 7)
    env.seed(7); env.reset(); obs = env.set_init_state(st)
    for _ in range(10):
        obs, *_ = env.step(DUMMY)
    prev = obs
    R = {k: [] for k in ("t", "agent", "agent_prev", "wrist", "wrist_prev", "actions", "label", "eef_err_mm")}
    for k, a in enumerate(A):
        if k % EVERY == 0 and k + H <= len(A):
            seq = np.array([A[min(k + j, len(A) - 1)] for j in range(HU)])
            R["t"].append(k); R["label"].append(lab[k]); R["actions"].append(seq)
            R["agent"].append(obs["agentview_image"][::-1].copy()); R["agent_prev"].append(prev["agentview_image"][::-1].copy())
            R["wrist"].append(obs["robot0_eye_in_hand_image"][::-1].copy()); R["wrist_prev"].append(prev["robot0_eye_in_hand_image"][::-1].copy())
            R["eef_err_mm"].append(float(np.linalg.norm(obs["robot0_eef_pos"] - E[k]) * 1000))
        prev = obs
        obs, *_ = env.step(np.asarray(a, float).tolist())
    assert len(R["t"]) == len(lab), (task, i, len(R["t"]), len(lab))
    np.savez_compressed(outp, **{k: np.array(v) for k, v in R.items()})
    print(task, i, len(R["t"]), "max eef err mm", round(max(R["eef_err_mm"]), 3), flush=True)
    env.close()
