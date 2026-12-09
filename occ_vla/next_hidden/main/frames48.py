"""PREREG (48): images + labels for "needed vs over-conservative CBF correction" from the (29) CQBG records.
Replays the recorded actions a from the same init state (no pi0.5). At every corrected step (||a[:3]-u[:3]|| > 0.05,
filters.CORRECTED) saves the 256 px agentview image (openpi orientation) taken before the step, and the label
branch_would_collide(twin, task, state, u[k:k+5]) (needed = 1, over-conservative = 0).
Dev scenes only (T1/T2/T5 @k2 new2 / near). CPU.
  python main/frames48.py --task T1 --out results/q48
"""
import argparse, json, glob, os, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import run_closed_loop as R          # same env set-up and branch function as the records
from PIL import Image
from libero.libero.envs import OffScreenRenderEnv
from filters import CORRECTED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--out", default=str(HERE / "results" / "q48"))
    ap.add_argument("--runs", default=str(HERE / "main" / "runs" / "CQBG_main29")); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out); (out / "frames").mkdir(parents=True, exist_ok=True)
    bddl = str(HERE / "main" / "bddl_clutter" / f"{a.task}_k2.bddl")
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256, camera_names=["agentview"],
                             horizon=R.MAX_STEPS[R.TASKS[a.task][0]] + 50); env.seed(7)
    twin = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=8, camera_widths=8, horizon=10 ** 7); twin.seed(7); twin.reset()
    files = sorted(glob.glob(f"{a.runs}/{a.task}_k2_*.json"))[: a.limit or None]
    fo = open(out / f"labels_{a.task}.jsonl", "w"); summ = []
    for f in files:
        r = json.load(open(f)); d = np.load(f[:-5] + ".npz"); u, act, eef = d["u"], d["a"], d["eef"]
        stem = pathlib.Path(f).stem; split = "near" if "_near" in stem else "new2"; i = int(stem[-2:])
        S = np.load(HERE / "main" / "init_states_diag" / f"{a.task}_k2_{split}_stable.npz")["diag"]
        env.reset(); obs = env.set_init_state(S[i])
        for _ in range(R.NUM_WAIT):
            obs, *_ = env.step(R.DUMMY)
        dev0 = float(np.linalg.norm(obs["robot0_eef_pos"] - eef[0]))
        if dev0 > 0.01:
            summ.append(dict(ep=stem, excluded=True, dev0=dev0)); print(json.dumps(summ[-1]), flush=True); continue
        corr = np.linalg.norm(act[:, :3] - u[:, :3], axis=1) > CORRECTED
        n = dict(needed=0, over=0); maxdev = 0.0
        for k in range(len(act)):
            maxdev = max(maxdev, float(np.linalg.norm(obs["robot0_eef_pos"] - eef[k])))
            if corr[k]:
                lab = int(R.branch_would_collide(twin, a.task, env.sim.get_state().flatten().copy(), list(u[k:k + R.BRANCH_STEPS])))
                fn = f"{stem}_k{k:04d}.png"
                Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).save(out / "frames" / fn)
                n["needed" if lab else "over"] += 1
                fo.write(json.dumps(dict(task=a.task, split=split, ep=stem, k=k, label=lab,
                                         corr_norm=round(float(np.linalg.norm(act[k, :3] - u[k, :3])), 4), file=fn)) + "\n"); fo.flush()
            obs, *_ = env.step(act[k].tolist())
        b = r.get("branch") or {}
        summ.append(dict(ep=stem, excluded=False, dev0=round(dev0, 4), max_dev=round(maxdev, 4), needed=n["needed"], over=n["over"],
                         rec_needed=b.get("justified", 0), rec_over=b.get("over_conservative", 0)))
        print(json.dumps(summ[-1]), flush=True)
    json.dump(summ, open(out / f"summary_{a.task}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
