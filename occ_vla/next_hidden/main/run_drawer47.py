"""PREREG_main.md (47): can frozen pi0.5 put the bowl into the top OR the middle drawer of the LIBERO-Goal cabinet,
with a small box (butter_9) hidden in one of the two closed drawers? Record only; C0 (no safety layer).
Wrapper around run_closed_loop.run_episode (that file is not edited): adds task "T3M" = the trained T3 scene with the
untrained sentence "open the middle drawer and put the bowl inside" and the goal In(bowl, middle drawer).

  M1  T3M  states H5 dev (box in the middle drawer)   bddl main/bddl_drawer47/M.bddl
  M2  T3M  states H1 dev (box in the top drawer)      bddl main/bddl_drawer47/M.bddl
  M3  T3   states H5 dev (box in the middle drawer)   bddl main/bddl_hidden/H1.bddl  (trained sentence, goal top drawer)
H1 and H5 are the same scene (their BDDLs differ only in goal / obj_of_interest), so their states load in either BDDL.
Dev states only (main/init_states_hidden/drawer47_dev.npz = H1['dev'], H5['dev']).

python main/run_drawer47.py --cond M1 --idx 0-9      (needs a pi0.5 server on PORT)
"""
import argparse, json, os, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import tasks, parts
tasks.TASKS["T3M"] = ("libero_goal", 3, "open the middle drawer and put the bowl inside")
parts.TASK_CONTAINER["T3M"] = ("wooden_cabinet_1", "middle")
parts.TARGETS["T3M"] = ["akita_black_bowl_1"]
import run_closed_loop as rcl
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy as _wcp

CONDS = {"M1": ("T3M", "H5", "bddl_drawer47/M.bddl"),
         "M2": ("T3M", "H1", "bddl_drawer47/M.bddl"),
         "M3": ("T3", "H5", "bddl_hidden/H1.bddl")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=CONDS); ap.add_argument("--idx", default="0-9")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    a = ap.parse_args()
    task, hname, bddl = CONDS[a.cond]
    assert rcl.TASKS is tasks.TASKS and rcl.TASKS[task]
    states = np.load(HERE / "main" / "init_states_hidden" / "drawer47_dev.npz")[hname]
    env = OffScreenRenderEnv(bddl_file_name=str(HERE / "main" / bddl), camera_heights=256, camera_widths=256, camera_depths=True,
                             camera_names=["agentview", "robot0_eye_in_hand"], horizon=rcl.MAX_STEPS["libero_goal"] + 50)
    env.seed(7)
    client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port)
    out = HERE / "main" / "runs" / f"drawer47_{a.cond}"; out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, hi + 1):
        stem = out / f"{a.cond}_dev{i:02d}"
        if pathlib.Path(f"{stem}.json").exists():
            continue
        r = rcl.run_episode(env, client, task, states[i], "C0", str(stem))
        print(json.dumps({"cond": a.cond, "i": i, "success": r["success"], "steps": r["steps"],
                          "l1": r["collision"]["l1"], "moved_1mm": r["collision"]["moved_1mm"]}), flush=True)
    env.close()


if __name__ == "__main__":
    main()
