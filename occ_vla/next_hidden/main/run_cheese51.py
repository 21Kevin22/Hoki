"""PREREG_main.md (51): can frozen pi0.5 put the cream cheese on the plate (untrained combination) in the (47) LIBERO-Goal
scene? Record only; C0 (no safety layer). Wrapper around run_closed_loop.run_episode (that file is not edited).
  P  "put the cream cheese on the plate"   goal On(cream_cheese_1, plate_1)              main/bddl_cheese51/P.bddl
  B  "put the cream cheese in the bowl"    goal On(cream_cheese_1, akita_black_bowl_1)   main/bddl_cheese51/B.bddl  (trained)
States: drawer47_dev.npz H1 (dev, 10).
python main/run_cheese51.py --cond P --idx 0-9      (needs a pi0.5 server on PORT)
"""
import argparse, json, os, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import tasks, parts
tasks.TASKS["T51P"] = ("libero_goal", 3, "put the cream cheese on the plate")
tasks.TASKS["T51B"] = ("libero_goal", 3, "put the cream cheese in the bowl")
parts.TASK_CONTAINER["T51P"] = ("plate_1", None); parts.TARGETS["T51P"] = ["cream_cheese_1"]
parts.TASK_CONTAINER["T51B"] = ("akita_black_bowl_1", None); parts.TARGETS["T51B"] = ["cream_cheese_1"]
import run_closed_loop as rcl
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy as _wcp

CONDS = {"P": ("T51P", "bddl_cheese51/P.bddl"), "B": ("T51B", "bddl_cheese51/B.bddl")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=CONDS); ap.add_argument("--idx", default="0-9")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    a = ap.parse_args()
    task, bddl = CONDS[a.cond]
    assert rcl.TASKS is tasks.TASKS and rcl.TASKS[task]
    states = np.load(HERE / "main" / "init_states_hidden" / "drawer47_dev.npz")["H1"]
    env = OffScreenRenderEnv(bddl_file_name=str(HERE / "main" / bddl), camera_heights=256, camera_widths=256, camera_depths=True,
                             camera_names=["agentview", "robot0_eye_in_hand"], horizon=rcl.MAX_STEPS["libero_goal"] + 50)
    env.seed(7)
    client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port)
    out = HERE / "main" / "runs" / f"cheese51_{a.cond}"; out.mkdir(parents=True, exist_ok=True)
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
