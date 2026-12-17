"""(78) probe helper (not counted): render every scene camera at the episode start of main77 states (containers closed),
to find a view where both the microwaves and the cabinet drawers are clearly visible. No robot motion.
  bash main/sim76_adam.sh main/render78_cams.py --idx 0,7"""
import argparse, pathlib, sys
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import probe76 as P
import run_abl70 as R
ap = argparse.ArgumentParser(); ap.add_argument("--idx", default="0"); ap.add_argument("--npz", default="main77")
ap.add_argument("--cams", default=""); ap.add_argument("--side", type=int, default=256)
a = ap.parse_args()
Z = np.load(HERE / "main" / "init_states_hidden" / f"{a.npz}.npz")
out = HERE / "main" / "runs" / "render78_cams"; out.mkdir(parents=True, exist_ok=True)
env = P.make_env(256); env.seed(7)
m = env.sim.model._model
cams = a.cams.split(",") if a.cams else [m.camera(i).name for i in range(m.ncam)]
print("cameras:", cams, flush=True)
for i in map(int, a.idx.split(",")):
    env.reset(); env.set_init_state(Z["states"][i])
    for _ in range(R.WAIT):
        env.step(R.DUMMY)
    for c in cams:
        img = env.sim.render(camera_name=c, width=a.side, height=a.side)[::-1, ::-1]
        Image.fromarray(img).save(out / f"{i}_{c}.png")
    print("done", i, flush=True)
