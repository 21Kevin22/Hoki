"""(78) probe helper (not counted): two images per state with the containers closed, no robot motion:
  <i>_mwfront.png  = a camera facing the stacked microwaves' doors, <i>_cabfront.png = a camera facing the cabinet's drawers.
The unused 'galleryview' camera is moved (cam_pos / cam_quat) by look-at from the other container's side.
  bash main/sim76_adam.sh render78_fronts python main/render78_fronts.py --idx 0,7,15,30,45"""
import argparse, pathlib, sys
import numpy as np, mujoco
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import probe76 as P
import run_abl70 as R
ap = argparse.ArgumentParser(); ap.add_argument("--idx", default="0"); ap.add_argument("--npz", default="main77")
ap.add_argument("--back", type=float, default=0.55); ap.add_argument("--up", type=float, default=0.20); ap.add_argument("--fovy", type=float, default=60)
a = ap.parse_args()
Z = np.load(HERE / "main" / "init_states_hidden" / f"{a.npz}.npz")
out = HERE / "main" / "runs" / "render78_fronts"; out.mkdir(parents=True, exist_ok=True)
env = P.make_env(256); env.seed(7)


def shoot(target, toward, name):
    m, d = env.sim.model._model, env.sim.data._data; cid = m.camera("galleryview").id
    v = toward - target; v[2] = 0; v /= np.linalg.norm(v)
    p = target + a.back * v + np.array([0, 0, a.up]); f = target - p; f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, f)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.column_stack([right, up, -f]).ravel())
    # cam_pos / cam_quat are relative to the camera's parent body (world for galleryview)
    assert m.cam_bodyid[cid] == 0
    m.cam_pos[cid], m.cam_quat[cid], m.cam_fovy[cid] = p, q, a.fovy
    mujoco.mj_forward(m, d)
    Image.fromarray(env.sim.render(camera_name="galleryview", width=256, height=256)[::-1, ::-1]).save(name)


for i in map(int, a.idx.split(",")):
    env.reset(); env.set_init_state(Z["states"][i])
    for _ in range(R.WAIT):
        env.step(R.DUMMY)
    d = env.sim.data._data   # robosuite rebuilds the sim on reset: take it after
    mw = np.mean([d.body(f"{w}_main").xpos for w in P.MWS.values()], 0)
    cab = d.body(f"{R.CAB}_main").xpos.copy()
    shoot(mw.copy(), cab.copy(), out / f"{i}_mwfront.png")
    shoot(cab.copy(), mw.copy(), out / f"{i}_cabfront.png")
    print("done", i, mw.round(3).tolist(), cab.round(3).tolist(), flush=True)
