"""Slides: re-play saved executed actions (npz 'a') of chosen episodes from the same initial state and record agentview video.
Checks that the replay reproduces the recorded outcome (bystander max displacement). CPU (osmesa).
Usage: python main/replay_video.py <out_dir> <tag>/<episode> ..."""
import os, sys, json
import numpy as np, imageio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from libero.libero.envs import OffScreenRenderEnv
from tasks import TASKS
from parts import TaskParts
from collisions import CollisionRecorder
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUMMY = [0.0] * 6 + [-1.0]
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for spec in sys.argv[2:]:
    tag, ep = spec.split("/")
    task = ep.split("_")[0]; i = int(ep[-2:])
    bddl = os.path.join(HERE, "main", "bddl_clutter", f"{task}_k2.bddl")
    st = np.load(os.path.join(HERE, "main", "init_states_diag", f"{task}_k2_new2_stable.npz"))["diag"][i]
    A = np.load(os.path.join(HERE, "main", "runs", tag, ep + ".npz"))["a"]
    ref = json.load(open(os.path.join(HERE, "main", "runs", tag, ep + ".json")))
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256, camera_names=["agentview"], horizon=10 ** 7)
    env.seed(7); env.reset(); obs = env.set_init_state(st)
    m, d = env.sim.model._model, env.sim.data._data
    rec = CollisionRecorder(TaskParts(task, m, d), m, d)
    for t in range(10):
        obs, *_ = env.step(DUMMY); rec.step(t)
    rec.rebase()
    frames = [obs["agentview_image"][::-1, ::-1].copy()]
    done = False
    for k, a in enumerate(A):
        obs, _, done, _ = env.step(np.asarray(a, float).tolist()); rec.step(10 + k)
        frames.append(obs["agentview_image"][::-1, ::-1].copy())
        if done:
            break
    s = rec.summary()
    imageio.mimwrite(os.path.join(out, f"{tag}__{ep}.mp4"), frames, fps=20, quality=7, macro_block_size=8)
    print(json.dumps(dict(spec=spec, frames=len(frames), replay_done=bool(done), ref_success=ref["success"],
                          replay_moved_m=round(s["bystander_max_disp_m"], 4), ref_moved_m=round(ref["collision"]["bystander_max_disp_m"], 4))), flush=True)
    env.close()
