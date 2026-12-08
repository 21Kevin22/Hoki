import os, sys, json
import numpy as np, torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
sys.path.insert(0, "/home/ubuntu/slocal1/Hoki/occ_vla/scripts"); sys.path.insert(0, "main")
import register_libero_occ_suites  # noqa
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import run_liberoocc as R
import filters as F
ts = benchmark.get_benchmark_dict()["libero_10_occluded"]()
class G:  # minimal guard stub: only .held.update is touched in __init__
    class held: update = None
for ti in range(10):
    task = ts.get_task(ti)
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                             camera_heights=8, camera_widths=8)
    env.seed(7); env.reset()
    ooi = list(env.env.obj_of_interest)
    R.install(ooi, [], "CQB", 7)
    m, d = env.sim.model._model, env.sim.data._data
    o = F.OracleHeld(G(), R.OccParts(ooi), m, d)
    print(json.dumps(dict(task=ti, cls=type(o).__name__, targets=ooi, held_candidates=sorted(o.pts),
                          npts={k: len(v[1]) for k, v in o.pts.items()}, held_now=sorted(o.rec._held()))), flush=True)
    env.close()
