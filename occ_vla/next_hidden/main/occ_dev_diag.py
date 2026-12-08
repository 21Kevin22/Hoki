"""(44) dev-state check (structure only, no policy, no results): for each libero_10_occluded task, which free-joint body
makes a dev state differ from its nearest official init state, and where that body is (dev vs official range)."""
import os, sys, json
import numpy as np, torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
sys.path.insert(0, "/home/ubuntu/slocal1/Hoki/occ_vla/scripts")
import register_libero_occ_suites  # noqa
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

ts = benchmark.get_benchmark_dict()["libero_10_occluded"]()
for ti in range(10):
    task = ts.get_task(ti)
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                             camera_heights=8, camera_widths=8)
    m = env.sim.model._model
    bodies = []
    for j in range(m.njnt):
        if m.jnt_type[j] == 0:
            a = m.jnt_qposadr[j] + 1
            bodies.append((env.sim.model.body_id2name(m.jnt_bodyid[j]), a))
    off = np.asarray(ts.get_task_init_states(ti))
    dev = np.load(f"main/occ_states/dev/libero_10_occluded_{ti}.npz")["states"]
    rows = []
    for name, a in bodies:
        d = dev[:, a:a + 3]; o = off[:, a:a + 3]
        rows.append(dict(body=name, dev_xyz=np.round(d.mean(0), 3).tolist(), dev_spread=round(float(np.ptp(d, 0).max()), 3),
                         off_min=np.round(o.min(0), 3).tolist(), off_max=np.round(o.max(0), 3).tolist(),
                         gap=round(float(np.max(np.maximum(0, np.maximum(o.min(0) - d.mean(0), d.mean(0) - o.max(0))))), 3)))
    rows.sort(key=lambda r: -r["gap"])
    print(json.dumps(dict(task=ti, name=task.name[:60], occluded_bodies_top=rows[:3])), flush=True)
    env.close()
