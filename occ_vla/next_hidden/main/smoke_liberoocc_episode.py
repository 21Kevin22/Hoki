"""Whole-episode wiring smoke for run_liberoocc on a STOCK libero_10 scene (no LIBERO-Occ on Hinton), with a stand-in
policy client (no pi0.5, no GPU policy): every condition runs run_closed_loop.run_episode end to end through the
patches of run_liberoocc.install. Checks: no crash; json written; occluder block present; CBF corrects; CQBGC predicts
fixture contact and sends guided re-queries. Placement = env.reset() sample (no init files). 'Occluder' = wine_rack_1."""
import os, sys, json, pathlib, shutil
import numpy as np, torch
_tl = torch.load; torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
sys.path.insert(0, "/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main")
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import run_liberoocc as R
import run_closed_loop as rcl
cond = sys.argv[1]; out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
t = benchmark.get_benchmark_dict()["libero_10"]().get_task(3)
bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
extra = dict(camera_segmentations="instance") if cond == "CBF" else {}
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256,
                         camera_names=["agentview", "robot0_eye_in_hand"], horizon=R.MAX + 100, camera_depths=True, **extra)
env.seed(0); env.reset()
ooi = list(env.env.obj_of_interest)
m = env.sim.model._model
rack = [m.body(b).name for b in range(m.nbody) if m.body(m.body_rootid[b]).name.startswith("wine_rack")]
holder = R.install(ooi, rack, cond, 7)
state = env.sim.get_state().flatten().copy()
twin = None
if cond in ("CQB", "CQBG", "CQBGC"):
    twin = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=8, camera_widths=8, horizon=10 ** 7); twin.seed(0); twin.reset()
rack_pos = env.sim.data.body_xpos[env.sim.model.body_name2id(rack[0])].copy()

class Client:                       # stand-in policy: steer the eef at the rack (the case every filter must handle)
    n = 0
    def infer(self, el):
        Client.n += 1
        p = np.asarray(el["observation/state"][:3], float)
        v = rack_pos - p; v = v / max(np.linalg.norm(v), 1e-6)
        if "guide_points" in el:
            Client.guided = getattr(Client, "guided", 0) + 1
            v = v + np.array([0, 0, 1.0])
        a = np.concatenate([np.clip(v, -1, 1), [0, 0, 0, -1.0]])
        return {"actions": np.tile(a, (10, 1))}

rcl.TASKS["OCC_smoke"] = ("libero_10_occluded", None, t.language); rcl.MAX_STEPS["libero_10_occluded"] = 60
params = {"margin_m": 0.005, "gamma": 0.5, "lam": 0.1} if cond != "C0" else {}
inner = "CQBG" if cond == "CQBGC" else cond
R.OccRecorder.INSTANCES.clear()
r = rcl.run_episode(env, Client(), "OCC_smoke", state, inner, str(out / f"smoke_{cond}"), params=params, twin=twin)
print(json.dumps(dict(cond=cond, steps=r["steps"], corrected=r["corrected_steps"], occ=r["collision"]["occluder"],
                      cq=r["cq"], guided=r["guided"], cbf=holder["cbf"].summary() if "cbf" in holder else None,
                      n_infer=Client.n, guided_queries=getattr(Client, "guided", 0)), default=str))
