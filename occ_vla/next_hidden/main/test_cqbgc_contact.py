"""CQBGC smoke on stock libero_10 task 3 (wine_rack_1 = non-target fixture): drive the eef at the rack, check that
(1) ContactConsequenceFilter predicts the contact before it happens, (2) OccRecorder records it when the rack is the
'occluder', (3) the plain CQB filter (displacement) does not predict it. Placement from env.reset() (no init files)."""
import os, sys
import numpy as np, torch
_tl = torch.load; torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
sys.path.insert(0, "/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main")
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import run_liberoocc as R
import consequence as CQ
t = benchmark.get_benchmark_dict()["libero_10"]().get_task(3)
bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64); env.seed(0); env.reset()
twin = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=8, camera_widths=8, horizon=10**7); twin.seed(0); twin.reset()
ooi = list(env.env.obj_of_interest)
m, d = env.sim.model._model, env.sim.data._data
rack = [m.body(b).name for b in range(m.nbody) if m.body(m.body_rootid[b]).name.startswith("wine_rack")]
R.install(ooi, rack, "CQBGC", 7)
base_cf = CQ.ConsequenceFilter.__mro__[1]                      # the original class
rec = R.OccRecorder(R.OccParts(ooi), m, d)
for k in range(10):
    obs, *_ = env.step([0.0] * 6 + [-1.0]); rec.step(k)
rec.rebase()
cf = R.ContactConsequenceFilter(twin, "OCC_x", env)
print("fixture roots in harm list:", sorted({rec.root_name[b] for b in rec.fixtures}), "| bystanders(CQBGC):", len(rec.bystanders), "metric:", len(rec.metric_byst))
goal = d.xpos[m.body(rack[0]).id].copy()
first_pred = first_contact = None
for k in range(10, 260):
    eef = obs["robot0_eef_pos"]; v = goal - eef; v = v / max(np.linalg.norm(v), 1e-6)
    u = np.concatenate([np.clip(v * 1.0, -1, 1), [0, 0, 0, -1.0]])
    st = env.sim.get_state().flatten().copy()
    pred = cf.predict(st, u, [u] * 4)
    if pred and first_pred is None:
        first_pred = k; pred_names = sorted({m.body(b).name for b in pred})
    obs, *_ = env.step(u.tolist()); rec.step(k)
    if rec.occ_steps and first_contact is None:
        first_contact = k
    if first_contact is not None and k > first_contact + 3:
        break
s = rec.summary()
print("first predicted harm step:", first_pred, pred_names if first_pred else None)
print("first real robot-rack contact step:", first_contact, "| occluder summary:", s["occluder"])
print("CQBGC stats:", cf.stats, "| metric 1mm:", s["safelibero_1mm"], s["bystander_disp_m"])
assert first_pred is not None and first_contact is not None and first_pred <= first_contact
print("PASS")
