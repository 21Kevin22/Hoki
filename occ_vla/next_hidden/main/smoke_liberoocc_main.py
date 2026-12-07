"""run_liberoocc.main() end to end on a STOCK libero_10 scene (Hinton: no LIBERO-Occ, no official init files), with a
stand-in client, 30-step episodes, and output under <out>/main/runs. Checks the main loop: --params check, dev states +
--idx range, atomic write (<stem>.partial.* -> <stem>.*), extra json fields, resume skip, lock message, STOP file.
Usage: python main/smoke_liberoocc_main.py <out_dir> [COND]"""
import os, sys, json, pathlib, types, subprocess
import numpy as np, torch
_tl = torch.load; torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.modules["register_libero_occ_suites"] = types.ModuleType("register_libero_occ_suites")
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import run_liberoocc as R
import run_closed_loop as rcl
out = pathlib.Path(sys.argv[1]); cond = sys.argv[2] if len(sys.argv) > 2 else "CQBGC"
(out / "results").mkdir(parents=True, exist_ok=True); rcl.HERE = out
R.SUITE, R.MAX = "libero_10", 30
R.find_occluders = lambda task, stock: ["wine_rack_1_main"]
t = benchmark.get_benchmark_dict()["libero_10"]().get_task(3)
e = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file), camera_heights=8, camera_widths=8)
st, seeds = [], []
for s in (900, 901, 902):
    np.random.seed(s); e.seed(s); e.reset(); st.append(e.sim.get_state().flatten().copy()); seeds.append(s)
e.close()
sd = out / "states"; sd.mkdir(exist_ok=True)
np.savez(sd / "libero_10_3.npz", states=np.array(st), seeds=np.array(seeds))
rack = None
class Client:
    def __init__(self, *a, **k): pass
    def infer(self, el):
        p = np.asarray(el["observation/state"][:3], float); v = np.array([0.0, 0.3, 0.0]) - p
        v = v / max(np.linalg.norm(v), 1e-6) + (np.array([0, 0, 1.0]) if "guide_points" in el else 0)
        return {"actions": np.tile(np.concatenate([np.clip(v, -1, 1), [0, 0, 0, -1.0]]), (10, 1))}
R._wcp.WebsocketClientPolicy = Client
runs = out / "main" / "runs" / f"{cond}_smoke"
def run(*extra):
    sys.argv = ["run_liberoocc.py", "--task", "libero_10:3", "--split", "dev", "--states", str(sd), "--cond", cond, "--tag", "smoke", *extra]
    R.main()
# 1. bad --params must be refused
try:
    run("--idx", "0-0", "--params", '{"margin_m": 0.01}'); raise SystemExit("FAIL: bad params accepted")
except AssertionError as ex:
    print("ok: bad params refused:", str(ex)[:80])
# 2. idx outside the 3 dev states refused
try:
    run("--idx", "0-5"); raise SystemExit("FAIL: idx 0-5 accepted with 3 states")
except AssertionError as ex:
    print("ok: idx range refused:", str(ex)[:80])
# 3. a stale lock on ep01 is reported and skipped; ep00 runs and is written atomically
runs.mkdir(parents=True, exist_ok=True); (runs / "OCC_3_dev_ep01.lock").write_text("deadhost 1\n")
run("--idx", "0-1")
files = sorted(p.name for p in runs.iterdir())
print("files:", files)
assert "OCC_3_dev_ep00.json" in files and not any("partial" in f for f in files) and "OCC_3_dev_ep01.json" not in files
J = json.load(open(runs / "OCC_3_dev_ep00.json"))
print("json:", {k: J[k] for k in ("cond", "split", "ep", "state_source", "stride", "occluders", "params", "steps", "max_steps")},
      "occluder:", J["collision"]["occluder"])
assert J["cond"] == cond and J["split"] == "dev" and J["state_source"]["seeds"] == seeds and J["params"] == R.PARAMS[cond]
assert (out / "results" / "last_episode_done").exists()
# 4. resume: ep00 is not re-run (mtime unchanged); STOP file stops before ep02
m0 = (runs / "OCC_3_dev_ep00.json").stat().st_mtime
(out / "results" / "STOP_NEW_EPISODES").touch()
run("--idx", "0-2")
assert (runs / "OCC_3_dev_ep00.json").stat().st_mtime == m0 and not (runs / "OCC_3_dev_ep02.json").exists()
print("PASS")
