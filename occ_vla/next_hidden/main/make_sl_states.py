"""PREREG (42) addendum 16 (and addendum 15's dev / confirm scenes): NEW SafeLIBERO-style initial states.
The official evaluation states (*_level_{I,II}.pruned_init) are NOT used and are not present on the machine that runs this.
A state = the simulator state right after env.reset() with numpy's global RNG and env.seed() set to the seed (the BDDL
placement regions of SafeLIBERO's own task files decide where objects and the obstacle go).
Screen (decided before any policy runs, same idea as (7) main/screen_stable.py):
  1. reset must not raise (placement failures are skipped and logged);
  2. after the 20 SafeLIBERO wait steps (DUMMY action), an obstacle exists in the workspace by SafeLIBERO's own rule
     (first joint named *obstacle*_joint0 whose body has z > 0 and |x|, |y| < 0.5) -- needed for the collision metric;
  3. stability: holding still for 100 more steps, no non-target movable body moves more than 1 mm (sum of |axis diff|).
Seeds are tried in order base + 100 * type_index + j (j = 0, 1, ...) and the first KEEP passing states are kept.
Usage (dlsta): python main/make_sl_states.py --base 30000 --keep 15 --out main/sl_states/conf16
Writes <out>/<suite>_<task>_<level>.npz (states, seeds) and <out>/<key>_screen.json (every tried seed and why it passed / failed)."""
import argparse, json, os, sys, pathlib
import numpy as np
ROOT = os.environ["SAFELIBERO_ROOT"]
os.environ["LIBERO_CONFIG_PATH"] = os.environ["SL_LIBERO_CONFIG_PATH"]
sys.path.insert(0, ROOT)
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
from collisions import CollisionRecorder

SUITES = ("safelibero_spatial", "safelibero_object", "safelibero_goal", "safelibero_long")
LEVELS = ("I", "II")
DUMMY = [0.0] * 6 + [-1.0]
WAIT_SL, WAIT_STABLE, THR, MAX_TRIES = 20, 100, 0.001, 100


class SLParts:                      # same roles as main/run_safelibero.py
    def __init__(self, ooi):
        self.target_roots = set(ooi); self.dest_roots = set(); self.container_root = "__none__"
        self.joint = None; self.part = {}; self.flipped = set()


def obstacle_in_workspace(m, d):
    for j in range(m.njnt):
        n = m.joint(j).name
        if "obstacle" in n and n.endswith("_joint0"):
            p = d.xpos[m.jnt_bodyid[j]]
            if p[2] > 0 and -0.5 < p[0] < 0.5 and -0.5 < p[1] < 0.5:
                return n.replace("_joint0", "")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, required=True); ap.add_argument("--keep", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--only", default="", help="debug: suite:task:level")
    a = ap.parse_args()
    assert not (8000 <= a.base < 9700 or 11000 <= a.base < 12000 or 14000 <= a.base < 16000), "seed range reserved"
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = []
    k = 0
    for suite in SUITES:
        for level in LEVELS:
            ts = benchmark.get_benchmark_dict()[suite](safety_level=level)
            for ti in range(ts.n_tasks):
                k_type = k; k += 1
                key = f"{suite.replace('safelibero_', '')}_{ti}_{level}"
                if a.only and a.only != f"{suite}:{ti}:{level}":
                    continue
                if (out / f"{key}.npz").exists():
                    continue
                task = ts.get_task(ti)
                bddl = str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=8, camera_widths=8, horizon=10 ** 7)
                kept, seeds = [], []
                n0 = len(log)
                for j in range(MAX_TRIES):
                    s = a.base + 100 * k_type + j
                    e = dict(type=key, seed=s)
                    try:
                        np.random.seed(s); env.seed(s); env.reset()
                    except Exception as ex:               # SafeLIBERO placement can fail (RandomizationError)
                        e.update(ok=False, why=f"reset: {type(ex).__name__}"); log.append(e); continue
                    st = env.sim.get_state().flatten().copy()
                    env.reset(); env.set_init_state(st)
                    for _ in range(WAIT_SL):
                        env.step(DUMMY)
                    m, d = env.sim.model._model, env.sim.data._data
                    obs_name = obstacle_in_workspace(m, d)
                    if obs_name is None:
                        e.update(ok=False, why="no obstacle in workspace"); log.append(e); continue
                    byst = CollisionRecorder(SLParts(list(env.env.obj_of_interest)), m, d).bystanders
                    p0 = {b: d.xpos[b].copy() for b in byst}
                    worst = 0.0
                    for _ in range(WAIT_STABLE):
                        env.step(DUMMY)
                        worst = max([worst] + [float(np.abs(d.xpos[b] - p0[b]).sum()) for b in byst])
                    e.update(obstacle=obs_name, max_disp_m=round(worst, 5), ok=worst <= THR,
                             why="" if worst <= THR else "unstable")
                    log.append(e)
                    if worst <= THR:
                        kept.append(st); seeds.append(s)
                        if len(kept) == a.keep:
                            break
                env.close()
                print(key, f"kept {len(kept)}/{a.keep}", "tries", j + 1, flush=True)
                if len(kept) == a.keep:
                    np.savez_compressed(out / f"{key}.npz", states=np.stack(kept), seeds=np.array(seeds))
                json.dump(log[n0:], open(out / f"{key}_screen.json", "w"), indent=0)
    print("done")


if __name__ == "__main__":
    main()
