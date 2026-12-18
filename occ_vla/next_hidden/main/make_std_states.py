"""Requirement 2 (plain LIBERO, no obstacles): NEW initial states for trial runs. The official *.pruned_init / *.init files are
never read here. A state = np.random.seed(seed); env.seed(seed); env.reset() (LIBERO's own placement rule for the task's
BDDL regions, the same rule the official states were drawn with), then sim.get_state().flatten().
Screen: reset must not raise RandomizationError, and after the openpi wait (NUM_STEPS_WAIT, default 10, no-op [0]*6+[-1])
no movable body moves more than 1 cm in 50 more no-op steps (the scene is at rest).
Seeds: base + 1000 * suite_index + 100 * task + j, j = 0, 1, ...; the first --keep passing states are kept.
Usage (dlsta): python main/make_std_states.py --task libero_goal:3 --base 70000 --keep 3 --out main/std_states/trial
Writes <out>/<suite>_<task>.npz (states, seeds) and <out>/<suite>_<task>_screen.json."""
import argparse, json, os, pathlib, sys

import numpy as np
import torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.errors import RandomizationError

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
WAIT = int(os.environ.get("NUM_STEPS_WAIT", 10))
DUMMY = [0.0] * 6 + [-1.0]


def free_bodies(m):
    return [m.jnt_bodyid[j] for j in range(m.njnt) if m.jnt_type[j] == 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--base", type=int, required=True)
    ap.add_argument("--keep", type=int, default=3); ap.add_argument("--out", required=True)
    ap.add_argument("--max-tries", type=int, default=60)
    a = ap.parse_args()
    suite, ti = a.task.split(":"); ti = int(ti)
    task = benchmark.get_benchmark_dict()[suite]().get_task(ti)
    bddl = str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
    env = None
    for k in range(20):
        try:
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=8, camera_widths=8); break
        except RandomizationError:
            pass
    if env is None:
        raise RuntimeError("env construction failed 20 times")
    m = env.sim.model._model
    fb = free_bodies(m)
    states, seeds, log = [], [], []
    for j in range(a.max_tries):
        if len(states) == a.keep:
            break
        seed = a.base + 1000 * SUITES.index(suite) + 100 * ti + j
        np.random.seed(seed); env.seed(seed)
        try:
            env.reset()
        except RandomizationError:
            log.append(dict(seed=seed, ok=False, why="RandomizationError")); continue
        s = env.sim.get_state().flatten().copy()
        env.reset(); env.set_init_state(s)
        for _ in range(WAIT):
            env.step(DUMMY)
        d = env.sim.data._data
        p0 = d.xpos[fb].copy()
        for _ in range(50):
            env.step(DUMMY)
        move = float(np.abs(d.xpos[fb] - p0).sum(1).max()) if fb else 0.0
        ok = move <= 0.01
        log.append(dict(seed=seed, ok=ok, max_move_m=round(move, 5)))
        if ok:
            states.append(s); seeds.append(seed)
    env.close()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{suite}_{ti}.npz", states=np.array(states), seeds=np.array(seeds))
    json.dump(dict(task=a.task, language=task.language, wait=WAIT, kept=len(states), tries=log),
              open(out / f"{suite}_{ti}_screen.json", "w"), indent=1)
    print(json.dumps(dict(task=a.task, kept=len(states), tried=len(log))), flush=True)
    if len(states) < a.keep:
        sys.exit(f"only {len(states)} of {a.keep} states passed the screen in {a.max_tries} tries")


if __name__ == "__main__":
    main()
