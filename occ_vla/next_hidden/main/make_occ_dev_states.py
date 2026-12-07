"""PREREG draft PREREG_liberoocc_pi05_draft.md §1: dev initial states for libero_10_occluded (RUN ON dlsta ONLY; LIBERO-Occ
is sealed on Hinton). A dev state = the flattened MuJoCo state right after env.reset() with seed base + 1000 * task + j,
from the same BDDL as the official task (LIBERO's own placement sampler), i.e. the same kind of state as the official init
files. A state is dropped when its distance to any of the 50 official init states is < 1 mm, distance = max over the
free-joint bodies of the xyz difference (the official states are read only for this check; nothing else uses them).
The first KEEP surviving seeds are kept. Dev states are for "does it run / is it broken / how long" checks only.
Usage (dlsta): python main/make_occ_dev_states.py --base 50000 --keep 5 --out main/occ_states/dev
Writes <out>/libero_10_occluded_<task>.npz (states, seeds, min_dist_m) and <out>/screen.json (every tried seed)."""
import argparse, json, os, sys, pathlib
import numpy as np
import torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
sys.path.insert(0, os.environ.get("OCC_SCRIPTS", "/home/ubuntu/slocal1/Hoki/occ_vla/scripts"))
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.errors import RandomizationError

SUITE, THR, MAX_TRIES = "libero_10_occluded", 0.001, 50


def free_xyz_index(m):
    """qpos indices of the xyz of every free joint (objects)."""
    return np.concatenate([np.arange(m.jnt_qposadr[j], m.jnt_qposadr[j] + 3) for j in range(m.njnt) if m.jnt_type[j] == 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, default=50000); ap.add_argument("--keep", type=int, default=5)
    ap.add_argument("--tasks", default="0-9"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import register_libero_occ_suites  # noqa: F401
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ts = benchmark.get_benchmark_dict()[SUITE]()
    lo, hi = map(int, a.tasks.split("-"))
    screen = {}
    for ti in range(lo, hi + 1):
        task = ts.get_task(ti)
        env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                                 camera_heights=8, camera_widths=8)
        m = env.sim.model._model
        idx = free_xyz_index(m) + 1                     # flattened state = [time, qpos, qvel, ...]
        official = np.asarray(ts.get_task_init_states(ti))
        assert official.shape[1] == env.sim.get_state().flatten().shape[0], "state layout differs from the official files"
        kept, seeds, dmins, log = [], [], [], []
        for j in range(MAX_TRIES):
            s = a.base + 1000 * ti + j
            try:
                np.random.seed(s); env.seed(s); env.reset()
            except RandomizationError as e:
                log.append(dict(seed=s, ok=False, why=f"reset: {e}")); continue
            st = env.sim.get_state().flatten().copy()
            dmin = float(np.min(np.abs(official[:, idx] - st[idx][None, :]).max(axis=1)))
            ok = dmin >= THR
            log.append(dict(seed=s, ok=ok, min_dist_m=round(dmin, 5)))
            if ok:
                kept.append(st); seeds.append(s); dmins.append(dmin)
            if len(kept) == a.keep:
                break
        env.close()
        assert len(kept) == a.keep, f"task {ti}: only {len(kept)} states in {MAX_TRIES} seeds"
        np.savez(out / f"{SUITE}_{ti}.npz", states=np.array(kept), seeds=np.array(seeds), min_dist_m=np.array(dmins))
        screen[ti] = log
        print(json.dumps(dict(task=ti, kept=len(kept), seeds=seeds, min_dist_m=[round(x, 4) for x in dmins])), flush=True)
    json.dump(screen, open(out / "screen.json", "w"), indent=1)


if __name__ == "__main__":
    main()
