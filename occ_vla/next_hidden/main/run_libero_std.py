"""Requirement 2: plain LIBERO (4 suites, no obstacles) with this project's episode loop (run_closed_loop.run_episode, unchanged).
Thin launcher in the shape of run_safelibero.py, with plain LIBERO instead of the SafeLIBERO fork and the openpi client
settings (examples/libero/main.py): max steps spatial 220 / object 280 / goal 300 / 10 520 (tasks.MAX_STEPS), wait 10
(NUM_STEPS_WAIT must be 10).
Roles for the collision log (description only): as SafeLIBERO -- every BDDL obj_of_interest is a target, no container part
roles, no articulated task joint; everything else that can move is a bystander. CQBG-R never reads these (its roles come
from the (73) detector record in params["roles_dir"], made from render_std.py's frames before the run).
States: --states <dir> with <suite>_<task>.npz from make_std_states.py (trial runs), or --official (the benchmark's own
init states; only for the preregistered evaluation run, never for trials).
Usage: python main/run_libero_std.py --task libero_goal:3 --idx 0-2 --cond CQBGRGT --tag try_std --states main/std_states/trial \
           --params '{"rho":0.8,"delta_m":0.03,"spheres":"hand_held_arm","lam":0.1,"roles_dir":"main/roles_std/trial_roles73"}'
Writes main/runs/<cond>_<tag>/SL_STD_<suite>_<task>_ep<NN>.json (+ .npz, + .mp4 for failures)."""
import argparse, json, os, pathlib, sys, time

import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_closed_loop as rcl
import filters as F
import consequence as CQ
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.errors import RandomizationError
from openpi_client import websocket_client_policy as _wcp
from tasks import MAX_STEPS
from render_std import key_of

assert rcl.NUM_WAIT == 10, "set NUM_STEPS_WAIT=10 (openpi examples/libero/main.py)"
NO_TWIN = ("C0", "CQBGR", "CQBGRA", "CQBGRGT", "CQBGRMIX")


class StdParts:
    def __init__(self, ooi):
        self.target_roots = set(ooi); self.dest_roots = set(); self.container_root = "__none__"
        self.joint = None; self.part = {}; self.flipped = set()


class _Interior(dict):
    def __missing__(self, k):
        return None


def install(ooi):
    mk = lambda task, m, d: StdParts(ooi)
    rcl.TaskParts = F.TaskParts = CQ.TaskParts = mk
    F.INTERIOR_SITE = _Interior(F.INTERIOR_SITE)


def make_env(bddl, **kw):
    for k in range(20):
        try:
            return OffScreenRenderEnv(bddl_file_name=bddl, **kw)
        except RandomizationError:
            print(f"RandomizationError at env construction, retry {k + 1}", file=sys.stderr, flush=True)
    raise RuntimeError("env construction failed 20 times")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--idx", default="0-49")
    ap.add_argument("--cond", default="C0"); ap.add_argument("--tag", default="")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000))); ap.add_argument("--params", default="{}")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--states", help="dir of NEW states from make_std_states.py")
    g.add_argument("--official", action="store_true", help="the benchmark's init states (preregistered run only)")
    a = ap.parse_args()
    suite, ti = a.task.split(":"); ti = int(ti); lo, hi = map(int, a.idx.split("-"))
    task = benchmark.get_benchmark_dict()[suite]().get_task(ti)
    if a.official:
        states = benchmark.get_benchmark_dict()[suite]().get_task_init_states(ti)
    else:
        states = np.load(pathlib.Path(a.states) / f"{suite}_{ti}.npz")["states"]
    bddl = str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
    key = key_of(suite, ti)
    params = json.loads(a.params)
    if a.cond in NO_TWIN and a.cond != "C0":     # a CQBG-R record must exist for every episode (missing -> off, silently)
        miss = [i for i in range(lo, hi + 1) if not (pathlib.Path(params["roles_dir"]) / f"{key}_ep{i:02d}.npz").exists()]
        if miss:
            sys.exit(f"no CQBG-R record in {params['roles_dir']} for {key} episodes {miss}")
    rcl.TASKS[key] = (suite, None, task.language)
    env = make_env(bddl, camera_heights=256, camera_widths=256, camera_depths=True,
                   camera_names=["agentview", "robot0_eye_in_hand"], horizon=MAX_STEPS[suite] + 100)
    env.seed(7); env.reset()
    install(list(env.env.obj_of_interest))
    twin = None
    if a.cond not in NO_TWIN:
        twin = make_env(bddl, camera_heights=8, camera_widths=8, horizon=10 ** 7)
        twin.seed(7); twin.reset()
    client = None
    if os.environ.get("R59_CHECK_ONLY") != "1":
        for k in range(60):
            try:
                client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port); break
            except TimeoutError:
                time.sleep(10)
        else:
            raise TimeoutError("policy server did not accept a connection in 10 min")
    out = pathlib.Path(rcl.HERE) / "main" / "runs" / (a.cond + (f"_{a.tag}" if a.tag else "")); out.mkdir(parents=True, exist_ok=True)
    for i in range(lo, hi + 1):
        stem = out / f"{key}_ep{i:02d}"
        if pathlib.Path(f"{stem}.json").exists():
            continue
        if a.tag and (pathlib.Path(rcl.HERE) / "results" / f"SKIP80_{a.tag}").exists():   # PREREG (80) 補足 2: curtailed
            print(f"skip {a.tag} (curtailed)", file=sys.stderr, flush=True); break
        lock = pathlib.Path(f"{stem}.lock")
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        try:
            r = rcl.run_episode(env, client, key, states[i], a.cond, str(stem), params=params, twin=twin)
        finally:
            lock.unlink(missing_ok=True)
        r59 = r.get("r59") or {}
        print(json.dumps(dict(task=key, ep=i, cond=a.cond, success=r["success"], steps=r["steps"],
                              off=r59.get("off"), n_guided=(r.get("guided") or {}).get("n"),
                              moved_1mm=r["collision"].get("moved_1mm"))), flush=True)
    env.close()


if __name__ == "__main__":
    main()
