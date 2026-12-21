"""PREREG (85) suppl. 6: replay check. run_closed_loop.run_episode (unchanged, via run_libero_std's env setup) with a client that
returns pass A's recorded actions (`u`, first 50 policy steps) instead of the policy. Each of the 10 requests logs the md5 of
the request (front / wrist image, 8-dim state, prompt) and of env.sim.get_state(). Run once with PLAN1_PORT unset (off) and
once set (on); compare with --cmp.
  python main/replay85p1.py --mode off|on --states <own states dir> --runs main/runs/C0_p1chkA --out <json>
  python main/replay85p1.py --cmp off.json on.json"""
import argparse, hashlib, json, os, pathlib, sys
import numpy as np

N, REPLAN = 50, 5
TASKS = ["libero_spatial:0", "libero_object:0", "libero_goal:0", "libero_10:0"]


class Stop(Exception):
    pass


def md5(x):
    return hashlib.md5(np.ascontiguousarray(x).tobytes() if not isinstance(x, str) else x.encode()).hexdigest()


class Replay:
    def __init__(self, env, u):
        self.env, self.u, self.k, self.log = env, u, 0, []

    def infer(self, el):
        self.log.append(dict(img=md5(el["observation/image"]), wrist=md5(el["observation/wrist_image"]),
                             state=md5(np.asarray(el["observation/state"], np.float64)), prompt=md5(el["prompt"]),
                             sim=md5(self.env.sim.get_state().flatten())))
        if self.k >= N:
            raise Stop()
        ch = np.asarray(self.u[self.k:self.k + REPLAN], float); self.k += REPLAN
        return {"actions": np.concatenate([ch, np.zeros((10 - len(ch), 7))])}


def run(a):
    import torch
    _tl = torch.load; torch.load = lambda *x, **k: _tl(*x, **{**k, "weights_only": False})
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import run_libero_std as S
    import run_closed_loop as rcl
    from libero.libero import benchmark, get_libero_path
    from tasks import MAX_STEPS
    from render_std import key_of
    if a.mode == "off":
        os.environ.pop("PLAN1_PORT", None)
    else:
        assert os.environ.get("PLAN1_PORT") and os.environ.get("PLAN1_ROLES")
    out = {}
    tmp = pathlib.Path(a.out).with_suffix("") ; tmp.mkdir(parents=True, exist_ok=True)
    for T in TASKS:
        suite, ti = T.split(":"); ti = int(ti)
        task = benchmark.get_benchmark_dict()[suite]().get_task(ti)
        bddl = str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
        key = key_of(suite, ti); rcl.TASKS[key] = (suite, None, task.language)
        env = S.make_env(bddl, camera_heights=256, camera_widths=256, camera_depths=True,
                         camera_names=["agentview", "robot0_eye_in_hand"], horizon=MAX_STEPS[suite] + 100)
        env.seed(7); env.reset(); S.install(list(env.env.obj_of_interest))
        states = np.load(pathlib.Path(a.states) / f"{suite}_{ti}.npz")["states"]
        for i in range(5):
            stem = f"{key}_ep{i:02d}"
            u = np.load(f"{a.runs}/{stem}.npz")["u"][:N]
            assert len(u) == N, (stem, len(u))
            cl = Replay(env, u)
            try:
                rcl.run_episode(env, cl, key, states[i], "C0", str(tmp / stem))
                raise RuntimeError(f"{stem}: episode ended before {N} steps")
            except Stop:
                pass
            out[stem] = cl.log
            print(stem, len(cl.log), flush=True)
        env.close()
    json.dump(out, open(a.out, "w"), indent=0)


def cmp(f0, f1):
    A, B = json.load(open(f0)), json.load(open(f1))
    rows = {s: [k for k, (x, y) in enumerate(zip(A[s], B[s])) if x != y] for s in A}
    ok = sorted(A) == sorted(B) and len(A) == 20 and all(len(A[s]) == len(B[s]) == N // REPLAN + 1 for s in A) and not any(rows.values())
    print(json.dumps(dict(n_states=len(A), n_requests=sum(len(v) for v in A.values()),
                          differing={s: v for s, v in rows.items() if v}, pass_=bool(ok)), indent=1))
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["off", "on"]); ap.add_argument("--states"); ap.add_argument("--runs"); ap.add_argument("--out")
    ap.add_argument("--cmp", nargs=2)
    a = ap.parse_args()
    sys.exit(0 if cmp(*a.cmp) else 1) if a.cmp else run(a)
