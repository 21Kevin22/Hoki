"""PREREG (60) draft (drafts/PREREG_60_gated_cbf_draft.md): LIBERO-Occ (libero_10_occluded) with pi0.5, conditions
C0 / CBF / CBFG / CBFGD on NON-official states only (the official init states 0-49 were used once by (44)).
Same episode loop and recorders as main/run_liberoocc.py (imported, not changed); the only additions are the two
gated conditions (main/cbf_gated.py) and the policy client wrapped in TapClient (it only remembers the last chunk;
the actions sent to the env are the same for C0 / CBF). RUN ONLY ON dlsta (LIBERO-Occ assets are sealed).
Usage (dlsta): python main/run_liberoocc60.py --task libero_10_occluded:3 --split dev --states main/occ_states/dev \
               --idx 0-4 --cond CBFGD --tag p60s0
Writes main/runs/<cond>_<tag>/OCC_<task>_<split>_epNN.json (+ .npz, + .mp4 for failures)."""
import os, sys, json, argparse, pathlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_liberoocc as R                      # sets the torch.load patch, imports run_closed_loop etc.
from run_liberoocc import rcl, benchmark, get_libero_path, OffScreenRenderEnv, OccRecorder, SUITE, STOCK, MAX, _wcp
from cbf_gated import GatedDepthCBF, TapClient

CONDS = ("C0", "CBF", "CBFG", "CBFGD")
CBF_FAMILY = ("CBF", "CBFG", "CBFGD")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help=f"{SUITE}:<task index>")
    ap.add_argument("--split", required=True, choices=("dev", "conf"))
    ap.add_argument("--states", required=True, help="dir of <suite>_<task>.npz (main/make_occ_dev_states.py format)")
    ap.add_argument("--idx", default="0-4"); ap.add_argument("--cond", required=True, choices=CONDS)
    ap.add_argument("--tag", default=""); ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--stride", type=int, default=7)
    a = ap.parse_args()
    import register_libero_occ_suites  # noqa: F401
    suite, ti = a.task.split(":"); ti = int(ti)
    assert suite == SUITE, suite
    lo, hi = map(int, a.idx.split("-"))
    bm = benchmark.get_benchmark_dict()
    ts, stock = bm[SUITE](), bm[STOCK]()
    task = ts.get_task(ti)
    f = pathlib.Path(a.states) / f"{SUITE}_{ti}.npz"
    z = np.load(f); states = z["states"]
    src = dict(file=str(f), seeds=[int(x) for x in z["seeds"]])
    assert 0 <= lo <= hi < len(states), f"--idx {a.idx} outside the {len(states)} states"
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    occluders = R.find_occluders(task, stock)
    key = f"OCC_{ti}"
    rcl.TASKS[key] = (SUITE, None, task.language); rcl.MAX_STEPS[SUITE] = MAX
    extra = dict(camera_segmentations="instance") if a.cond in CBF_FAMILY else {}
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256, camera_depths=True,
                             camera_names=["agentview", "robot0_eye_in_hand"], horizon=MAX + 100, **extra)
    env.seed(7); env.reset()
    ooi = list(env.env.obj_of_interest)
    holder = R.install(ooi, occluders, a.cond, a.stride)       # CBFG / CBFGD fall through to the patch below
    for _ in range(60):
        try:
            client = TapClient(_wcp.WebsocketClientPolicy("127.0.0.1", a.port)); break
        except TimeoutError:
            import time; time.sleep(10)
    else:
        raise TimeoutError("policy server did not accept a connection in 10 min")
    if a.cond in ("CBFG", "CBFGD"):
        def make_filter(c, env_, obs, task_, params=None, instruction=""):
            holder["cbf"] = GatedDepthCBF(env_, obs, ooi, client, escape=(c == "CBFGD"), stride=a.stride)
            return holder["cbf"]
        rcl.make_filter = make_filter
    out = pathlib.Path(rcl.HERE) / "main" / "runs" / (a.cond + (f"_{a.tag}" if a.tag else "")); out.mkdir(parents=True, exist_ok=True)
    res_dir = pathlib.Path(rcl.HERE) / "results"
    skipped_locked = []
    for i in range(lo, hi + 1):
        if (res_dir / "STOP_NEW_EPISODES").exists():
            print("STOP_NEW_EPISODES present; stopping", flush=True); break
        stem = out / f"{key}_{a.split}_ep{i:02d}"
        if pathlib.Path(f"{stem}.json").exists():
            continue
        lock = pathlib.Path(f"{stem}.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.uname().nodename} {os.getpid()}\n".encode()); os.close(fd)
        except FileExistsError:
            print(f"LOCKED: {lock}", file=sys.stderr, flush=True); skipped_locked.append(i); continue
        if pathlib.Path(f"{stem}.json").exists():   # another worker finished this episode between the check and the lock
            lock.unlink(missing_ok=True); continue
        tmp = f"{stem}.partial"
        try:
            OccRecorder.INSTANCES.clear(); holder.clear(); client.chunk = None
            r = rcl.run_episode(env, client, key, states[i], a.cond, tmp, params={}, twin=None)
            J = json.load(open(f"{tmp}.json"))
            J.update(cond=a.cond, split=a.split, ep=i, suite=SUITE, task_index=ti, occluders=occluders, obj_of_interest=ooi,
                     state_source=dict(src, index=i), stride=a.stride if a.cond in CBF_FAMILY else None,
                     cbf=holder["cbf"].summary() if "cbf" in holder else None)
            for ext in ("npz", "mp4"):
                if os.path.exists(f"{tmp}.{ext}"):
                    os.replace(f"{tmp}.{ext}", f"{stem}.{ext}")
            with open(f"{tmp}.json.w", "w") as fh:
                json.dump(J, fh, indent=1); fh.flush(); os.fsync(fh.fileno())
            os.replace(f"{tmp}.json.w", f"{stem}.json")
            os.remove(f"{tmp}.json")
        finally:
            lock.unlink(missing_ok=True)
        (res_dir / "last_episode_done").touch()
        oc = r["collision"]["occluder"]
        cb = J["cbf"] or {}
        print(json.dumps(dict(task=key, ep=i, cond=a.cond, success=r["success"], steps=r["steps"],
                              occ_ch5=oc["occ_contact_ch5"], sl_1mm=r["collision"]["safelibero_1mm"],
                              corrected=cb.get("cbf_corrected"), gate_hits=cb.get("gate_hits"), escapes=cb.get("escapes"),
                              mismatch=cb.get("chunk_mismatch"))), flush=True)
    if skipped_locked:
        print(f"WARNING: {len(skipped_locked)} episodes skipped because locked: {skipped_locked}", file=sys.stderr, flush=True)
    env.close()


if __name__ == "__main__":
    main()
