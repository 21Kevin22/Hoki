"""PREREG (45): replay (44) stage-1 C0 dev episodes (tag occ44s1) with their recorded actions, and every 8 steps save the
agentview frame (openpi orientation, [::-1, ::-1]) plus the target's visible pixel counts:
  n_now        target pixels in the real render
  n_clear      same state, robot and occluders transparent      -> v = n_now / n_clear
  n_clear_rob  only the robot transparent                       (arm-occluded part, descriptive)
  n_clear_occ  only the occluders transparent                   (occluder-occluded part, descriptive)
Target = PREREG (45) note 1 (pick_target). Dev states only (main/occ_states/dev); no policy, no eval states. No Qwen here (main/vis45_qwen.py, adam).

python main/vis45_frames.py --task 0 --eps 0-4 [--probe]
"""
import argparse, json, os, pathlib, sys
import numpy as np
import torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
sys.path.insert(1, os.environ.get("OCC_SCRIPTS", "/home/ubuntu/slocal1/Hoki/occ_vla/scripts"))
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image

SUITE, STOCK, MAX = "libero_10_occluded", "libero_10", 520
NUM_WAIT, EVERY, RES, CAM = 10, 8, 256, "agentview"
DUMMY = [0.0] * 6 + [-1.0]
ROBOT_SUBS = ("robot", "panda", "gripper", "mount")          # run_liberoocc.py
EEF_TOL, EEF_CHECK_STEP, MIN_DEN = 0.01, 10, 20              # PREREG (45)
RUNS = HERE / "main" / "runs" / "C0_occ44s1"


def find_occluders(occ_task, stock_suite):                   # copy of run_liberoocc.find_occluders (not imported: that
    st = next(t for t in stock_suite.tasks if t.bddl_file == occ_task.bddl_file)   # module asserts on env vars / imports a client)
    names = []
    for t in (occ_task, st):
        e = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file),
                               camera_heights=64, camera_widths=64)
        e.seed(0); names.append({e.sim.model.body_id2name(i) for i in range(e.sim.model.nbody)}); e.close()
    return sorted(n for n in names[0] - names[1] if n)


def geom_sets(m, target, occluders):
    bname = lambda b: m.body_id2name(b) or ""
    root = lambda g: bname(m.body_rootid[m.geom_bodyid[g]])
    rob = [g for g in range(m.ngeom) if any(s in bname(m.geom_bodyid[g]).lower() for s in ROBOT_SUBS)]
    occ_roots = {bname(m.body_rootid[m.body_name2id(n)]) for n in occluders}
    occ = [g for g in range(m.ngeom) if root(g) in occ_roots]
    tgt_root = bname(m.body_rootid[m.body_name2id(target if target in [bname(b) for b in range(m.nbody)] else target + "_main")])
    tgt = [g for g in range(m.ngeom) if root(g) == tgt_root]
    return np.array(rob, int), np.array(occ, int), np.array(tgt, int), sorted(occ_roots), tgt_root


def pick_target(env):
    """PREREG (45) note 1: the first goal predicate On/In whose first argument has a free joint (the moved object).
    Equals obj_of_interest[0] except tasks 7 and 8, where obj_of_interest[0] is plate_1 (not moved)."""
    m = env.sim.model
    free_roots = {m.body_id2name(m.body_rootid[m.jnt_bodyid[j]]) for j in range(m.njnt) if m.jnt_type[j] == 0}
    for p in env.env.parsed_problem["goal_state"]:
        if p[0].lower() in ("on", "in") and p[1] + "_main" in free_roots:
            return p[1]
    raise RuntimeError("no moved object in the goal")


def seg_count(sim, tgt, hide):
    m = sim.model
    old = m.geom_rgba[hide, 3].copy()
    m.geom_rgba[hide, 3] = 0.0
    try:
        s = sim.render(camera_name=CAM, width=RES, height=RES, segmentation=True)   # (H, W, 2): objtype, objid
    finally:
        m.geom_rgba[hide, 3] = old
    gid = s[..., 1]
    is_geom = s[..., 0] == 5                                   # mjOBJ_GEOM
    mask = is_geom & np.isin(gid, tgt)
    return int(mask.sum()), mask, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True); ap.add_argument("--eps", default="0-4")
    ap.add_argument("--out", default=str(HERE / "results" / "vis45" / "frames"))
    ap.add_argument("--probe", action="store_true", help="first frames of the first episode only, with debug images (use another --out)")
    a = ap.parse_args()
    import register_libero_occ_suites  # noqa: F401
    bm = benchmark.get_benchmark_dict()
    ts, stock = bm[SUITE](), bm[STOCK]()
    task = ts.get_task(a.task)
    _z = np.load(HERE / "main" / "occ_states" / "dev" / f"{SUITE}_{a.task}.npz"); states, seeds = _z["states"], _z["seeds"]
    occluders = find_occluders(task, stock)
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                             camera_heights=RES, camera_widths=RES, camera_depths=True,
                             camera_names=["agentview", "robot0_eye_in_hand"], horizon=MAX + 100)   # as run_liberoocc.py
    env.seed(7); env.reset()
    ooi = list(env.env.obj_of_interest)
    sim = env.sim
    target = pick_target(env)
    rob, occ, tgt, occ_roots, tgt_root = geom_sets(sim.model, target, occluders)
    assert len(tgt) and len(rob) and len(occ), (len(tgt), len(rob), len(occ))
    assert not (set(tgt) & (set(rob) | set(occ)))
    out = pathlib.Path(a.out) / f"task{a.task}"; out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.eps.split("-"))
    for ep in range(lo, hi + 1):
        stem = RUNS / f"OCC_{a.task}_dev_ep{ep:02d}"
        rec, J = np.load(f"{stem}.npz"), json.load(open(f"{stem}.json"))
        assert J["cond"] == "C0" and J["split"] == "dev" and J["state_source"]["index"] == ep and J["obj_of_interest"] == ooi
        assert J["occluders"] == occluders, (J["occluders"], occluders)
        src = J["state_source"]
        assert pathlib.Path(src["file"]).name == f"{SUITE}_{a.task}.npz" and src["seeds"] == [int(x) for x in seeds], "record used other dev states"
        env.reset(); obs = env.set_init_state(states[ep])
        sim = env.sim                                          # reset() may rebuild the sim: never keep an old handle
        r2 = geom_sets(sim.model, target, occluders)
        assert all(np.array_equal(x, y) for x, y in zip(r2[:3], (rob, occ, tgt))), "geom ids changed after reset"
        for _ in range(NUM_WAIT):
            obs, _, _, _ = env.step(DUMMY)
        rows, dev = [], []
        A, E = rec["a"], rec["eef"]
        for k in range(len(A)):
            dev.append(float(np.linalg.norm(obs["robot0_eef_pos"] - E[k])))
            obs, _, _, _ = env.step(list(A[k]))
            if k % EVERY == 0:                     # (44)'s rec.step(t) times: the state AFTER action k = 8j (W + 8j + 1 steps)
                n_now, mk, s = seg_count(sim, tgt, np.array([], int))
                n_cl, mc, _ = seg_count(sim, tgt, np.concatenate([rob, occ]))
                n_cr, _, _ = seg_count(sim, tgt, rob)
                n_co, _, _ = seg_count(sim, tgt, occ)
                img = obs["agentview_image"][::-1, ::-1]
                fn = out / f"ep{ep:02d}_k{k:03d}.png"
                Image.fromarray(img).save(fn)
                rows.append(dict(k=k, file=fn.name, n_now=n_now, n_clear=n_cl, n_clear_rob=n_cr, n_clear_occ=n_co))
                if a.probe:
                    raw = sim.render(camera_name=CAM, width=RES, height=RES)
                    same = float(np.abs(raw.astype(int) - obs["agentview_image"].astype(int)).mean())
                    rob_seen = int(np.isin(s[..., 1], rob).sum())
                    _, _, s2 = seg_count(sim, tgt, np.concatenate([rob, occ]))
                    print(json.dumps(dict(ooi=ooi, target=target, tgt_root=tgt_root, occ_roots=occ_roots, n_geoms=[len(rob), len(occ), len(tgt)],
                                          render_vs_obs_meanabs=same, rob_pixels_now=rob_seen,
                                          rob_pixels_hidden=int(np.isin(s2[..., 1], rob).sum()),
                                          occ_pixels_now=int(np.isin(s[..., 1], occ).sum()),
                                          occ_pixels_hidden=int(np.isin(s2[..., 1], occ).sum()), row=rows[-1])), flush=True)
                    dbg = np.concatenate([img, np.repeat((mk[::-1, ::-1] * 255).astype(np.uint8)[..., None], 3, 2),
                                          np.repeat((mc[::-1, ::-1] * 255).astype(np.uint8)[..., None], 3, 2)], 1)
                    Image.fromarray(dbg).save(out / f"probe_ep{ep:02d}_k{k:03d}.png")
                    if k >= 3 * EVERY:
                        return
        bad = dev[EEF_CHECK_STEP] > EEF_TOL if len(dev) > EEF_CHECK_STEP else True
        json.dump(dict(task=a.task, ep=ep, target=target, tgt_root=tgt_root, occluders=occluders, occ_roots=occ_roots,
                       instruction=task.language, rec_success=J["success"], n_steps=len(A),
                       eef_dev_at_check=dev[EEF_CHECK_STEP] if len(dev) > EEF_CHECK_STEP else None, eef_dev_max=max(dev),
                       excluded_replay=bool(bad), min_den=MIN_DEN, frames=rows),
                  open(out / f"ep{ep:02d}.json", "w"), indent=1)
        print(f"task {a.task} ep {ep}: {len(rows)} frames, eef dev@{EEF_CHECK_STEP}={dev[EEF_CHECK_STEP]:.4f} max={max(dev):.4f}"
              f" excluded={bad}", flush=True)
    env.close()
    if not a.probe and all((out / f"ep{e:02d}.json").exists() for e in range(5)):   # done = all 5 dev episodes, not a partial --eps
        (out / "done").write_text("ok\n")


if __name__ == "__main__":
    main()
