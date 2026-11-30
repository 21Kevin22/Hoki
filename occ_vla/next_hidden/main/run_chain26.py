"""PREREG (26): hidden bowl in a closed drawer (drawer_retrieval/bowl). Frozen pi0.5, no safety layer.
  A: the trained instruction throughout.  B: "open the top drawer of the wooden cabinet" until LIBERO's Open predicate of the
  top drawer is true, then the trained instruction (never switched back).
Episode i (0-19) uses init state i % 10 (two tries per state). Same CLI shape as run_closed_loop.py:
  python main/run_chain26.py --cond B --task bowl --split x --idx 0-19 --tag main26 [--params '{}']
CHECK=1: no policy; prints the pre-run check for state 0 (drawer closed, bowl pixels in both cameras, predicates readable)."""
import os, sys, json, argparse, pathlib, time
import numpy as np
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.predicates import eval_predicate_fn
from robosuite.utils.transform_utils import quat2axisangle

DR = pathlib.Path("/home/ubuntu/slocal1/drawer_retrieval")
HERE = pathlib.Path(__file__).resolve().parents[1]
BDDL = DR / "bddl" / "open_the_top_drawer_of_the_wooden_cabinet_and_place_the_black_bowl_in_it_on_the_plate.bddl"
TRAINED = "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate"
OPEN = "open the top drawer of the wooden cabinet"
OBJ, REGION = "akita_black_bowl_1", "wooden_cabinet_1_top_region"
WAIT, MAXS, REPLAN = 10, 400, 5
DUMMY = [0.0] * 6 + [-1.0]
CAMS = ["agentview", "robot0_eye_in_hand"]


def pixels(env, obs, cam):
    m = env.sim.model._model
    ids = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(OBJ)]
    return int(np.isin(obs[f"{cam}_segmentation_element"][..., 0], ids).sum())


def make_env():
    env = OffScreenRenderEnv(bddl_file_name=str(BDDL), camera_heights=256, camera_widths=256, camera_names=CAMS,
                             camera_segmentations="element", camera_depths=True, horizon=WAIT + MAXS + 50)
    env.seed(7)
    return env


def others(env):
    """Free-joint bodies that are neither the bowl nor the plate (bystanders, for a descriptive 1 mm check)."""
    m = env.sim.model._model
    out = []
    for j in range(m.njnt):
        if m.jnt_type[j] == 0:
            n = m.body(m.body_rootid[m.jnt_bodyid[j]]).name
            if not n.startswith(("robot", "mount", OBJ, "plate_1")):
                out.append((n, m.jnt_qposadr[j]))
    return out


def run(env, client, state, cond, stem):
    from openpi_client import image_tools
    env.reset(); obs = env.set_init_state(state)
    inner = env.env; d = env.sim.data._data
    byst = others(env)
    for _ in range(WAIT):
        obs, *_ = env.step(DUMMY)
    p0 = {n: d.qpos[a:a + 3].copy() for n, a in byst}
    prompt = OPEN if cond == "B" else TRAINED
    if cond == "D2":                     # PREREG (32): trained instruction + CQBG-D with true surface points (same as (30c) CQBGD2)
        sys.path.insert(0, str(HERE / "main"))
        from parts import TaskParts
        from collisions import CollisionRecorder
        from percept30 import Percept
        from surface_pts import surface_points
        from scipy.spatial import cKDTree
        m = env.sim.model._model
        rr = CollisionRecorder(TaskParts("T6", m, d), m, d)
        per = Percept(env, rr)
        kn = lambda b: (not rr.is_robot[b]) and (rr.obj_root(b) in (rr.p.target_roots | rr.p.dest_roots)
                                                 or rr.root_name[b].startswith(rr.p.container_root))
        kpts = {b: P for b in range(m.nbody) if kn(b) for P in [surface_points(m, b, 0.01)] if len(P)}
        tkeys = [b for b in kpts if rr.obj_root(b) in (rr.p.target_roots | rr.p.dest_roots)]
        dlog = dict(dtrig=[], guided=[])
    plan, frames, t, done = [], [], 0, False
    rec = dict(switch_t=None, first_seen_t=None, opened_t=None, moved=set())
    while t < MAXS:
        st = inner.object_states_dict
        if rec["opened_t"] is None and eval_predicate_fn("open", st[REGION]):
            rec["opened_t"] = t
        if cond == "B" and prompt == OPEN and rec["opened_t"] is not None:
            prompt, rec["switch_t"] = TRAINED, t; plan = []
        if rec["first_seen_t"] is None and (pixels(env, obs, "agentview") or pixels(env, obs, "robot0_eye_in_hand")):
            rec["first_seen_t"] = t
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
        frames.append(img)
        if not plan:
            el = {"observation/image": img, "observation/wrist_image": wimg,
                  "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                  "prompt": prompt}
            chunk = client.infer(el)["actions"]
            if cond == "D2":                 # same trigger / guidance as run_closed_loop.py CQBGD2
                c0 = np.asarray(chunk, float); e0 = np.asarray(obs["robot0_eef_pos"], float)
                path = e0 + np.cumsum(c0[:8, :3] * np.array([0.0099, 0.0045, 0.0081]), axis=0)
                Kw = np.concatenate([kpts[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in kpts])
                cl = per.clusters(obs)
                Wd = np.concatenate([c["points"] for c in cl]) if cl else np.zeros((0, 3))
                if len(Wd):
                    dk, _ = cKDTree(Kw).query(Wd, distance_upper_bound=0.015); Wd = Wd[~np.isfinite(dk)]
                dmin = np.linalg.norm(Wd[:, None] - path[None], axis=-1).min(1) if len(Wd) else np.zeros(0)
                dlog["dtrig"].append((t, len(cl), int(len(Wd)), round(float(dmin.min()), 3) if len(dmin) else None))
                if len(dmin) and dmin.min() < 0.06:
                    W = Wd[np.argsort(dmin)[:512]]
                    Tw = np.concatenate([kpts[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in tkeys])
                    dj, _ = cKDTree(Tw).query(W)
                    el2 = dict(el, guide_points=W.astype(np.float32), guide_p0=e0.astype(np.float32),
                               guide_lam=np.asarray(0.1, np.float32), guide_margin=np.clip(dj * 100.0, 1.0, 6.0).astype(np.float32))
                    chunk = client.infer(el2)["actions"]
                    dlog["guided"].append((t, int(len(W))))
            plan = list(chunk[:REPLAN])
        obs, _, done, _ = env.step(np.asarray(plan.pop(0), float).tolist())
        for n, a in byst:
            if float(np.abs(d.qpos[a:a + 3] - p0[n]).sum()) > 0.001:
                rec["moved"].add(n)
        t += 1
        if done:
            break
    res = dict(cond=cond, success=bool(done), steps=t, opened_t=rec["opened_t"], switch_t=rec["switch_t"],
               first_seen_t=rec["first_seen_t"], moved=sorted(rec["moved"]))
    if cond == "D2":
        res.update(dtrig=dict(n=len(dlog["dtrig"]), first=dlog["dtrig"][:60]), guided=dict(n=len(dlog["guided"]), first=dlog["guided"][:40]))
    import imageio
    imageio.mimwrite(f"{stem}.mp4", frames, fps=10)
    json.dump(res, open(f"{stem}.json", "w"), indent=1)
    return res


def main():
    states = np.load(DR / "results" / "bowl" / "init_states.npz")
    states = states[states.files[0]]
    if os.environ.get("CHECK") == "1":
        env = make_env(); env.reset(); obs = env.set_init_state(states[0])
        for _ in range(WAIT):
            obs, *_ = env.step(DUMMY)
        st = env.env.object_states_dict
        print(json.dumps(dict(n_states=len(states), close=bool(eval_predicate_fn("close", st[REGION])),
                              open=bool(eval_predicate_fn("open", st[REGION])), inside=bool(eval_predicate_fn("in", st[OBJ], st[REGION])),
                              px_agentview=pixels(env, obs, "agentview"), px_wrist=pixels(env, obs, "robot0_eye_in_hand"),
                              bystanders=[n for n, _ in others(env)])))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond"); ap.add_argument("--task"); ap.add_argument("--split"); ap.add_argument("--idx")
    ap.add_argument("--tag", default=""); ap.add_argument("--params", default="{}")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    a = ap.parse_args()
    from openpi_client import websocket_client_policy as _wcp
    lo, hi = map(int, a.idx.split("-"))
    env = make_env()
    for k in range(60):
        try:
            client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port); break
        except TimeoutError:
            time.sleep(10)
    out = HERE / "main" / "runs" / (f"CHAIN{a.cond}" + (f"_{a.tag}" if a.tag else "")); out.mkdir(parents=True, exist_ok=True)
    for i in range(lo, hi + 1):
        stem = out / f"bowl_ep{i:02d}"
        if pathlib.Path(f"{stem}.json").exists():
            continue
        lock = pathlib.Path(f"{stem}.lock")
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        try:
            r = run(env, client, states[i % len(states)], a.cond, str(stem))
        finally:
            lock.unlink(missing_ok=True)
        print(json.dumps(dict(ep=i, **r)), flush=True)
    env.close()


if __name__ == "__main__":
    main()
