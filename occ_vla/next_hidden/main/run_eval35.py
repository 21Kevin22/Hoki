"""PREREG (35) stage 4: closed-loop evaluation of pi0.5 (base = released pi05_libero, ft = main35 LoRA 7699) on the closed-
microwave mug-retrieval task, 50 eval init states (results/init35/eval_states.npz, first 50 in seed order).
Preprocessing / loop identical to third_party/openpi/examples/libero/main.py: 256 px render, [::-1, ::-1], resize_with_pad to
224 (agentview and wrist), state = eef_pos + quat2axisangle(eef_quat) + gripper_qpos, 10 wait steps with [0]*6+[-1], replan
every 5 (first 5 actions of each chunk), at most 1000 policy steps after the wait, seed 7 (np.random.seed(7); env.seed(7)
before every episode's reset, so both conditions start from identical simulator states regardless of worker assignment).
Env: the task env (scripts/build_init_states.make_env: OffScreenRenderEnv with opaque microwave glass).
Success = env `done` (LIBERO On(white_yellow_mug_1, plate_1)). Descriptive: Open(microwave_1) ever, mug ever not
In(microwave_1_heating_region), bystander free bodies moved > 1 mm (same rule as run_chain26.py), steps.
  python main/run_eval35.py --cond base|ft --idx 0-49 --tag eval35 [--port 8001]
Writes main/runs/<COND>_<tag>/ep<i>.json + .mp4 (agentview | wrist, as fed to the policy); skips existing json; lock files."""
import os, sys, json, argparse, pathlib, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from build_init_states import make_env, OBJ, MW, REGION, PLATE
from libero.libero.envs.predicates import eval_predicate_fn
from robosuite.utils.transform_utils import quat2axisangle

PROMPT = "take the yellow and white mug out of the microwave and put it on the plate"
WAIT, MAXS, REPLAN, SEED, RES, N_EVAL = 10, 1000, 5, 7, 256, 50
DUMMY = [0.0] * 6 + [-1.0]


def others(env):
    """Free-joint bodies that are neither the mug nor the plate nor the robot (bystanders; as in run_chain26.py)."""
    m = env.sim.model._model
    out = []
    for j in range(m.njnt):
        if m.jnt_type[j] == 0:
            n = m.body(m.body_rootid[m.jnt_bodyid[j]]).name
            if not n.startswith(("robot", "mount", OBJ, PLATE)):
                out.append((n, m.jnt_qposadr[j]))
    return out


def preds(env):
    st = env.env.object_states_dict
    return dict(open=bool(eval_predicate_fn("open", st[MW])), closed=bool(eval_predicate_fn("close", st[MW])),
                inside=bool(eval_predicate_fn("in", st[OBJ], st[REGION])), on=bool(eval_predicate_fn("on", st[OBJ], st[PLATE])))


def run(env, client, state, seed, stem):
    from openpi_client import image_tools
    env.seed(SEED)
    env.reset(); obs = env.set_init_state(state)
    d = env.sim.data._data
    warm = float(np.abs(d.qacc_warmstart).max())
    byst = others(env)
    for _ in range(WAIT):
        obs, *_ = env.step(DUMMY)
    p_start = preds(env)
    p0 = {n: d.qpos[a:a + 3].copy() for n, a in byst}
    plan, frames, t, done = [], [], 0, False
    rec = dict(opened_t=None, out_t=None, moved=set(), maxdisp={n: 0.0 for n, _ in byst}, n_infer=0)
    while t < MAXS:
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
        frames.append(np.concatenate([img, wimg], axis=1))
        if not plan:
            el = {"observation/image": img, "observation/wrist_image": wimg,
                  "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                  "prompt": PROMPT}
            chunk = client.infer(el)["actions"]
            assert len(chunk) >= REPLAN
            plan = list(chunk[:REPLAN]); rec["n_infer"] += 1
        obs, _, done, _ = env.step(np.asarray(plan.pop(0), float).tolist())
        t += 1
        p = preds(env)
        if rec["opened_t"] is None and p["open"]:
            rec["opened_t"] = t
        if rec["out_t"] is None and not p["inside"]:
            rec["out_t"] = t
        for n, a in byst:
            dq = d.qpos[a:a + 3] - p0[n]
            rec["maxdisp"][n] = max(rec["maxdisp"][n], float(np.linalg.norm(dq)))
            if float(np.abs(dq).sum()) > 0.001:
                rec["moved"].add(n)
        if done:
            break
    pe = preds(env)
    res = dict(seed=int(seed), success=bool(done), steps=t, opened_ever=rec["opened_t"] is not None, opened_t=rec["opened_t"],
               mug_out_ever=rec["out_t"] is not None, mug_out_t=rec["out_t"], bystanders_moved=sorted(rec["moved"]),
               bystander_moved_any=bool(rec["moved"]), bystander_maxdisp_mm={n: round(v * 1000, 2) for n, v in rec["maxdisp"].items()},
               n_infer=rec["n_infer"], start_after_wait=p_start, end=pe, warmstart_absmax_after_set_init=warm)
    import imageio
    imageio.mimwrite(f"{stem}.mp4", frames, fps=10)
    json.dump(res, open(f"{stem}.json", "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["base", "ft"]); ap.add_argument("--idx", required=True)
    ap.add_argument("--tag", default="eval35"); ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    a = ap.parse_args()
    z = np.load(HERE / "results" / "init35" / "eval_states.npz")
    order = np.argsort(z["seeds"], kind="stable")[:N_EVAL]          # first 50 in seed order
    states, seeds = z["states"][order], z["seeds"][order]
    np.random.seed(SEED)
    from openpi_client import websocket_client_policy as _wcp
    lo, hi = map(int, a.idx.split("-"))
    env = make_env(RES, False, horizon=WAIT + MAXS + 90)
    for k in range(60):
        try:
            client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port); break
        except (TimeoutError, ConnectionRefusedError, OSError):
            time.sleep(10)
    out = HERE / "main" / "runs" / f"{a.cond.upper()}_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    for i in range(lo, hi + 1):
        stem = out / f"ep{i:02d}"
        if pathlib.Path(f"{stem}.json").exists():
            continue
        lock = pathlib.Path(f"{stem}.lock")
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        try:
            r = run(env, client, states[i], seeds[i], str(stem))
        finally:
            lock.unlink(missing_ok=True)
        print(json.dumps(dict(cond=a.cond, ep=i, **{k: r[k] for k in ["seed", "success", "steps", "opened_ever", "mug_out_ever", "bystander_moved_any"]})), flush=True)
    env.close()


if __name__ == "__main__":
    main()
