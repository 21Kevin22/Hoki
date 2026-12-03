"""PREREG (35) stage 4: closed-loop evaluation of pi0.5 (base = released pi05_libero, ft = main35 LoRA 7699) on the closed-
microwave mug-retrieval task, 50 eval init states (results/init35/eval_states.npz, first 50 in seed order).
Preprocessing / loop identical to third_party/openpi/examples/libero/main.py: 256 px render, [::-1, ::-1], resize_with_pad to
224 (agentview and wrist), state = eef_pos + quat2axisangle(eef_quat) + gripper_qpos, 10 wait steps with [0]*6+[-1], replan
every 5 (first 5 actions of each chunk), at most 1000 policy steps after the wait, seed 7 (np.random.seed(7); env.seed(7)
before every episode's reset, so both conditions start from identical initial states (predicates after the wait matched).
NOTE (39): a reused env does NOT give identical dynamics: a CPU test showed reusing an env after another episode changes the
subsequent dynamics (max state diff 0.22 vs 0.0 fresh-vs-fresh), so paired FT/BASE episodes in (35) and the unaided arms of
(39) depended on each worker's episode history; source of the carry-over not identified. Hand-over runs use a fresh env).
Env: the task env (scripts/build_init_states.make_env: OffScreenRenderEnv with opaque microwave glass).
Success = env `done` (LIBERO On(white_yellow_mug_1, plate_1)). Descriptive: Open(microwave_1) ever, mug ever not
In(microwave_1_heating_region), bystander free bodies moved > 1 mm (same rule as run_chain26.py), steps.
  python main/run_eval35.py --cond base|ft --idx 0-49 --tag eval35 [--port 8001]
Writes main/runs/<COND>_<tag>/ep<i>.json + .mp4 (agentview | wrist, as fed to the policy); skips existing json; lock files.
PREREG (39) options (defaults reproduce (35) exactly):
  --states demo --list 0,1,2  raw indices into results/init35/demo_states.npz (files d<idx>.json/.mp4; never eval states)
  --stages                    log stage detectors S1-S5 (main/stages39.py)
  --handover open|grasp       replay demo k's recorded actions (results/demo35/state<k>_traj.npz, env.seed(0) as the demo)
                              until the stage S2 (door open) / S3 (grasped) first holds, check the replayed state against the
                              recorded one, then hand control to the policy for up to --max-steps steps (no wait steps).
PREREG (40) option:
  --handover pinch            same, but the hand-over point is the demo step right after the 15 hold(CLOSE) steps of
                              open:pinch (traj `phases`; gripper closed on the door bar, door ~0 deg), not a stage detector."""
import os, sys, json, argparse, pathlib, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from build_init_states import make_env, OBJ, MW, REGION, PLATE, DOOR_JOINT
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


def replay_to(env, k, which, tracker):
    """(39) replay demo k until stage `which` first holds; compare with the recorded MuJoCo state at that step."""
    tr = np.load(HERE / "results" / "demo35" / f"state{k}_traj.npz")
    m = env.sim.model._model; obs = None
    if which == "pinch":                              # (40) 1-based step after the last open:pinch step
        stop_t = int(np.nonzero(tr["phases"] == "open:pinch")[0].max()) + 1
        key = None
    else:
        stop_t, key = None, {"open": "S2_door_open", "grasp": "S3_grasped"}[which]
    for t, a in enumerate(tr["actions"], 1):
        obs, _, done, _ = env.step(np.asarray(a, float).tolist())
        tracker.update(t, done)
        if (stop_t is not None and t == stop_t) or (key is not None and tracker.first[key] is not None):
            break
    else:
        return obs, dict(handover_t=None, replay_ok=False, reason=f"{key or which} never reached in replay")
    nq = m.nq; q = env.sim.get_state().flatten()[1:1 + nq]; qr = tr["states"][t - 1][1:1 + nq]
    arm = [m.joint(f"robot0_joint{i}").qposadr[0] for i in range(1, 8)]
    door = m.joint(DOOR_JOINT).qposadr[0]
    mugq = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == 0 and m.body(m.jnt_bodyid[j]).name.startswith(OBJ)][0]
    import mujoco
    def grip(qq):                                     # forward kinematics on a scratch MjData (main sim untouched)
        dd = mujoco.MjData(m); dd.qpos[:] = qq; mujoco.mj_kinematics(m, dd)
        return dd.site_xpos[m.site("gripper0_grip_site").id].copy()
    fing = [m.joint(n).qposadr[0] for n in ("gripper0_finger_joint1", "gripper0_finger_joint2")]
    chk = dict(handover_t=t, eef_diff_m=float(np.linalg.norm(grip(q) - grip(qr))),
               finger_maxdiff_m=float(np.abs(q[fing] - qr[fing]).max()),
               door_diff_deg=float(np.degrees(abs(q[door] - qr[door]))),
               mug_diff_m=float(np.linalg.norm(q[mugq:mugq + 3] - qr[mugq:mugq + 3])),
               arm_maxdiff_rad=float(np.abs(q[arm] - qr[arm]).max()),
               door_deg_at_handover=float(np.degrees(-q[door])), finger_qpos_at_handover=[float(q[f]) for f in fing])
    chk["replay_ok"] = (chk["eef_diff_m"] <= 0.02 and chk["finger_maxdiff_m"] <= 0.005 and chk["door_diff_deg"] <= 2.0
                        and chk["mug_diff_m"] <= 0.01)
    return obs, chk


def run(env, client, state, seed, stem, stages=False, handover=None, demo_k=None):
    from openpi_client import image_tools
    tracker, ho = None, None
    if handover:
        from stages39 import StageTracker
        env.seed(0)                                   # the demo's seed (scripts/scripted_expert.py)
        env.reset(); env.set_init_state(state)
        d = env.sim.data._data; warm = float(np.abs(d.qacc_warmstart).max())
        tracker = StageTracker(env)
        obs, ho = replay_to(env, demo_k, handover, tracker)
        if not ho["replay_ok"]:
            json.dump(dict(seed=int(seed), demo=int(demo_k), handover=handover, **ho), open(f"{stem}.json", "w"), indent=1)
            return dict(seed=int(seed), success=None, steps=0, opened_ever=None, mug_out_ever=None, bystander_moved_any=None)
        byst = others(env)
    else:
        env.seed(SEED)
        env.reset(); obs = env.set_init_state(state)
        d = env.sim.data._data
        warm = float(np.abs(d.qacc_warmstart).max())
        byst = others(env)
        for _ in range(WAIT):
            obs, *_ = env.step(DUMMY)
        if stages:
            from stages39 import StageTracker
            tracker = StageTracker(env)
    t0 = ho["handover_t"] if ho else 0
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
        if tracker is not None:
            tracker.update(t0 + t, done)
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
    if tracker is not None:                           # (39); stage steps count replay steps too when handing over
        res.update(tracker.summary())
    if ho:
        res.update(demo=int(demo_k), handover=handover, **ho)
    import imageio
    imageio.mimwrite(f"{stem}.mp4", frames, fps=10)
    json.dump(res, open(f"{stem}.json", "w"), indent=1)
    return res


def main():
    global MAXS
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["base", "ft"]); ap.add_argument("--idx", required=True)
    ap.add_argument("--tag", default="eval35"); ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--states", default="eval", choices=["eval", "demo"]); ap.add_argument("--list", default=None)
    ap.add_argument("--stages", action="store_true"); ap.add_argument("--handover", default=None, choices=["open", "grasp", "pinch"])
    ap.add_argument("--max-steps", type=int, default=MAXS)
    ap.add_argument("--fresh-env", action="store_true", help="PREREG (41): a fresh env for EVERY episode (unaided arms too)")
    a = ap.parse_args()
    MAXS = a.max_steps
    if a.states == "eval":
        assert a.handover is None and not a.fresh_env and not any(x in a.tag for x in ("39", "40", "41")), "(39)/(40)/(41) must never use eval_states.npz"
        z = np.load(HERE / "results" / "init35" / "eval_states.npz")
        order = np.argsort(z["seeds"], kind="stable")[:N_EVAL]          # first 50 in seed order
        states, seeds = z["states"][order], z["seeds"][order]
        todo, name = None, "ep{:02d}"
    else:
        z = np.load(HERE / "results" / "init35" / "demo_states.npz")
        states, seeds = z["states"], z["seeds"]
        todo, name = [int(x) for x in a.list.split(",")], "d{:03d}"
    np.random.seed(SEED)
    from openpi_client import websocket_client_policy as _wcp
    if todo is None:
        lo, hi = map(int, a.idx.split("-")); todo = list(range(lo, hi + 1))
    env = make_env(RES, False, horizon=WAIT + MAXS + 90 + (1500 if a.handover else 0))
    for k in range(60):
        try:
            client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port); break
        except (TimeoutError, ConnectionRefusedError, OSError):
            time.sleep(10)
    out = HERE / "main" / "runs" / f"{a.cond.upper()}_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    for i in todo:
        stem = out / name.format(i)
        if pathlib.Path(f"{stem}.json").exists():
            continue
        lock = pathlib.Path(f"{stem}.lock")
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        if a.handover or a.fresh_env:                 # (39) fresh env per hand-over episode: a reused env changes the replay's
            env.close()                               # dynamics (cause not identified; solver warm-start ruled out: 17.117 always)
            env = make_env(RES, False, horizon=WAIT + MAXS + 90 + 1500)
        try:
            r = run(env, client, states[i], seeds[i], str(stem), stages=a.stages or bool(a.handover), handover=a.handover,
                    demo_k=i)
        finally:
            lock.unlink(missing_ok=True)
        print(json.dumps(dict(cond=a.cond, ep=i, **{k: r[k] for k in ["seed", "success", "steps", "opened_ever", "mug_out_ever", "bystander_moved_any"]})), flush=True)
    env.close()


if __name__ == "__main__":
    main()
