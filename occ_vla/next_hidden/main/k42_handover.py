"""PREREG (42) addendum 9 item 4 (H-): hand-over from the pointed pinch to the trained pi0.5 (main42), two stacked microwaves.

For each job (label, state, cond): the scripted expert was run with OCC_STOP_AT_PINCH=1 and --bar-override (the pointed,
near-5x5 depth handle; GT = no override), saving the executed actions up to the last open:pinch step. Here, in a FRESH env
(as (40): a reused env changes the dynamics), env.seed(0) + reset + set_init_state (the expert's own start), replay those
actions, check the replayed state against the recorded one ((40) limits: gripper <= 2 cm, fingers <= 5 mm, door <= 2 deg,
mug <= 1 cm; failed checks are written and not counted), then hand control to the policy server for up to --max-steps steps
(no wait steps). Policy input identical to main/run_eval35.py (256 px, [::-1, ::-1], resize_with_pad 224, replan every 5).
Prompt = the location prompt of the mug's microwave. Success (primary) = Open(<target microwave>) ever true after the
hand-over; env done (mug on the plate) is recorded (descriptive).
Usage (dlsta, stowsafe env, OCC_SCENE=2mw OCC_MW=<mw>):
  python main/k42_handover.py --label lower --state 0 --cond molmo --port 8042 [--max-steps 1000]
Reads results/k42/h9/H/<cond>/<label>/state<k>_traj.npz, writes .../state<k>_ho.json and _ho.mp4."""
import argparse, json, os, pathlib, sys, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
os.environ.setdefault("OCC_SCENE", "2mw")
from build_init_states import make_env, OBJ, MW, DOOR_JOINT, TWO_MW   # noqa: E402
from libero.libero.envs.predicates import eval_predicate_fn          # noqa: E402
from robosuite.utils.transform_utils import quat2axisangle           # noqa: E402

REPLAN, RES = 5, 256
LOC = {"microwave_1": "lower", "microwave_2": "upper"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=["lower", "upper"]); ap.add_argument("--state", type=int, required=True)
    ap.add_argument("--cond", required=True); ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--root", default=str(HERE / "results" / "k42" / "h9")); ap.add_argument("--split", default="h9")
    ap.add_argument("--out-tag", default="_ho")
    ap.add_argument("--replay-only", action="store_true", help="smoke: stop after the replay check (no policy)")
    ap.add_argument("--prompt-mode", default="full", choices=["full", "splitA", "splitB"],
                    help="(42) dev-only exploration (2026-12-05): full = the location prompt throughout (add. 9). split* switch the "
                         "prompt by SIM state (privileged; dev only): full until the door is open, then a take-out prompt "
                         "(A: 'take the yellow and white mug out of the <label> microwave', B: 'pick up the yellow and white mug') "
                         "until the mug is lifted >= 3 cm above its hand-over height, then 'put the yellow and white mug on the plate'")
    ap.add_argument("--save-states", action="store_true",
                    help="(42) add. 11: save the sim state at t_open, t_open+50, t_open+150 (not after the mug is lifted >= 3 cm) "
                         "to <stem>_dstates.npz. Off = unchanged")
    a = ap.parse_args()
    assert TWO_MW and LOC[MW] == a.label, (MW, a.label)
    prompt = f"take the yellow and white mug out of the {a.label} microwave and put it on the plate"
    base = pathlib.Path(a.root) / "H" / a.cond / a.label / f"state{a.state}"
    stem = f"{base}{a.out_tag}"
    if os.path.exists(stem + ".json"):
        print("exists", stem); return
    tr = np.load(f"{base}_traj.npz")
    states = np.load(HERE / "results" / "k42" / "states" / a.split / f"{a.label}.npz")["states"]
    env = make_env(RES, False, horizon=len(tr["actions"]) + a.max_steps + 50)
    env.seed(0); env.reset(); env.set_init_state(states[a.state])
    m, d = env.sim.model._model, env.sim.data._data
    obs = None
    for act in tr["actions"]:
        obs, _, done, _ = env.step(np.asarray(act, float).tolist())
    t_ho = len(tr["actions"])
    nq = m.nq; q = env.sim.get_state().flatten()[1:1 + nq]; qr = tr["states"][-1][1:1 + nq]
    import mujoco
    def grip(qq):
        dd = mujoco.MjData(m); dd.qpos[:] = qq; mujoco.mj_kinematics(m, dd)
        return dd.site_xpos[m.site("gripper0_grip_site").id].copy()
    door = m.joint(DOOR_JOINT).qposadr[0]
    fing = [m.joint(n).qposadr[0] for n in ("gripper0_finger_joint1", "gripper0_finger_joint2")]
    mugq = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == 0 and m.body(m.jnt_bodyid[j]).name.startswith(OBJ)][0]
    chk = dict(handover_t=t_ho, eef_diff_m=float(np.linalg.norm(grip(q) - grip(qr))),
               finger_maxdiff_m=float(np.abs(q[fing] - qr[fing]).max()),
               door_diff_deg=float(np.degrees(abs(q[door] - qr[door]))),
               mug_diff_m=float(np.linalg.norm(q[mugq:mugq + 3] - qr[mugq:mugq + 3])),
               door_deg_at_handover=float(np.degrees(-q[door])), finger_qpos_at_handover=[float(q[f]) for f in fing])
    chk["replay_ok"] = (chk["eef_diff_m"] <= 0.02 and chk["finger_maxdiff_m"] <= 0.005 and chk["door_diff_deg"] <= 2.0
                        and chk["mug_diff_m"] <= 0.01)
    res = dict(label=a.label, state=a.state, cond=a.cond, mw=MW, prompt=prompt, **chk)
    if a.replay_only:
        print(json.dumps(res)); env.close(); return
    if not chk["replay_ok"]:
        res.update(opened_ever=None, success=None)
        json.dump(res, open(stem + ".json", "w"), indent=1); env.close(); print(json.dumps(res)); return
    from openpi_client import image_tools, websocket_client_policy as _wcp
    for _ in range(60):
        try:
            client = _wcp.WebsocketClientPolicy(a.host, a.port); break
        except (TimeoutError, ConnectionRefusedError, OSError):
            time.sleep(10)
    else:
        env.close(); raise SystemExit(f"no policy server at {a.host}:{a.port} (nothing written)")
    st = env.env.object_states_dict
    plan, frames, t, done, opened_t, door_max = [], [], 0, False, None, chk["door_deg_at_handover"]
    take = {"splitA": f"take the yellow and white mug out of the {a.label} microwave", "splitB": "pick up the yellow and white mug"}
    mug0 = d.qpos[mugq:mugq + 3].copy(); mug_disp_max, lifted_t, stage_t = 0.0, None, []
    cur = prompt
    sv_st, sv_t, sv_off = [], [], []
    while t < a.max_steps:
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
        frames.append(np.concatenate([img, wimg], axis=1))
        if not plan:
            el = {"observation/image": img, "observation/wrist_image": wimg,
                  "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                  "prompt": cur}
            chunk = client.infer(el)["actions"]
            plan = list(chunk[:REPLAN])
        obs, _, done, _ = env.step(np.asarray(plan.pop(0), float).tolist())
        t += 1
        door_max = max(door_max, float(np.degrees(-d.qpos[door])))
        if opened_t is None and eval_predicate_fn("open", st[MW]):
            opened_t = t
        mp = d.qpos[mugq:mugq + 3]; mug_disp_max = max(mug_disp_max, float(np.linalg.norm(mp - mug0)))
        if lifted_t is None and mp[2] - mug0[2] >= 0.03:
            lifted_t = t
        if a.save_states and opened_t is not None and lifted_t is None and t - opened_t in (0, 50, 150):
            sv_st.append(env.sim.get_state().flatten().copy()); sv_t.append(t); sv_off.append(t - opened_t)
        if a.save_states and opened_t is not None and t - opened_t >= 150:
            break      # nothing left to save; the rest of the rollout is not used in add. 11
        if a.save_states and opened_t is None and t >= 400:
            break      # add. 11: not open by step 400 of the policy -> this state is not used (counted)
        if a.prompt_mode != "full":
            new = (prompt if opened_t is None else take[a.prompt_mode] if lifted_t is None
                   else "put the yellow and white mug on the plate")
            if new != cur:
                cur = new; plan = []; stage_t.append((t, new))
        if done:
            break
    res.update(opened_ever=opened_t is not None, opened_t=opened_t, success=bool(done), steps=t, door_deg_max_after=door_max,
               prompt_mode=a.prompt_mode, prompt_switches=stage_t, mug_disp_max_m=mug_disp_max, mug_lifted_t=lifted_t)
    if a.save_states:
        res.update(saved_t=sv_t, saved_offsets=sv_off)
        if sv_st:
            np.savez_compressed(stem + "_dstates.npz", states=np.array(sv_st), t=np.array(sv_t), offsets=np.array(sv_off),
                                init_state=a.state, label=a.label)
    import imageio
    imageio.mimwrite(stem + ".mp4", frames, fps=10)
    json.dump(res, open(stem + ".json", "w"), indent=1)
    env.close()
    print(json.dumps({k: res[k] for k in ["label", "state", "cond", "replay_ok", "opened_ever", "opened_t", "success", "steps"]}), flush=True)


if __name__ == "__main__":
    main()
