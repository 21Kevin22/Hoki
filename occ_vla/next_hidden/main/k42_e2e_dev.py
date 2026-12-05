"""(42) dev-only exploration (2026-12-05, before addendum 12; outside every count): main42 from the START of the episode, no
scripted reach / pinch. Two stacked microwaves (OCC_SCENE=2mw, OCC_MW = the mug's microwave), dev states only
(results/k42/states/dev/<label>.npz; never h9/h10/h11/test/fresh/eval_states.npz). Fresh env per episode, env.seed(0) + reset +
set_init_state, 10 wait steps ([0]*6+[-1], as openpi's LIBERO example), then the policy for up to --max-steps steps.
Policy input identical to main/k42_handover.py (256 px, [::-1, ::-1], resize_with_pad 224, replan every 5). Prompt = the location
prompt of the mug's microwave (same text as k42_handover.py). Records: door ever open (target microwave), first open step,
max door angle, mug lifted >= 3 cm, env done (mug on plate), steps; mp4 of what the policy saw.
Usage (dlsta, stowsafe env): OCC_SCENE=2mw OCC_MW=microwave_1 python main/k42_e2e_dev.py --label lower --state 0 --port 8047
Writes results/k42/dev_e2e/<tag>/<label>/state<k>.json + .mp4; skips existing json."""
import argparse, json, os, pathlib, sys, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
os.environ.setdefault("OCC_SCENE", "2mw")
from build_init_states import make_env, OBJ, MW, DOOR_JOINT, TWO_MW   # noqa: E402
from libero.libero.envs.predicates import eval_predicate_fn          # noqa: E402
from robosuite.utils.transform_utils import quat2axisangle           # noqa: E402

REPLAN, RES, WAIT = 5, 256, 10
LOC = {"microwave_1": "lower", "microwave_2": "upper"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=["lower", "upper"]); ap.add_argument("--state", type=int, required=True)
    ap.add_argument("--port", type=int, required=True); ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--max-steps", type=int, default=1000); ap.add_argument("--tag", default="main42")
    ap.add_argument("--split", default="dev", help="(42) add. 12: states split (dev = exploration; h12 = add. 12 stage 0/1)")
    ap.add_argument("--save-closed-at", default="", help="(42) add. 12: comma list of policy steps; save the sim state there while the door is NOT yet open to <stem>_cstates.npz, and stop after the last one or when the door opens. Empty = unchanged")
    a = ap.parse_args()
    assert TWO_MW and LOC[MW] == a.label, (MW, a.label)
    out = HERE / "results" / "k42" / ("dev_e2e" if a.split == "dev" else f"{a.split}_e2e") / a.tag / a.label; out.mkdir(parents=True, exist_ok=True)
    stem = str(out / f"state{a.state}")
    if os.path.exists(stem + ".json"):
        print("exists", stem); return
    prompt = f"take the yellow and white mug out of the {a.label} microwave and put it on the plate"
    states = np.load(HERE / "results" / "k42" / "states" / a.split / f"{a.label}.npz")["states"]
    env = make_env(RES, False, horizon=WAIT + a.max_steps + 50)
    env.seed(0); env.reset(); obs = env.set_init_state(states[a.state])
    m, d = env.sim.model._model, env.sim.data._data
    door = m.joint(DOOR_JOINT).qposadr[0]
    mugq = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == 0 and m.body(m.jnt_bodyid[j]).name.startswith(OBJ)][0]
    for _ in range(WAIT):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    from openpi_client import image_tools, websocket_client_policy as _wcp
    for _ in range(60):
        try:
            client = _wcp.WebsocketClientPolicy(a.host, a.port); break
        except (TimeoutError, ConnectionRefusedError, OSError):
            time.sleep(10)
    else:
        env.close(); raise SystemExit(f"no policy server at {a.host}:{a.port} (nothing written)")
    st = env.env.object_states_dict
    mug0 = d.qpos[mugq:mugq + 3].copy()
    save_at = sorted(int(x) for x in a.save_closed_at.split(",") if x); cs, ct = [], []
    plan, frames, t, done, opened_t, lifted_t, door_max = [], [], 0, False, None, None, 0.0
    while t < a.max_steps:
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
        frames.append(np.concatenate([img, wimg], axis=1))
        if not plan:
            el = {"observation/image": img, "observation/wrist_image": wimg,
                  "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                  "prompt": prompt}
            plan = list(client.infer(el)["actions"][:REPLAN])
        obs, _, done, _ = env.step(np.asarray(plan.pop(0), float).tolist())
        t += 1
        door_max = max(door_max, float(np.degrees(-d.qpos[door])))
        if opened_t is None and eval_predicate_fn("open", st[MW]):
            opened_t = t
        if lifted_t is None and d.qpos[mugq + 2] - mug0[2] >= 0.03:
            lifted_t = t
        if save_at:
            if opened_t is None and t in save_at:
                cs.append(env.sim.get_state().flatten().copy()); ct.append(t)
            if opened_t is not None or t >= save_at[-1]:
                break      # add. 12: nothing left to save
        if done:
            break
    res = dict(label=a.label, state=a.state, mw=MW, prompt=prompt, opened_ever=opened_t is not None, opened_t=opened_t,
               door_deg_max=door_max, mug_lifted_t=lifted_t, success=bool(done), steps=t,
               mug_disp_m=float(np.linalg.norm(d.qpos[mugq:mugq + 3] - mug0)))
    if save_at:
        res.update(saved_t=ct, save_closed_at=save_at)
        if cs:
            np.savez_compressed(stem + "_cstates.npz", states=np.array(cs), t=np.array(ct), init_state=a.state, label=a.label)
    import imageio
    imageio.mimwrite(stem + ".mp4", frames, fps=10)
    json.dump(res, open(stem + ".json", "w"), indent=1)
    env.close()
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
