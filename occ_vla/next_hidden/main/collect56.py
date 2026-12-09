"""PREREG (56): scripted demos "take the cream cheese out of the opened drawer and put it on the plate" (scene S4,
training states main/init_states_hidden/cheese56_train.npz, seeds 997_000+ top / 997_500+ middle).
Per state: open the cheese's drawer by script, back off, set the joints back to the start values ((53) add. 2);
RECORDING STARTS HERE: (53)'s scripted retrieve_place (privileged). Recorded like (35): 256x256 agentview and wrist
images flipped on both axes, 8-d state (eef pos, axis-angle, 2 finger qpos), 7-d action, observation before the action.
  -> <out>/state{i}_demo.npz (image, wrist_image, state, actions, success, where, prompt) + state{i}.json
  python main/collect56.py --idx 0-129 --out results/demo56"""
import argparse, json, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_cheese53 as R

PROMPTS = {"top": "pick up the cream cheese from the top drawer and put it on the plate",
           "middle": "pick up the cream cheese from the middle drawer and put it on the plate"}


class RecEp(R.Ep):
    rec_on = False

    def step(self, a, phase):
        if self.rec_on and not (self.k >= R.MAX_STEPS or self.done):
            o = self.obs
            self.raw["image"].append(np.ascontiguousarray(o["agentview_image"][::-1, ::-1]))
            self.raw["wrist_image"].append(np.ascontiguousarray(o["robot0_eye_in_hand_image"][::-1, ::-1]))
            self.raw["state"].append(np.concatenate((o["robot0_eef_pos"], R.quat2axisangle(o["robot0_eef_quat"]),
                                                     o["robot0_gripper_qpos"])).astype(np.float32))
            self.raw["actions"].append(np.asarray(a, np.float32))
        super().step(a, phase)


class _NoVideo:
    def write(self, _):
        pass

    def release(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="cheese56_train", help="cheese53c_dev only for a CPU test")
    ap.add_argument("--idx", default="0-129"); ap.add_argument("--out", default=str(R.HERE / "results" / "demo56"))
    a = ap.parse_args()
    Z = np.load(R.HERE / "main" / "init_states_hidden" / f"{a.states}.npz"); S, W, SEEDS = Z["dev"], Z["where"], Z["seeds"]
    env = R.OffScreenRenderEnv(bddl_file_name=str(R.HERE / "main" / "bddl_cheese53" / "S4.bddl"), camera_heights=256,
                               camera_widths=256, camera_names=["agentview", "robot0_eye_in_hand"], horizon=10 ** 6)
    env.seed(7)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, min(hi + 1, len(S))):
        if (out / f"state{i}.json").exists():
            continue
        t0 = time.time()
        env.reset(); obs = env.set_init_state(S[i])
        for _ in range(R.WAIT):
            obs, *_ = env.step(R.DUMMY)
        ep = RecEp(env, obs, None, _NoVideo()); ep.raw = {k: [] for k in ("image", "wrist_image", "state", "actions")}
        where = str(W[i]); err, q_open = None, None
        try:
            ep._open_script(where, f"open_{where}"); q_open = ep.q(where)
            ep.back_off(where); ep.reset_arm()
            ep.rec_on = True
            r = ep.retrieve_place(where)
        except R.Budget:
            r = dict(budget_or_done=True)
        except Exception as e:                       # recorded, not hidden
            r, err = {}, repr(e)
        try:
            succ = bool(ep.done or env.env._check_success())
        except Exception:
            succ = bool(ep.done)
        info = dict(i=i, seed=int(SEEDS[i]), where=where, success=succ, q_open=None if q_open is None else round(float(q_open), 4),
                    frames=len(ep.raw["actions"]), retrieve=r, error=err, wall_s=round(time.time() - t0, 1))
        if succ:
            np.savez_compressed(out / f"state{i}_demo.npz", **{k: np.array(v) for k, v in ep.raw.items()},
                                success=True, where=where, prompt=PROMPTS[where])
        json.dump(info, open(out / f"state{i}.json", "w"), indent=1)
        print(json.dumps(info), flush=True)
    env.close()


if __name__ == "__main__":
    main()
