"""PREREG (57) add. 2 (2026-12-13, Kevin "それで実行して"): scripted demos of the WHOLE full-occlusion task for the FT57 baseline.
Scene S4, training states cheese56_train (seeds 997_000+ top / 997_500+ middle) then cheese56_train_b (middle only).
One demo = everything from the closed drawers to the cheese on the plate, recorded as 7-d hand (OSC) actions only:
  1. open the middle drawer (scripted) -> 4 cm out of the drawer front -> straight up 20 cm -> OSC goto the start hand pose
  2. cheese visible in the middle drawer (agentview element segmentation >= 20 px, measured at the start pose after step 1)
     -> scripted retrieve_place("middle")
  3. else open the top drawer (scripted) -> back_off -> straight up 15 cm -> OSC goto start -> retrieve_place("top")
No joint-controller return (return_arm) and no state writes: every env.step in the episode is recorded.
Motions chosen by the CPU check results/cpu57e (main/probe57e_topopen.py, variants mt_up20 / mid_up20 / lift).
Recorded like (56) collect56.py: 256x256 agentview + wrist images flipped on both axes, 8-d state, 7-d action, observation
before the action. Budget 1500 steps (demos need ~310 middle / ~555 top).
  -> <out>/state{tag}_demo.npz (image, wrist_image, state, actions, success, where, prompt) + state{tag}.json
  python main/collect57e2e.py --states cheese56_train --idx 0-129 --out results/demo57e2e"""
import argparse, json, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_cheese57d as R

PROMPT = "put the cream cheese on the plate"
VIS_PX = 20
BUDGET = 1500


class RecEp(R.Ep):
    def step(self, a, phase, rec_action=None):
        if not (self.k - self.k_ret >= R.MAX_STEPS_RUN or self.done):    # same guard as R.Ep.step (it raises Budget)
            o = self.obs
            self.raw["image"].append(np.ascontiguousarray(o["agentview_image"][::-1, ::-1]))
            self.raw["wrist_image"].append(np.ascontiguousarray(o["robot0_eye_in_hand_image"][::-1, ::-1]))
            self.raw["state"].append(np.concatenate((o["robot0_eef_pos"], R.quat2axisangle(o["robot0_eef_quat"]),
                                                     o["robot0_gripper_qpos"])).astype(np.float32))
            self.raw["actions"].append(np.asarray(a, np.float32))
            self.raw["phase"].append(phase)
        super().step(a, phase, rec_action)


class _NoVideo:
    def write(self, _):
        pass

    def release(self):
        pass


def dist0(ep):
    return round(float(np.linalg.norm(ep.eef() - ep.eef_start)), 4)


def episode(ep, log):
    ep._open_script("middle", "open_middle_s"); log["q_mid"] = round(ep.q("middle"), 4)
    od = ep.open_dir("middle")
    ep.goto(ep.eef() + 0.04 * od, R.G_OPEN, "mid_exit", ep.grip_R(), n=40)
    ep.goto(ep.eef() + np.array([0, 0, 0.20]), R.G_OPEN, "mid_exit", ep.grip_R(), n=120)
    ep.goto(ep.eef_start, R.G_OPEN, "move_start", ep.R_down, n=200)
    log["dist_after_mid"] = dist0(ep)
    px = R.seg_px(ep); log["mid_seg_px"] = px
    if px >= VIS_PX:
        log["path"] = "middle"
        return ep.retrieve_place("middle")
    log["path"] = "top"
    ep._open_script("top", "open_top"); log["q_top"] = round(ep.q("top"), 4)
    ep.back_off("top")
    ep.goto(ep.eef() + np.array([0, 0, 0.15]), R.G_OPEN, "move_up", ep.R_down, n=120)
    ep.goto(ep.eef_start, R.G_OPEN, "move_start", ep.R_down, n=200)
    log["dist_after_top"] = dist0(ep)
    return ep.retrieve_place("top")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="cheese56_train", help="cheese56_train | cheese56_train_b | cheese53c_dev (CPU test only)")
    ap.add_argument("--idx", default="0-129"); ap.add_argument("--out", default=str(R.HERE / "results" / "demo57e2e"))
    a = ap.parse_args()
    R.MAX_STEPS_RUN = BUDGET
    Z = np.load(R.HERE / "main" / "init_states_hidden" / f"{a.states}.npz"); S, W, SEEDS = Z["dev"], Z["where"], Z["seeds"]
    env = R.OffScreenRenderEnv(bddl_file_name=str(R.HERE / "main" / "bddl_cheese53" / "S4.bddl"), camera_heights=256,
                               camera_widths=256, camera_names=["agentview", "robot0_eye_in_hand"],
                               camera_segmentations="element", horizon=10 ** 6)
    env.seed(7)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, min(hi + 1, len(S))):
        tag = f"_{a.states}_{i:03d}"
        if (out / f"state{tag}.json").exists():
            continue
        t0 = time.time()
        env.reset(); obs = env.set_init_state(S[i])
        for _ in range(R.WAIT):
            obs, *_ = env.step(R.DUMMY)
        ep = RecEp(env, obs, None, _NoVideo()); ep.raw = {k: [] for k in ("image", "wrist_image", "state", "actions", "phase")}
        where = str(W[i]); log, err = {}, None
        try:
            r = episode(ep, log)
        except R.Budget:
            r = dict(budget_or_done=True)
        except Exception as e:                       # recorded, not hidden
            r, err = {}, repr(e)
        try:
            succ = bool(ep.done or env.env._check_success())
        except Exception:
            succ = bool(ep.done)
        info = dict(states=a.states, i=i, seed=int(SEEDS[i]), where=where, success=succ, path_matches_where=log.get("path") == where,
                    frames=len(ep.raw["actions"]), steps=ep.k, retrieve=r, error=err, wall_s=round(time.time() - t0, 1), **log)
        if succ:
            np.savez_compressed(out / f"state{tag}_demo.npz", **{k: np.array(v) for k, v in ep.raw.items()},
                                success=True, where=where, prompt=PROMPT)
        json.dump(info, open(out / f"state{tag}.json", "w"), indent=1)
        print(json.dumps(info), flush=True)
    env.close()


if __name__ == "__main__":
    main()
