"""(37) task assets, step 3: history clips (no robot motion) for every dev/eval state.

For each state: load it (env.reset(); set_init_state), then render with the drawer joint SET (qpos + mj_forward,
no physics steps, robot untouched):
  closed x4 -> open the drawer to OPEN_Q (12 cm) over 8 frames -> hold open x4 -> close over 8 frames -> closed x4
(28 frames). Drawer cases open the target drawer and the bowl is carried with it (same pose relative to the
drawer's region site). 'none' opens one empty drawer: LEVELS[default_rng(seed).integers(3)].
The exact init state is restored afterwards (checked). Images are 256x256, flipped [::-1, ::-1] like the policy
view. Bowl pixels per frame are counted with element segmentation (both cameras).

Writes results/drawer37/history/<split>_<i>.npz (agent, wrist, opened_drawer, location, seed, joint_q,
bowl_pix_agent, bowl_pix_wrist), <split>_<i>_closed_{agent,wrist}.png, and history/summary_<shard>.jsonl.
Usage: python history_drawer37.py --shard k --nshards n ; then --sheets to draw contact sheets + summary.
"""
import argparse, json, os, time
import numpy as np
import mujoco
from PIL import Image
from build_drawer37 import OUT, LEVELS, LOCATIONS, CAB, CAMS, CLOSED_QPOS, make_env, handles, seg_pixels, drawer_pose

OPEN_Q = -0.12
HDIR = os.path.join(OUT, "history")


def schedule():
    C, O = CLOSED_QPOS, OPEN_Q
    opening = [C + (O - C) * k / 8 for k in range(1, 9)]
    closing = [C + (O - C) * k / 8 for k in range(7, -1, -1)]
    return np.array([C] * 4 + opening + [O] * 4 + closing + [C] * 4)


def clip(env, state, loc, seed):
    env.reset()
    env.set_init_state(state)
    m, d, jq, jv, qa, va = handles(env)
    opened = loc if loc in LEVELS else LEVELS[int(np.random.default_rng(seed).integers(3))]
    site = f"{CAB}_{opened}_region"
    _, R = drawer_pose(d, opened)
    rel = R.T @ (d.qpos[qa:qa + 3] - d.site(site).xpos)
    qs = schedule()
    agent, wrist, pa, pw = [], [], [], []
    for q in qs:
        d.qpos[jq[opened]] = q
        mujoco.mj_forward(m, d)
        if loc in LEVELS:                       # bowl rides in the drawer
            d.qpos[qa:qa + 3] = d.site(site).xpos + R @ rel
            mujoco.mj_forward(m, d)
        obs = env.env._get_observations(force_update=True)
        agent.append(obs["agentview_image"][::-1, ::-1].copy())
        wrist.append(obs["robot0_eye_in_hand_image"][::-1, ::-1].copy())
        pa.append(seg_pixels(env, obs, "agentview"))
        pw.append(seg_pixels(env, obs, "robot0_eye_in_hand"))
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    restored = bool(np.array_equal(env.sim.get_state().flatten(), state))
    return dict(agent=np.array(agent), wrist=np.array(wrist), opened_drawer=opened, joint_q=qs,
                bowl_pix_agent=np.array(pa), bowl_pix_wrist=np.array(pw)), restored


def run(shard, nshards):
    os.makedirs(HDIR, exist_ok=True)
    env = make_env()
    jobs = []
    for split in ["dev", "eval"]:
        z = np.load(os.path.join(OUT, f"{split}_states.npz"))
        jobs += [(split, i, z["states"][i], str(z["location"][i]), int(z["seed"][i])) for i in range(len(z["seed"]))]
    for split, i, state, loc, seed in jobs[shard::nshards]:
        t0 = time.time()
        r, restored = clip(env, state, loc, seed)
        np.savez_compressed(os.path.join(HDIR, f"{split}_{i}.npz"), location=loc, seed=seed, **r)
        Image.fromarray(r["agent"][0]).save(os.path.join(HDIR, f"{split}_{i}_closed_agent.png"))
        Image.fromarray(r["wrist"][0]).save(os.path.join(HDIR, f"{split}_{i}_closed_wrist.png"))
        s = dict(split=split, i=i, location=loc, seed=seed, opened=r["opened_drawer"], restored=restored,
                 pix_agent=r["bowl_pix_agent"].tolist(), pix_wrist=r["bowl_pix_wrist"].tolist(),
                 seconds=round(time.time() - t0, 1))
        with open(os.path.join(HDIR, f"summary_{shard}.jsonl"), "a") as f:
            f.write(json.dumps(s) + "\n")
        print(json.dumps({k: v for k, v in s.items() if not k.startswith("pix")}), max(s["pix_agent"]), flush=True)
    env.close()


def sheets():
    rows = [json.loads(l) for f in sorted(os.listdir(HDIR)) if f.startswith("summary_")
            for l in open(os.path.join(HDIR, f))]
    frames = [0, 4, 8, 11, 12, 15, 16, 20, 23, 27]
    for n, (split, pick) in enumerate([("dev", 0), ("dev", 1), ("eval", 0)]):
        tiles = []
        for loc in LOCATIONS:
            r = sorted([x for x in rows if x["split"] == split and x["location"] == loc], key=lambda x: x["i"])[pick]
            z = np.load(os.path.join(HDIR, f"{split}_{r['i']}.npz"))
            for key in ["agent", "wrist"]:
                tiles.append(np.concatenate([np.array(Image.fromarray(z[key][k]).resize((128, 128))) for k in frames], 1))
        Image.fromarray(np.concatenate(tiles, 0)).save(os.path.join(HDIR, f"contact_sheet_{n}_{split}{pick}.png"))
    out = {"n": len(rows), "restored_all": all(r["restored"] for r in rows)}
    for loc in LOCATIONS:
        rr = [r for r in rows if r["location"] == loc]
        pa = np.array([r["pix_agent"] for r in rr]); pw = np.array([r["pix_wrist"] for r in rr])
        openf = slice(12, 16)                          # the 4 hold-open frames
        out[loc] = dict(n=len(rr), closed_frames_max_pix_agent=int(pa[:, :4].max()),
                        closed_frames_max_pix_wrist=int(pw[:, :4].max()),
                        open_min_pix_agent=int(pa[:, openf].min()), open_median_pix_agent=float(np.median(pa[:, openf])),
                        open_max_pix_agent=int(pa[:, openf].max()),
                        open_min_pix_wrist=int(pw[:, openf].min()), open_median_pix_wrist=float(np.median(pw[:, openf])),
                        n_open_agent_zero=int((pa[:, openf].max(1) == 0).sum()),
                        opened_counts={L: sum(r["opened"] == L for r in rr) for L in LEVELS})
    json.dump(out, open(os.path.join(HDIR, "summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--sheets", action="store_true")
    a = ap.parse_args()
    sheets() if a.sheets else run(a.shard, a.nshards)
