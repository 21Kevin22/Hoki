"""(37) task assets, step 1: init states with the black bowl in the top / middle / bottom drawer of
wooden_cabinet_1 (all three drawers CLOSED), or 'none' (bowl visible on the table, all drawers closed).

Scene: drawer_retrieval's `bowl` BDDL (LIBERO-Spatial scene; at reset the top drawer is open with
akita_black_bowl_1 inside). Generalises drawer_retrieval/scripts/build_init_states.py (not modified):

  top     carry: record the bowl pose in the top drawer's frame, slide the top drawer shut, put the bowl back at
          the same pose in the drawer's frame (it moves with the drawer).
  middle  the same pose relative to the drawer's region site (taken in the open top drawer) is re-applied at the
  bottom  CLOSED middle / bottom drawer's region site after closing the top drawer (same slide axis; z differs).
  none    all drawers closed; the bowl is put upright on the table at a seeded xy, >= 10 cm from the other
          objects and outside the drawers' opening sweep.

Then zero-action settling (40 + 40 steps) and every check below; a state is kept only if all pass:
  closed       every drawer within 3 mm of shut AND LIBERO's Close predicate for every drawer region
  inside       In(bowl, <loc>_region) for the target drawer; for 'none': not In any drawer region
  hidden       drawers: 0 bowl pixels in both cameras (element segmentation, 256x256)
  visible      none: > 0 bowl pixels in agentview (segmentation)
  stable       bowl moves < 2 mm over the last 40 settle steps
  no_overlap   no contact deeper than 1 mm
  reload       env.reset(); set_init_state(state); 10 zero steps (openpi num_steps_wait): closed/inside/hidden
               (or visible) still true, and bowl moved < 2 mm vs the saved state
  rgb          drawers: 0 bowl pixels in RGB in both cameras after the reload (normal vs bowl-transparent render
               at 256x256, max channel diff > 10; as scripts/rgb_visibility.py); none: > 0 in agentview

Pitfalls (drawer_retrieval README): MuJoCo handles are re-taken after every env.reset(); closed joint = 0.0015.
CPU only: MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES="".
Output (incremental, one npz write per kept state): results/drawer37/build/<loc>/{states.npz,checks.jsonl,img/}
"""
import argparse, json, os, time
import numpy as np
import mujoco
from PIL import Image
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.predicates import eval_predicate_fn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "results", "drawer37")
BDDL = ("/home/ubuntu/slocal1/drawer_retrieval/bddl/"
        "open_the_top_drawer_of_the_wooden_cabinet_and_place_the_black_bowl_in_it_on_the_plate.bddl")
CAMS = ["agentview", "robot0_eye_in_hand"]
OBJ, CAB = "akita_black_bowl_1", "wooden_cabinet_1"
LEVELS = ["top", "middle", "bottom"]
LOCATIONS = LEVELS + ["none"]
SEED_BASE = {"top": 0, "middle": 1000, "bottom": 2000, "none": 3000}
CLOSED_QPOS = 0.0015
CLOSED_TOL = 0.003
RES = 256
RGB_THRESH = 10
TABLE_Z = 0.9
BOWL_REST_DZ = -0.0016          # measured: bowl body origin rests at z = 0.8984 on the table (top at 0.900)


def make_env():
    return OffScreenRenderEnv(bddl_file_name=BDDL, camera_heights=RES, camera_widths=RES,
                              camera_segmentations="element", camera_names=CAMS)


def handles(env):
    """MuJoCo handles; robosuite rebuilds the sim on every reset, so call this after each reset."""
    m, d = env.sim.model._model, env.sim.data._data
    jq = {L: m.joint(f"{CAB}_{L}_level").qposadr[0] for L in LEVELS}
    jv = {L: m.joint(f"{CAB}_{L}_level").dofadr[0] for L in LEVELS}
    free = m.joint(f"{OBJ}_joint0")
    return m, d, jq, jv, free.qposadr[0], free.dofadr[0]


def bowl_geoms(m):
    return [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(OBJ)]


def seg_pixels(env, obs, cam):
    return int(np.isin(obs[f"{cam}_segmentation_element"][..., 0], bowl_geoms(env.sim.model._model)).sum())


def rgb_pixels(env, obs):
    """Bowl pixels in RGB: render with the bowl transparent (rendering only) and count changed pixels."""
    m = env.sim.model._model
    g = bowl_geoms(m)
    a0 = m.geom_rgba[g, 3].copy()
    m.geom_rgba[g, 3] = 0.0
    hid = env.env._get_observations(force_update=True)
    m.geom_rgba[g, 3] = a0
    env.env._get_observations(force_update=True)
    return {c: int((np.abs(obs[f"{c}_image"].astype(int) - hid[f"{c}_image"].astype(int)).max(-1) > RGB_THRESH).sum())
            for c in CAMS}


def deepest_penetration_mm(d):
    return float(-min([d.contact[i].dist for i in range(d.ncon)] + [0.0]) * 1000)


def zero_steps(env, n):
    obs = None
    for _ in range(n):
        obs, *_ = env.step(np.zeros(7))
    return obs


def drawer_pose(d, L):
    b = d.body(f"{CAB}_cabinet_{L}")
    return b.xpos.copy(), b.xmat.reshape(3, 3).copy()


def predicates(env, d, jq, loc):
    st = env.env.object_states_dict
    r = dict(drawer_qpos={L: round(float(d.qpos[jq[L]]), 4) for L in LEVELS})
    r["closed_tol"] = all(d.qpos[jq[L]] > -CLOSED_TOL for L in LEVELS)
    r["closed_libero"] = all(bool(eval_predicate_fn("close", st[f"{CAB}_{L}_region"])) for L in LEVELS)
    ins = {L: bool(eval_predicate_fn("in", st[OBJ], st[f"{CAB}_{L}_region"])) for L in LEVELS}
    r["in_region"] = ins
    r["inside_ok"] = (not any(ins.values())) if loc == "none" else (ins[loc] and sum(ins.values()) == 1)
    return r


def place(env, loc, rng):
    """Post-process a fresh reset state (top drawer open, bowl inside) into the target configuration."""
    m, d, jq, jv, qa, va = handles(env)
    zero_steps(env, 10)
    # the three drawer bodies share one frame (origin at the cabinet base; the level height is in the geoms),
    # so the pose is taken relative to the drawer's region site (which moves with its drawer)
    _, tR = drawer_pose(d, "top")
    rel_p = tR.T @ (d.qpos[qa:qa + 3] - d.site(f"{CAB}_top_region").xpos)   # bowl relative to the top region site
    oq = d.qpos[qa + 3:qa + 7].copy()
    for L in LEVELS:
        d.qpos[jq[L]] = CLOSED_QPOS
        d.qvel[jv[L]] = 0.0
    mujoco.mj_forward(m, d)
    if loc in LEVELS:
        _, R = drawer_pose(d, loc)
        d.qpos[qa:qa + 3] = d.site(f"{CAB}_{loc}_region").xpos + R @ rel_p
        d.qpos[qa + 3:qa + 7] = oq
        extra = dict(rel_p=rel_p.round(4).tolist())
    else:
        others = {n: d.body(f"{n}_main").xpos[:2].copy() for n in
                  ["plate_1", "cookies_1", "glazed_rim_porcelain_ramekin_1", "flat_stove_1", "akita_black_bowl_2"]}
        cab = d.body(f"{CAB}_main").xpos[:2].copy()
        for _ in range(1000):
            xy = np.array([rng.uniform(-0.22, 0.12), rng.uniform(-0.10, 0.15)])
            if min(np.linalg.norm(xy - v) for v in others.values()) < 0.10:
                continue
            if np.linalg.norm(xy - others["flat_stove_1"]) < 0.16:
                continue
            # keep out of the cabinet and its drawers' opening sweep (drawers open 16 cm along the slide axis)
            if np.linalg.norm(xy - cab) < 0.20 or np.linalg.norm(xy - (cab + SLIDE_XY * 0.16)) < 0.16:
                continue
            break
        else:
            raise RuntimeError("no free table spot")
        yaw = rng.uniform(-np.pi, np.pi)
        d.qpos[qa:qa + 3] = [xy[0], xy[1], TABLE_Z + BOWL_REST_DZ + 0.002]
        d.qpos[qa + 3:qa + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        extra = dict(table_xy=xy.round(4).tolist())
    d.qvel[va:va + 6] = 0.0
    mujoco.mj_forward(m, d)
    return extra


SLIDE_XY = None


def slide_axis(env):
    """World-xy unit vector along which the drawers open (from the reset state: top drawer open)."""
    m, d, jq, *_ = handles(env)
    p_open = d.body(f"{CAB}_cabinet_top").xpos[:2].copy()
    p_mid = d.body(f"{CAB}_cabinet_middle").xpos[:2].copy()     # middle is closed at reset
    v = p_open - p_mid
    return v / np.linalg.norm(v)


def run_try(env, loc, seed, out):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    env.seed(seed)
    env.reset()
    global SLIDE_XY
    if SLIDE_XY is None:
        SLIDE_XY = slide_axis(env)
    extra = place(env, loc, rng)
    m, d, jq, jv, qa, va = handles(env)
    zero_steps(env, 40)
    p0 = d.qpos[qa:qa + 3].copy()
    obs = zero_steps(env, 40)
    p1 = d.qpos[qa:qa + 3].copy()
    c = dict(location=loc, seed=seed, **extra, **predicates(env, d, jq, loc))
    c["pix_seg"] = {cam: seg_pixels(env, obs, cam) for cam in CAMS}
    c["drift_mm"] = round(float(np.linalg.norm(p1 - p0) * 1000), 2)
    c["deepest_penetration_mm"] = round(deepest_penetration_mm(d), 2)
    c["bowl_pos"] = p1.round(4).tolist()
    if loc == "none":
        c["vis_ok"] = c["pix_seg"]["agentview"] > 0
    else:
        c["vis_ok"] = c["pix_seg"]["agentview"] == 0 and c["pix_seg"]["robot0_eye_in_hand"] == 0
    c["stable"] = c["drift_mm"] < 2.0
    c["no_overlap"] = c["deepest_penetration_mm"] < 1.0
    ok = all([c["closed_tol"], c["closed_libero"], c["inside_ok"], c["vis_ok"], c["stable"], c["no_overlap"]])
    state = env.sim.get_state().flatten().copy()
    if ok:   # reload check, as the policy will see it (10 zero steps), with the RGB check
        env.reset()
        obs = env.set_init_state(state)
        m, d, jq, jv, qa, va = handles(env)
        c["reload_state_equal"] = bool(np.allclose(env.sim.get_state().flatten(), state))
        obs = zero_steps(env, 10)
        r = predicates(env, d, jq, loc)
        c["reload_closed"] = r["closed_tol"] and r["closed_libero"]
        c["reload_inside"] = r["inside_ok"]
        c["reload_move_mm"] = round(float(np.linalg.norm(d.qpos[qa:qa + 3] - p1) * 1000), 2)
        c["reload_pix_seg"] = {cam: seg_pixels(env, obs, cam) for cam in CAMS}
        c["reload_pix_rgb"] = rgb_pixels(env, obs)
        if loc == "none":
            c["reload_vis_ok"] = c["reload_pix_seg"]["agentview"] > 0 and c["reload_pix_rgb"]["agentview"] > 0
        else:
            c["reload_vis_ok"] = (sum(c["reload_pix_seg"].values()) == 0 and sum(c["reload_pix_rgb"].values()) == 0)
        ok = all([c["reload_state_equal"], c["reload_closed"], c["reload_inside"], c["reload_move_mm"] < 2.0,
                  c["reload_vis_ok"]])
        if ok:
            for cam in CAMS:
                Image.fromarray(obs[f"{cam}_image"][::-1, ::-1]).save(os.path.join(out, "img", f"s{seed}_{cam}.png"))
    c["kept"] = bool(ok)
    c["seconds"] = round(time.time() - t0, 1)
    return c, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loc", choices=LOCATIONS, required=True)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--max-tries", type=int, default=80)
    ap.add_argument("--seed-start", type=int, default=None, help="default SEED_BASE[loc]")
    ap.add_argument("--tag", default="", help="subdir suffix (probe runs)")
    args = ap.parse_args()
    out = os.path.join(OUT, "build", args.loc + args.tag)
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    sp = os.path.join(out, "states.npz")
    kept, seeds = [], []
    done = set()
    if os.path.exists(sp):                                  # resume
        z = np.load(sp)
        kept, seeds = list(z["states"]), list(z["seed"])
    if os.path.exists(os.path.join(out, "checks.jsonl")):
        done = {json.loads(l)["seed"] for l in open(os.path.join(out, "checks.jsonl"))}
    env = make_env()
    s0 = SEED_BASE[args.loc] if args.seed_start is None else args.seed_start
    for seed in range(s0, s0 + args.max_tries):
        if len(kept) >= args.n:
            break
        if seed in done:
            continue
        c, state = run_try(env, args.loc, seed, out)
        if c["kept"]:
            kept.append(state); seeds.append(seed)
            np.savez_compressed(sp + ".tmp.npz", states=np.array(kept), seed=np.array(seeds),
                                location=np.array([args.loc] * len(kept)))
            os.replace(sp + ".tmp.npz", sp)
        with open(os.path.join(out, "checks.jsonl"), "a") as f:
            f.write(json.dumps(c) + "\n")
        print(json.dumps(c), flush=True)
    print(f"{args.loc}: kept {len(kept)}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
