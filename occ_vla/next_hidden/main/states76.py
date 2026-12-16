"""PREREG (76) draft v3, stage 0 gate 1: start states for the two-microwave + cabinet scene (main/bddl_76/G76.bddl).

Each state: chocolate_pudding_1 in the closed TOP or MIDDLE drawer (gen69_states.py ROT90=1, i.e. the (69) G2 recipe) and
white_yellow_mug_1 in the closed LOWER or UPPER microwave (the other microwave is empty = the goal), both doors shut.
Groups (obj drawer x empty microwave): top/lower, top/upper, middle/lower, middle/upper; mug goes in the OTHER microwave.
Mug placement = scripts/build_init_states.py ((42)): door set open, mug teleported to the interior centre (x from the side
walls g3/g4 + x_off, y from the back wall g6, dropped 3 mm above the floor g7), yaw following the microwave, settle 40,
both doors set to -0.001 rad, settle 160.
Checks (all must pass): pudding and mug 0 px in both cameras (element segmentation and RGB), both doors |q| <= 0.005 rad
and mug not touching its door, top/middle drawers |q| <= 5 mm, still over 100 steps (<= 1 mm, every free body), no contact
deeper than 1 mm, LIBERO In(mug, <occupied>_heating_region).
  python main/states76.py --out gen76_dev --base 950000 --n 5 --tries 15     (never overwrites)
"""
import argparse, hashlib, json, pathlib, random, sys
import numpy as np, mujoco
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import hidden_initstates as h
import probe76 as P
from libero.libero.envs.predicates import eval_predicate_fn

MUG = "white_yellow_mug_1"
GROUPS = [("top", "lower"), ("top", "upper"), ("middle", "lower"), ("middle", "upper")]   # (pudding drawer, EMPTY microwave)
OTHER = {"lower": "upper", "upper": "lower"}
h.OBJ = P.OBJ


def pix(obs, m, cam, name):
    ids = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(name)]
    return int(np.isin(obs[f"{cam}_segmentation_element"][..., 0], ids).sum())


def put_mug(env, mw, rng, x_off, jit):
    m, d = env.sim.model._model, env.sim.data._data
    qa, va = h.free_adr(m, MUG)
    g = lambda n: m.geom(n).id
    jw = m.joint(f"{mw}_microjoint")
    d.qpos[jw.qposadr[0]] = -1.5; d.qvel[jw.dofadr[0]] = 0.0; mujoco.mj_forward(m, d)
    R_mw = d.body(f"{mw}_main").xmat.reshape(3, 3).copy()
    floor_top = d.geom_xpos[g(f"{mw}_g7")][2] + m.geom_size[g(f"{mw}_g7")][2]
    x_c = 0.5 * ((d.geom_xpos[g(f"{mw}_g3")][0] + m.geom_size[g(f"{mw}_g3")][0])
                 + (d.geom_xpos[g(f"{mw}_g4")][0] - m.geom_size[g(f"{mw}_g4")][0]))
    off_w = R_mw @ np.array([x_off, 0.0, 0.0])
    x_c, y_c = x_c + off_w[0], d.geom_xpos[g(f"{mw}_g6")][1] + off_w[1]
    mug_g = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith(MUG)]
    def half_z(i):
        if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
            return float(np.abs(d.geom_xmat[i].reshape(3, 3)[2]) @ m.geom_size[i])
        return float(m.geom_rbound[i])
    q_rel = np.zeros(4); mujoco.mju_mat2Quat(q_rel, R_mw.flatten())
    q_new = np.zeros(4); mujoco.mju_mulQuat(q_new, q_rel, d.qpos[qa + 3:qa + 7].copy()); d.qpos[qa + 3:qa + 7] = q_new
    mujoco.mj_forward(m, d)
    bottom_off = d.qpos[qa + 2] - min(d.geom_xpos[i][2] - half_z(i) for i in mug_g)
    d.qpos[qa:qa + 3] = [x_c + rng.uniform(-jit, jit), y_c + rng.uniform(-jit, jit), floor_top + bottom_off + 0.003]
    d.qvel[va:va + 6] = 0.0; mujoco.mj_forward(m, d)
    for _ in range(40):
        env.step(h.DUMMY)
    for w in P.MWS.values():
        j = m.joint(f"{w}_microjoint"); d.qpos[j.qposadr[0]] = -0.001; d.qvel[j.dofadr[0]] = 0.0
    mujoco.mj_forward(m, d)
    for _ in range(160):
        env.step(h.DUMMY)
    return qa


def build_one(env, seed, drawer, empty, a):
    h.SPEC["G76"] = dict(anchor=("site", f"wooden_cabinet_1_{drawer}_region"), offset=(0.0, 0.03, 0.0), jitter=0.01,
                         rot_z=np.pi / 2, x_anchor=("body", f"wooden_cabinet_1_cabinet_{drawer}"), x_offset=0.003)
    c1, st = h.build("G76", h.SPEC["G76"]["offset"], seed, env)
    m, d = env.sim.model._model, env.sim.data._data
    env.sim.set_state_from_flattened(st); env.sim.forward()
    occ = P.MWS[OTHER[empty]]
    qa_m = put_mug(env, occ, np.random.default_rng(seed + 7), a.x_off, a.jitter)
    movable = [b for b in range(1, m.nbody) if m.body_rootid[b] == b and not m.body(b).name.startswith(("robot", "mount", "gripper"))
               and any(m.jnt_type[j] == 0 for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]))]
    st2 = env.sim.get_state().flatten().copy()
    p0 = {b: d.xpos[b].copy() for b in movable}; worst, wname = 0.0, ""
    for _ in range(100):
        env.step(h.DUMMY)
        for b in movable:
            v = float(np.abs(d.xpos[b] - p0[b]).sum())
            if v > worst:
                worst, wname = v, m.body(b).name
    env.sim.set_state_from_flattened(st2); env.sim.forward()
    obs = env.env._get_observations(force_update=True)
    qa_p, _ = h.free_adr(m, P.OBJ)
    door = {k: round(float(d.qpos[m.joint(f"{w}_microjoint").qposadr[0]]), 4) for k, w in P.MWS.items()}
    drw = {k: round(float(d.qpos[m.joint(f"wooden_cabinet_1_{k}_level").qposadr[0]]), 4) for k in ("top", "middle")}
    door_b = m.body(f"{occ}_microdoorroot").id
    mug_b = {i for i in range(m.nbody) if m.body(i).name.startswith(MUG)}
    touch = any(({m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]} & mug_b)
                and door_b in {m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]} for i in range(d.ncon))
    st_d = env.env.object_states_dict
    c = dict(seed=seed, drawer=drawer, empty=empty, occupied=OTHER[empty], pudding_build=dict(kept=c1["kept"], pix_seg=c1["pix_seg"]),
             pix_seg_pudding=[pix(obs, m, cm, P.OBJ) for cm in h.CAMS], pix_seg_mug=[pix(obs, m, cm, MUG) for cm in h.CAMS],
             pix_rgb_pudding=h.rgb_diff(env, m, d, qa_p), pix_rgb_mug=h.rgb_diff(env, m, d, qa_m),
             door_q=door, drawer_q=drw, mug_touches_door=bool(touch),
             mug_in=bool(eval_predicate_fn("in", st_d[MUG], st_d[f"{occ}_heating_region"])),
             still_max_disp_mm=round(worst * 1000, 2), worst_body=wname,
             deepest_pen_mm=round(float(-min([d.contact[i].dist for i in range(d.ncon)] + [0.0])) * 1000, 2))
    c["kept"] = (c1["kept"] and c["pix_seg_pudding"] == [0, 0] and c["pix_seg_mug"] == [0, 0] and c["pix_rgb_pudding"] == [0, 0]
                 and c["pix_rgb_mug"] == [0, 0] and all(abs(v) <= 0.005 for v in door.values()) and not touch
                 and all(abs(v) <= 0.005 for v in drw.values()) and worst <= 0.001 and c["deepest_pen_mm"] < 1.0 and c["mug_in"])
    return c, st2, obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--base", type=int, required=True)
    ap.add_argument("--n", type=int, default=5); ap.add_argument("--tries", type=int, default=15)
    ap.add_argument("--x-off", type=float, default=-0.011); ap.add_argument("--jitter", type=float, default=0.006)
    ap.add_argument("--groups", default="0,1,2,3"); ap.add_argument("--img", type=int, default=1)
    a = ap.parse_args()
    od = HERE / "main" / "init_states_hidden"; npz = od / f"{a.out}.npz"
    assert not npz.exists(), "never overwritten"
    imgd = HERE / "main" / "runs" / f"states76_{a.out}_img"; imgd.mkdir(parents=True, exist_ok=True)
    env = P.make_env(256)
    kept, meta, log = [], [], []
    for gi in map(int, a.groups.split(",")):
        drawer, empty = GROUPS[gi]; n = 0
        for i in range(a.tries):
            if n >= a.n:
                break
            seed = a.base + 100 * gi + i
            c, st, obs = build_one(env, seed, drawer, empty, a)
            log.append(c); print(json.dumps(c), flush=True)
            if c["kept"]:
                kept.append(st); meta.append(dict(seed=seed, drawer=drawer, empty=empty)); n += 1
                if a.img:
                    import cv2
                    for cm in h.CAMS:
                        cv2.imwrite(str(imgd / f"{seed}_{cm}.png"), cv2.cvtColor(obs[f"{cm}_image"][::-1, ::-1], cv2.COLOR_RGB2BGR))
    np.savez_compressed(npz, states=np.array(kept), drawer=np.array([x["drawer"] for x in meta]),
                        empty=np.array([x["empty"] for x in meta]), seeds=np.array([x["seed"] for x in meta]))
    json.dump(dict(bddl=P.BDDL, bddl_md5=hashlib.md5(open(P.BDDL, "rb").read()).hexdigest(), args=vars(a), n_kept=len(kept),
                   n_tried=len(log), log=log, sha256=hashlib.sha256(open(npz, "rb").read()).hexdigest()),
              open(str(npz).replace(".npz", ".json"), "w"), indent=1)
    print("kept", len(kept), "of", len(log), flush=True)


if __name__ == "__main__":
    main()
