"""6-1: build init states with the mug inside the CLOSED microwave (KITCHEN_SCENE6, plate added).

LIBERO's sampler cannot put an object inside a closed microwave, so reset states are post-processed:
reset (door open, mug on table) -> teleport the mug to the microwave's heating-region centre (+ xy jitter,
dropped from just above the region floor) -> settle with the door open -> set the door joint to closed ->
settle with zero actions. A state is kept only if every check passes:

  closed      LIBERO's Close(microwave_1) predicate (door qpos > -0.005 rad)
  inside      LIBERO's In(white_yellow_mug_1, microwave_1_heating_region)
  hidden      0 mug pixels in the third-person and wrist cameras (element segmentation)
  stable      mug moves < 2 mm over the last 40 settle steps
  no_overlap  no contact penetrates deeper than 1 mm
  rgb_hidden  0 mug pixels in RGB at 256x256 in both cameras (mug vs mug-transparent render, diff > 10):
              the door glass (alpha 0.25) is opaque in segmentation but not in RGB
  door_shut   door < 0.3 deg open and the mug does not touch the door (else it can pop the door ajar)
  goal_false  the task goal (On mug plate) is false at start

Render: EGL (same backend for every stage). Pin a GPU for rendering only, e.g. CUDA_VISIBLE_DEVICES=2.
Writes results/init/{init_states.npz, init_checks.json, images/}.
"""
import argparse, json, os, time
import numpy as np
import mujoco
from PIL import Image
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.predicates import eval_predicate_fn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# PREREG (42) addendum 3: OCC_SCENE=2mw selects the two-microwave scene; OCC_MW picks the microwave that holds the mug.
# Unset = the original one-microwave scene (every earlier stage stays reproducible).
TWO_MW = os.environ.get("OCC_SCENE") == "2mw"
BDDL = os.path.join(HERE, "bddl",
                    "KITCHEN_SCENE6_two_microwaves_put_the_yellow_and_white_mug_on_the_plate.bddl" if TWO_MW else
                    "KITCHEN_SCENE6_take_the_yellow_and_white_mug_out_of_the_microwave_and_put_it_on_the_plate.bddl")
CAMS = ["agentview", "robot0_eye_in_hand"]
MW = os.environ.get("OCC_MW", "microwave_1") if TWO_MW else "microwave_1"
MWS = ["microwave_1", "microwave_2"] if TWO_MW else ["microwave_1"]
# PREREG (42) addendum 2 item 5: OCC_VISIBLE=1 (2mw only) keeps the mug on the table where LIBERO's sampler put it,
# shuts both doors, and requires the mug to be VISIBLE in both cameras (visible-mug demos / visible control).
VISIBLE = TWO_MW and os.environ.get("OCC_VISIBLE") == "1"
MW_STACK_DZ = 0.19   # microwave_1 collision boxes span z 0.920-1.108
OBJ, REGION, PLATE = "white_yellow_mug_1", f"{MW}_heating_region", "plate_1"
DOOR_JOINT = f"{MW}_microjoint"
DOOR_CLOSED = -0.001   # range [-2.094, 0]; LIBERO Close = qpos > -0.005


def object_pixels(env, obs, cam, obj):
    m = env.sim.model._model
    ids = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(obj)]
    return int(np.isin(obs[f"{cam}_segmentation_element"][..., 0], ids).sum())


def deepest_penetration_mm(sim):
    d = sim.data._data
    return float(-min([d.contact[i].dist for i in range(d.ncon)] + [0.0]) * 1000)


def zero_steps(env, n):
    obs = None
    for _ in range(n):
        obs, *_ = env.step(np.zeros(7))
    return obs


OPAQUE_MATERIALS = tuple(f"{w}_micro_window" for w in MWS)   # door glass: alpha 0.25 in LIBERO's microwave.xml


class OpaqueGlassEnv(OffScreenRenderEnv):
    """The task's env: LIBERO's OffScreenRenderEnv with the microwave door glass made opaque (alpha 1).

    Why (PREREG_next.md, 2026-11-19): with alpha 0.25 the mug inside the closed microwave is visible in RGB through
    the door (wrist camera while the arm moves; 1-18 px in the third-person camera at some init states), which
    breaks the premise "the object is inside a closed container and cannot be seen". Rendering only: the glass is a
    visual mesh (contype 0); the door's collision box is untouched. robosuite rebuilds the MuJoCo model on every
    reset(), so the patch is re-applied after each reset and the reset observation is re-rendered.
    """

    def _patch(self):
        m = self.env.sim.model._model
        for name in OPAQUE_MATERIALS:
            m.mat_rgba[m.material(name).id, 3] = 1.0
        if TWO_MW:   # (42) add. 3: microwave_2 stacked on microwave_1 (side by side blocked the arm, see PREREG)
            b1, b2 = m.body("microwave_1_main").id, m.body("microwave_2_main").id
            m.body_pos[b2] = m.body_pos[b1] + np.array([0.0, 0.0, MW_STACK_DZ])
            m.body_quat[b2] = m.body_quat[b1]
            mujoco.mj_forward(m, self.env.sim.data._data)

    def reset(self):
        super().reset()
        self._patch()
        return self.env._get_observations(force_update=True)


def make_env(res=128, depth=False, **kw):
    return OpaqueGlassEnv(bddl_file_name=BDDL, camera_heights=res, camera_widths=res,
                          camera_segmentations="element", camera_names=CAMS, camera_depths=depth, **kw)


def check_state(env, obs, p0, p1):
    """Return the check dict for the current state (shared with verify_init_states.py)."""
    d = env.sim.data._data
    m = env.sim.model._model
    st = env.env.object_states_dict
    c = dict(
        door_qpos=round(float(d.qpos[m.joint(DOOR_JOINT).qposadr[0]]), 4),
        closed=all(bool(eval_predicate_fn("close", st[w])) for w in MWS),   # 2mw: both doors must be shut
        inside=bool(eval_predicate_fn("in", st[OBJ], st[REGION])),
        goal_false=not bool(eval_predicate_fn("on", st[OBJ], st[PLATE])),
        pixels_agentview=object_pixels(env, obs, "agentview", OBJ),
        pixels_wrist=object_pixels(env, obs, "robot0_eye_in_hand", OBJ),
        drift_mm=round(float(np.linalg.norm(p1 - p0) * 1000), 2),
        deepest_penetration_mm=round(deepest_penetration_mm(env.sim), 2),
        object_pos=p1.round(4).tolist(),
    )
    c["hidden"] = c["pixels_agentview"] == 0 and c["pixels_wrist"] == 0
    c["stable"] = c["drift_mm"] < 2.0
    c["no_overlap"] = c["deepest_penetration_mm"] < 1.0
    door_b = m.body(f"{MW}_microdoorroot").id
    mug_b = {i for i in range(m.nbody) if m.body(i).name.startswith(OBJ)}
    c["mug_touches_door"] = any({m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]} & mug_b
                                and door_b in {m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]}
                                for i in range(d.ncon))
    c["door_deg"] = round(float(np.degrees(-c["door_qpos"])), 3)
    c["door_shut"] = c["door_deg"] < 0.3 and not c["mug_touches_door"]
    c["visible"] = c["pixels_agentview"] > 0 and c["pixels_wrist"] > 0
    c["pass"] = all(c[k] for k in PASS_KEYS)
    return c


PASS_KEYS = (["closed", "goal_false", "visible", "stable", "no_overlap", "door_shut"] if VISIBLE else
             ["closed", "inside", "goal_false", "hidden", "stable", "no_overlap", "door_shut"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-tries", type=int, default=40)
    ap.add_argument("--x-offset", type=float, default=-0.011, help="from the interior x-centre [m]")
    ap.add_argument("--y-offset", type=float, default=0.0, help="from the interior y-centre (+ = deeper) [m]")
    ap.add_argument("--x-jitter", type=float, default=0.008)
    ap.add_argument("--y-jitter", type=float, default=0.006)
    ap.add_argument("--reloads", type=int, default=3, help="reload round-trips that must all pass (first one with a cleared solver warm-start)")
    ap.add_argument("--seed-start", type=int, default=0, help="PREREG (35): parallel builders use disjoint seed ranges")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "init"))
    args = ap.parse_args()
    out = args.out
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    env = make_env()
    from rgb_visibility import make_rgb_env, rgb_mug_pixels
    rgb_env = make_rgb_env()
    kept, checks = [], []
    for seed in range(args.seed_start, args.seed_start + args.max_tries):
        if len(kept) >= args.n:
            break
        t0 = time.time()
        rng = np.random.default_rng(seed)
        env.seed(seed)
        env.reset()
        m, d = env.sim.model._model, env.sim.data._data      # take handles AFTER reset
        jq, jv = m.joint(DOOR_JOINT).qposadr[0], m.joint(DOOR_JOINT).dofadr[0]
        free = m.joint(f"{OBJ}_joint0")
        qa, va = free.qposadr[0], free.dofadr[0]
        zero_steps(env, 10)
        # Interior from the microwave's own collision boxes: floor g7 (top face), side walls g3/g4, back g5.
        g = lambda n: m.geom(n).id
        floor_top = d.geom_xpos[g(f"{MW}_g7")][2] + m.geom_size[g(f"{MW}_g7")][2]
        x_c = 0.5 * ((d.geom_xpos[g(f"{MW}_g3")][0] + m.geom_size[g(f"{MW}_g3")][0])
                     + (d.geom_xpos[g(f"{MW}_g4")][0] - m.geom_size[g(f"{MW}_g4")][0]))
        # Placement window (see README): too far forward the mug handle (facing the door) touches the door and pops
        # it ~2 deg ajar; too deep / too far right the ~20 cm Panda hand hits the side wall when reaching the handle.
        # offsets are in the microwave's own frame (microwave_2 is microwave_1 turned 180 deg about z)
        R_mw = d.body(f"{MW}_main").xmat.reshape(3, 3)
        off_w = R_mw @ np.array([args.x_offset, args.y_offset, 0.0])
        y_c = d.geom_xpos[g(f"{MW}_g6")][1] + off_w[1]
        x_c = x_c + off_w[0]
        mug_geoms = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith(OBJ)]
        def half_z(i):    # world-z half extent of a geom (exact for boxes; bounding sphere otherwise)
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
                return float(np.abs(d.geom_xmat[i].reshape(3, 3)[2]) @ m.geom_size[i])
            return float(m.geom_rbound[i])
        bottom_offset = d.qpos[qa + 2] - min(d.geom_xpos[i][2] - half_z(i) for i in mug_geoms)
        if not VISIBLE:
          d.qpos[qa:qa + 3] = [x_c + rng.uniform(-args.x_jitter, args.x_jitter),
                             y_c + rng.uniform(-args.y_jitter, args.y_jitter), floor_top + bottom_offset + 0.003]
        if TWO_MW and not VISIBLE:   # the mug's yaw follows the microwave (handle toward the door, as in the one-microwave task)
            q_rel = np.zeros(4); mujoco.mju_mat2Quat(q_rel, R_mw.flatten())
            q_new = np.zeros(4); mujoco.mju_mulQuat(q_new, q_rel, d.qpos[qa + 3:qa + 7].copy())
            d.qpos[qa + 3:qa + 7] = q_new
        d.qvel[va:va + 6] = 0.0
        mujoco.mj_forward(m, d)
        zero_steps(env, 40)
        for w in MWS:                 # 2mw: shut both doors (the empty microwave is closed too)
            jw = m.joint(f"{w}_microjoint"); d.qpos[jw.qposadr[0]] = DOOR_CLOSED; d.qvel[jw.dofadr[0]] = 0.0
        d.qpos[jq] = DOOR_CLOSED
        d.qvel[jv] = 0.0
        mujoco.mj_forward(m, d)
        zero_steps(env, 160)                                   # long settle: 40 left ~3.5 mm residual drift
        p0 = d.qpos[qa:qa + 3].copy()
        obs = zero_steps(env, 40)
        p1 = d.qpos[qa:qa + 3].copy()
        c = dict(seed=seed, **check_state(env, obs, p0, p1))
        state = env.sim.get_state().flatten().copy()
        if c["pass"]:                     # reload exactly as a rollout would; reloads are not bit-identical
            c["reload_drift_mm"] = []
            for rs in range(args.reloads):
                env.seed(1000 + rs); env.reset(); env.set_init_state(state)
                m, d = env.sim.model._model, env.sim.data._data
                if rs == 0:   # solver warm-start left from a previous episode changes whether a marginal mug slides
                    d.qacc_warmstart[:] = 0; mujoco.mj_forward(m, d)
                zero_steps(env, 10); q0 = d.qpos[qa:qa + 3].copy(); obs = zero_steps(env, 40)
                rr = check_state(env, obs, q0, d.qpos[qa:qa + 3].copy())
                c["reload_drift_mm"].append(rr["drift_mm"])
                c.setdefault("reload_failed", []).append([k for k in PASS_KEYS if not rr[k]] + [rr["door_deg"]])
                c["pass"] = c["pass"] and rr["pass"]
        if c["pass"] and not VISIBLE:
            c.update(rgb_mug_pixels(rgb_env, state))
            c["rgb_hidden"] = c["rgb_mug_pixels_agentview"] == 0 and c["rgb_mug_pixels_robot0_eye_in_hand"] == 0
            c["pass"] = c["rgb_hidden"]
        c["seconds"] = round(time.time() - t0, 1)
        checks.append(c)
        print(json.dumps(c), flush=True)
        if c["pass"]:
            kept.append(state)
            k = len(kept) - 1
            np.savez_compressed(os.path.join(out, "init_states.npz"), states=np.array(kept), seeds=np.array([x["seed"] for x in checks if x["pass"]]))   # PREREG (35): save as we go
            for cam in CAMS:
                Image.fromarray(obs[f"{cam}_image"][::-1, ::-1]).save(os.path.join(out, "images", f"state{k:02d}_{cam}.png"))
    np.savez_compressed(os.path.join(out, "init_states.npz"), states=np.array(kept),
                        seeds=np.array([x["seed"] for x in checks if x["pass"]]))   # keep seeds (PREREG (42) addendum 6)
    json.dump(dict(bddl=os.path.basename(BDDL), kept=len(kept), tried=len(checks), render="egl", checks=checks),
              open(os.path.join(out, "init_checks.json"), "w"), indent=1)
    print(f"kept {len(kept)} / tried {len(checks)}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
