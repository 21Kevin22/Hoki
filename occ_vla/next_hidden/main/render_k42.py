"""PREREG (42) addendum 6: render the offline knowledge-test images (Hinton CPU, osmesa). No policy, no Qwen.

For each saved two-microwave state (built by scripts/build_init_states.py with OCC_SCENE=2mw) it renders, at RES px,
agentview + wrist RGB and agentview element segmentation, for these variants (doors are set by qpos + mj_forward only,
no physics steps, so the mug does not move):
  closed     : both doors shut (as saved)                       -> N0 (hidden states) / C2 (visible states) / pointing
  open_empty : the EMPTY microwave's door open (hidden states)  -> C1 (answer = the closed one) and presence "absent"
  open_mug   : the microwave WITH the mug open (hidden states)  -> presence "present"
Ground truth goes into meta.json (never shown to the methods). Images are flipped [::-1, ::-1] like the policy input.
Handle mask: agentview pixels whose geom is a capsule of <mw>_microdoorroot (the metal bar + its two posts).

Usage: OCC_SCENE=2mw python main/render_k42.py --states <dir>/init_states.npz --label upper|lower|visible --out <dir>
"""
import argparse, json, os, sys
import numpy as np
import mujoco
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
os.environ.setdefault("OCC_SCENE", "2mw")
import build_init_states as B   # noqa: E402  (BDDL, OpaqueGlassEnv, CAMS, OBJ)

MWS = {"lower": "microwave_1", "upper": "microwave_2"}
DOOR_OPEN = -1.6   # rad (~92 deg); joint range [-2.094, 0]


def handle_geoms(m, mw):
    root = m.body(f"{mw}_microdoorroot").id
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == root and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--label", required=True, choices=["upper", "lower", "visible"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--extras-only", action="store_true",
                    help="PREREG (42) addendum 7: closed variant only; write <tag>_extras.npz (microwave body masks, agentview "
                         "metric depth, camera intrinsic/extrinsic) and nothing else (PNGs, handles, meta untouched)")
    a = ap.parse_args()
    z = np.load(a.states)
    states = z["states"]
    seeds = z["seeds"] if "seeds" in z.files else np.full(len(states), -1)
    os.makedirs(a.out, exist_ok=True)
    env = B.OpaqueGlassEnv(bddl_file_name=B.BDDL, camera_heights=a.res, camera_widths=a.res,
                           camera_segmentations="element", camera_names=B.CAMS, camera_depths=a.extras_only)
    meta = []
    for k, st in enumerate(states):
        env.seed(0); env.reset(); env.set_init_state(st)
        m, d = env.sim.model._model, env.sim.data._data
        hg = {lab: handle_geoms(m, mw) for lab, mw in MWS.items()}
        if a.label == "visible" or a.extras_only:
            variants = {"closed": {}}
        else:
            other = "lower" if a.label == "upper" else "upper"
            variants = {"closed": {}, "open_empty": {MWS[other]: DOOR_OPEN}, "open_mug": {MWS[a.label]: DOOR_OPEN}}
        q_saved = d.qpos.copy()
        for var, doors in variants.items():
            d.qpos[:] = q_saved
            for mw, q in doors.items():
                d.qpos[m.joint(f"{mw}_microjoint").qposadr[0]] = q
            d.qvel[:] = 0
            mujoco.mj_forward(m, d)
            obs = env.env._get_observations(force_update=True)
            tag = f"{a.label}_{k:03d}_{var}"
            if a.extras_only:
                from robosuite.utils import camera_utils as CU
                seg = obs["agentview_segmentation_element"][::-1, ::-1, 0]
                mwm = {f"mw_{lab}": np.isin(seg, [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(mw)])
                       for lab, mw in MWS.items()}
                depth = CU.get_real_depth_map(env.sim, obs["agentview_depth"])[..., 0]
                np.savez_compressed(os.path.join(a.out, f"{tag}_extras.npz"), **mwm,
                                    depth_raw=depth,                     # NOT flipped: robosuite's own array orientation
                                    K=CU.get_camera_intrinsic_matrix(env.sim, "agentview", a.res, a.res),
                                    cam2world=CU.get_camera_extrinsic_matrix(env.sim, "agentview"),
                                    world2pix=CU.get_camera_transform_matrix(env.sim, "agentview", a.res, a.res),
                                    # mean of the handle capsules' centres, rows = upper, lower (only for checking the
                                    # pixel<->world mapping; never given to a method)
                                    bar_world=np.array([d.geom_xpos[hg[lab]].mean(0) for lab in ["upper", "lower"]]))
                print(tag, "extras", flush=True)
                continue
            for cam in B.CAMS:
                Image.fromarray(obs[f"{cam}_image"][::-1, ::-1]).save(os.path.join(a.out, f"{tag}_{cam}.png"))
            seg = obs["agentview_segmentation_element"][::-1, ::-1, 0]
            masks = {lab: np.isin(seg, g) for lab, g in hg.items()}
            np.savez_compressed(os.path.join(a.out, f"{tag}_handles.npz"), **masks)
            mug_px = int(np.isin(seg, [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(B.OBJ)]).sum())
            if a.label == "visible":
                where = "none"
            elif var == "open_empty":
                where = a.label                  # mug is in the closed one
            else:
                where = a.label
            meta.append(dict(tag=tag, seed=int(seeds[k]), state=k, variant=var, mug_in=a.label if a.label != "visible" else "none",
                             answer_where=where,
                             open=[lab for lab, mw in MWS.items() if mw in doors],
                             mug_visible_in_open=(var == "open_mug"),
                             handle_px={lab: int(v.sum()) for lab, v in masks.items()}, mug_px_agentview=mug_px))
            print(json.dumps(meta[-1]), flush=True)
    if not a.extras_only:
        json.dump(meta, open(os.path.join(a.out, f"meta_{a.label}.json"), "w"), indent=1)
    env.close()


if __name__ == "__main__":
    main()
