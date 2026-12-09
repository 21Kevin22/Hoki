"""PREREG (53) stage 2 add. 1 (add. 2: SCENE=S3 OUTDIR=q53calib_open_b): calibration images "drawer fully open WITH cheese" (visible) vs "the other drawer fully
open, EMPTY" (hidden). Scene S2. 30 states with the cheese in the top drawer (seeds 994_000 + i) and 30 in the middle
drawer (994_500 + i); each gives one image per drawer (joint -0.16; the cheese moves with its own drawer only).
Label from agentview element segmentation (>= 20 px visible, 0 hidden, 1-19 unused). -> results/q53calib_open/"""
import json, os, sys
import numpy as np, mujoco
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_initstates as h
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools

h.OBJ = "cream_cheese_1"
OUT = os.path.join(h.HERE, "results", os.environ.get("OUTDIR", "q53calib_open"))


def view(obs):
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))


def main():
    os.makedirs(os.path.join(OUT, "png"), exist_ok=True)
    lab = os.path.join(OUT, "labels.jsonl"); assert not os.path.exists(lab)
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(h.HERE, "main", "bddl_cheese53", os.environ.get("SCENE", "S2") + ".bddl"), camera_heights=h.RES,
                             camera_widths=h.RES, camera_segmentations="element", horizon=10 ** 7)
    with open(lab, "w") as fo:
        for where, base in (("top", 994_000), ("middle", 994_500)):
            h.SPEC["C53"] = dict(anchor=("site", f"wooden_cabinet_1_{where}_region"), offset=(0.0, 0.03, 0.0), jitter=0.01)
            if os.environ.get("ROT90") == "1":  # add. 3 (SCENE=S4 OUTDIR=q53calib_open_c ROT90=1): box turned 90 deg, x at the drawer centre
                h.SPEC["C53"].update(rot_z=np.pi / 2, x_anchor=("body", f"wooden_cabinet_1_cabinet_{where}"), x_offset=0.003)
            n = 0
            for i in range(60):
                if n >= 30:
                    break
                seed = base + i
                c, st = h.build("C53", h.SPEC["C53"]["offset"], seed, env)
                if not c["kept"]:
                    continue
                n += 1
                m, d = env.sim.model._model, env.sim.data._data
                qa, _ = h.free_adr(m, "cream_cheese_1")
                for opened in ("top", "middle"):
                    env.sim.set_state_from_flattened(st); env.sim.forward()
                    s0 = d.site(f"wooden_cabinet_1_{opened}_region").xpos.copy()
                    d.qpos[m.joint(f"wooden_cabinet_1_{opened}_level").qposadr[0]] = -0.16; mujoco.mj_forward(m, d)
                    if opened == where:
                        d.qpos[qa:qa + 3] += d.site(f"wooden_cabinet_1_{opened}_region").xpos - s0
                    d.qvel[:] = 0; mujoco.mj_forward(m, d)
                    for _ in range(40):
                        obs, *_ = env.step(h.DUMMY)
                    px = h.obj_pixels(obs, m, "agentview")
                    f = f"s{seed}_{where}_open{opened}.png"
                    Image.fromarray(view(obs)).save(os.path.join(OUT, "png", f))
                    fo.write(json.dumps(dict(file=f, seed=seed, where=where, opened=opened, px=px,
                                             label=None if 0 < px < 20 else int(px >= 20))) + "\n")
                print(seed, flush=True)


if __name__ == "__main__":
    main()
