"""PREREG (53) stage 2: TOP-drawer calibration images (scene S2 = no butter_9) for the QWEN "visible?" threshold (separate from the 10 run states).
30 start states (main/hidden_initstates.py builder, cream_cheese_1 in the closed TOP drawer, seeds 993_900 + i), each
rendered closed and with the top drawer joint at -0.05 / -0.10 / -0.16 (cheese moved with it, settled 40 still steps).
Image = the 224x224 agentview pi0.5 sees. Label from agentview element segmentation: >= 20 px visible, 0 px hidden,
1-19 px not used.  -> results/q53calib_top/{png, labels.jsonl}"""
import json, os, sys
import numpy as np, mujoco
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_initstates as h
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools

h.OBJ = "cream_cheese_1"
h.SPEC["C52"] = dict(anchor=("site", "wooden_cabinet_1_top_region"), offset=(0.0, 0.03, 0.0), jitter=0.01)
OUT = os.path.join(h.HERE, "results", "q53calib_top")


def view(obs):
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))


def main():
    os.makedirs(os.path.join(OUT, "png"), exist_ok=True)
    lab = os.path.join(OUT, "labels.jsonl"); assert not os.path.exists(lab)
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(h.HERE, "main", "bddl_cheese53", "S2.bddl"), camera_heights=h.RES,
                             camera_widths=h.RES, camera_segmentations="element", horizon=10 ** 7)
    n = 0
    with open(lab, "w") as fo:
        for i in range(60):
            if n >= 30:
                break
            seed = 993_900 + i
            c, st = h.build("C52", h.SPEC["C52"]["offset"], seed, env)
            if not c["kept"]:
                continue
            n += 1
            m, d = env.sim.model._model, env.sim.data._data
            jm = m.joint("wooden_cabinet_1_top_level").qposadr[0]; qa, va = h.free_adr(m, "cream_cheese_1")
            for q in (0.0, -0.05, -0.10, -0.16):
                env.sim.set_state_from_flattened(st); env.sim.forward()
                s0 = d.site("wooden_cabinet_1_top_region").xpos.copy()
                d.qpos[jm] = q; mujoco.mj_forward(m, d)
                d.qpos[qa:qa + 3] += d.site("wooden_cabinet_1_top_region").xpos - s0; d.qvel[:] = 0; mujoco.mj_forward(m, d)
                for _ in range(40):
                    obs, *_ = env.step(h.DUMMY)
                px = h.obj_pixels(obs, m, "agentview")
                f = f"s{seed}_q{int(-q * 100):02d}.png"
                Image.fromarray(view(obs)).save(os.path.join(OUT, "png", f))
                fo.write(json.dumps(dict(file=f, seed=seed, q=q, q_end=round(float(d.qpos[jm]), 4), px=px,
                                         label=None if 0 < px < 20 else int(px >= 20))) + "\n")
            print(seed, flush=True)


if __name__ == "__main__":
    main()
