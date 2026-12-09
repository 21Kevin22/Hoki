"""PREREG (52): dev start states with cream_cheese_1 inside the CLOSED middle drawer (scene main/bddl_cheese52/S.bddl,
= (51) P scene without the bowl). Same builder and checks as main/hidden_initstates.py (hidden in seg + RGB in both
cameras, still 100 steps <= 1 mm, no contact deeper than 1 mm) + the middle drawer joint still closed (|q| <= 5 mm).
Anchor wooden_cabinet_1_middle_region + (0, +0.03, 0), xy jitter +-0.01. Seeds 990_000 + i. Keeps the first 10 -> dev.
  MUJOCO_GL=egl python main/cheese52_initstates.py   -> main/init_states_hidden/cheese52_dev.npz (+ .json, t0 images)"""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_initstates as h
from libero.libero.envs import OffScreenRenderEnv

h.OBJ = "cream_cheese_1"
h.SPEC["C52"] = dict(anchor=("site", "wooden_cabinet_1_middle_region"), offset=(0.0, 0.03, 0.0), jitter=0.01)
N, SEED0 = 10, 990_000


def main():
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(h.HERE, "main", "bddl_cheese52", "S.bddl"), camera_heights=h.RES,
                             camera_widths=h.RES, camera_segmentations="element", horizon=10 ** 7)
    out = os.path.join(h.HERE, "main", "init_states_hidden"); os.makedirs(os.path.join(out, "t0"), exist_ok=True)
    kept, log = [], []
    for i in range(3 * N):
        if len(kept) >= N:
            break
        seed = SEED0 + i
        c, st = h.build("C52", h.SPEC["C52"]["offset"], seed, env, save_img=os.path.join(out, "t0", f"C52_seed{seed}"))
        m, d = env.sim.model._model, env.sim.data._data
        env.sim.set_state_from_flattened(st); env.sim.forward()
        c["mid_q"] = round(float(d.qpos[m.joint("wooden_cabinet_1_middle_level").qposadr[0]]), 4)
        c["closed"] = abs(c["mid_q"]) <= 0.005
        c["kept"] = c["kept"] and c["closed"]
        log.append(c); print(json.dumps(c), flush=True)
        if c["kept"]:
            kept.append(st)
    path = os.path.join(out, "cheese52_dev.npz")
    assert not os.path.exists(path), "never overwritten"
    np.savez_compressed(path, dev=np.array(kept), seeds=np.array([c["seed"] for c in log if c["kept"]]))
    json.dump(dict(task="C52", spec=h.SPEC["C52"], n_kept=len(kept), n_tried=len(log),
                   sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(), log=log),
              open(path.replace(".npz", ".json"), "w"), indent=1)
    print("kept", len(kept), "/", len(log), flush=True)


if __name__ == "__main__":
    main()
