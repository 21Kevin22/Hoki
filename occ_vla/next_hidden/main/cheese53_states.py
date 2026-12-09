"""PREREG (53) stage 2 (add. 2: SCENE=S3 OUTNAME=cheese53b_dev): 20 dev start states in scene S2 (no butter, no bowl): cream_cheese_1 in the closed TOP drawer
(10, seeds 993_000 + i) or the closed MIDDLE drawer (10, seeds 993_500 + i); region site + (0, +0.03, 0), xy jitter
+-0.01. Checks as main/hidden_initstates.py + that drawer joint |q| <= 5 mm.
  -> main/init_states_hidden/cheese53_dev.npz  (dev: 20 states, where: 'top'/'middle', seeds)"""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_initstates as h
from libero.libero.envs import OffScreenRenderEnv

h.OBJ = "cream_cheese_1"


def main():
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(h.HERE, "main", "bddl_cheese53", os.environ.get("SCENE", "S2") + ".bddl"), camera_heights=h.RES,
                             camera_widths=h.RES, camera_segmentations="element", horizon=10 ** 7)
    out = os.path.join(h.HERE, "main", "init_states_hidden"); path = os.path.join(out, os.environ.get("OUTNAME", "cheese53_dev") + ".npz")
    assert not os.path.exists(path), "never overwritten"
    kept, where, seeds, log = [], [], [], []
    # (56): SEED_TOP / SEED_MID / N_KEEP / N_TRY override the (53) defaults (training states for demos)
    n_keep, n_try = int(os.environ.get("N_KEEP", 10)), int(os.environ.get("N_TRY", 30))
    levels = (("top", int(os.environ.get("SEED_TOP", 993_000))), ("middle", int(os.environ.get("SEED_MID", 993_500))))
    for lvl, base in [x for x in levels if x[0] in os.environ.get("LEVELS", "top,middle").split(",")]:   # (56): LEVELS=middle
        h.SPEC["C53"] = dict(anchor=("site", f"wooden_cabinet_1_{lvl}_region"), offset=(0.0, 0.03, 0.0), jitter=0.01)
        if os.environ.get("ROT90") == "1":      # add. 3 (SCENE=S3 OUTNAME=cheese53c_dev ROT90=1): box turned 90 deg, x at the drawer centre
            h.SPEC["C53"].update(rot_z=np.pi / 2, x_anchor=("body", f"wooden_cabinet_1_cabinet_{lvl}"), x_offset=0.003)
        n = 0
        for i in range(n_try):
            if n >= n_keep:
                break
            c, st = h.build("C53", h.SPEC["C53"]["offset"], base + i, env)
            m, d = env.sim.model._model, env.sim.data._data
            env.sim.set_state_from_flattened(st); env.sim.forward()
            c["q"] = round(float(d.qpos[m.joint(f"wooden_cabinet_1_{lvl}_level").qposadr[0]]), 4)
            c["kept"] = c["kept"] and abs(c["q"]) <= 0.005; c["where"] = lvl
            log.append(c); print(json.dumps(c), flush=True)
            if c["kept"]:
                kept.append(st); where.append(lvl); seeds.append(base + i); n += 1
    np.savez_compressed(path, dev=np.array(kept), where=np.array(where), seeds=np.array(seeds))
    json.dump(dict(n_kept=len(kept), log=log, sha256=hashlib.sha256(open(path, "rb").read()).hexdigest()),
              open(path.replace(".npz", ".json"), "w"), indent=1)
    print("kept", len(kept), flush=True)


if __name__ == "__main__":
    main()
