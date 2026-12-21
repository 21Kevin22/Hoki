"""PREREG (85) §3, scene G78 (fresh states main/init_states_hidden/<npz>.npz, states78.py --base 956000, drawers only).
Per state, the post-wait frame as task78 (G.reset), front 256 raw[::-1] (the detector input, as render_std.py):
  neg : the pudding in the CLOSED drawer, as built                          -> <det>/SL_G85_<npz>_<i>_neg.png (+ .npz instruction)
  pos : the same state, the pudding's free joint moved onto the table beside the plate (fixed offset from plate_1: +0.12 m in y,
        upright, bottom 2 mm above the plate body's z), sim.forward() only (no physics step), forced render -> ..._pos.png
  restore: the original qpos put back; the forced render must equal neg again (pixel count logged).
  check: the pos front differs from neg in >= 20 pixels (the pudding is seen on the table); logged per state, not filtered here.
One json line per state on stdout. Usage (sim venv): python main/g85_items.py <npz name> <det dir>"""
import json, pathlib, sys

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import probe76 as P
import states78  # noqa: F401  (sets P.BDDL to G78)
import gate78 as G

INSTR = "take the chocolate pudding out and put it on the plate"   # G78.bddl :language
DY, DZ = 0.12, 0.002


def front(o):
    return np.ascontiguousarray(o["agentview_image"][::-1])


def main(npz, det):
    det = pathlib.Path(det); det.mkdir(parents=True, exist_ok=True)
    Z = np.load(HERE / "main" / "init_states_hidden" / f"{npz}.npz")
    env = P.make_env(256); env.seed(7)
    for i, (st, place) in enumerate(zip(Z["states"], Z["place"])):
        assert str(place).startswith("dr_"), place
        G.reset(env, st)
        sim = env.sim; m = sim.model._model; d = sim.data._data
        o1 = env.env._get_observations(force_update=True); neg = front(o1)
        jid = [j for j in range(m.njnt) if m.jnt_type[j] == 0 and m.body(m.jnt_bodyid[j]).name.startswith(P.OBJ)]
        assert len(jid) == 1, jid
        adr = m.jnt_qposadr[jid[0]]; q0 = d.qpos[adr:adr + 7].copy()
        pl = d.xpos[m.body("plate_1_main").id].copy()
        half = float(np.max(np.abs(m.geom_size[[g for g in range(m.ngeom) if m.body(m.body_rootid[m.geom_bodyid[g]]).name.startswith(P.OBJ)]])))
        d.qpos[adr:adr + 3] = [pl[0], pl[1] + DY, pl[2] + DZ + half]; d.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
        sim.forward(); o2 = env.env._get_observations(force_update=True); pos = front(o2)
        d.qpos[adr:adr + 7] = q0; sim.forward(); o3 = env.env._get_observations(force_update=True)
        back = int((np.abs(front(o3).astype(int) - neg.astype(int)).sum(-1) > 0).sum())
        s = f"SL_G85_{npz}_{i:02d}"
        for k, im in (("neg", neg), ("pos", pos)):
            Image.fromarray(im).save(det / f"{s}_{k}.png"); np.savez_compressed(det / f"{s}_{k}.npz", instruction=np.array(INSTR))
        print(json.dumps(dict(stem=s, place=str(place), seed=int(Z["seeds"][i]), changed=int((np.abs(pos.astype(int) - neg.astype(int)).sum(-1) > 0).sum()),
                              restored=back, half=half)), flush=True)
    env.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
