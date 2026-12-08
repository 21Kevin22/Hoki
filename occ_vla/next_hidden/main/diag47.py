"""(47) failure-cause study (exploratory, no prereg; existing records only, no policy, CPU).
Replays each recorded episode's actions from the same dev state and logs: drawer joints (top/middle/bottom),
bowl position relative to the top/middle drawer interiors, gripper-held flag (from the record), eef deviation vs record.
python main/diag47.py --cond M2 --eps 0-9   -> main/runs/drawer47_<cond>/diag_<cond>_devXX.json + one-line summary
"""
import argparse, json, os, pathlib, sys
import numpy as np
import torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
from libero.libero.envs import OffScreenRenderEnv

CONDS = {"M1": ("H5", "bddl_drawer47/M.bddl"), "M2": ("H1", "bddl_drawer47/M.bddl"), "M3": ("H5", "bddl_hidden/H1.bddl")}
DUMMY = [0.0] * 6 + [-1.0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cond", required=True); ap.add_argument("--eps", default="0-9")
    a = ap.parse_args()
    hname, bddl = CONDS[a.cond]
    states = np.load(HERE / "main" / "init_states_hidden" / "drawer47_dev.npz")[hname]
    env = OffScreenRenderEnv(bddl_file_name=str(HERE / "main" / bddl), camera_heights=64, camera_widths=64, horizon=10 ** 6)
    env.seed(7); env.reset()
    lo, hi = map(int, a.eps.split("-"))
    for ep in range(lo, hi + 1):
        rec = np.load(HERE / "main" / "runs" / f"drawer47_{a.cond}" / f"{a.cond}_dev{ep:02d}.npz")
        env.reset(); obs = env.set_init_state(states[ep])
        m, d = env.sim.model._model, env.sim.data._data
        jn = {lv: m.joint(f"wooden_cabinet_1_{lv}_level").id for lv in ("top", "middle", "bottom")}
        jadr = {lv: m.jnt_qposadr[j] for lv, j in jn.items()}
        site = {lv: m.site(f"wooden_cabinet_1_{lv}_region").id for lv in ("top", "middle")}
        bowl = m.body("akita_black_bowl_1_main").id
        for _ in range(10):
            obs, *_ = env.step(DUMMY)
        rows, dev = [], []
        for k in range(len(rec["a"])):
            dev.append(float(np.linalg.norm(obs["robot0_eef_pos"] - rec["eef"][k])))
            obs, _, done, _ = env.step(list(rec["a"][k]))
            if k % 10 == 9 or k == len(rec["a"]) - 1:
                bp = d.xpos[bowl].copy()
                rows.append(dict(k=k, q={lv: round(float(d.qpos[ad]), 4) for lv, ad in jadr.items()},
                                 bowl=bp.round(3).tolist(),
                                 bowl_minus_site={lv: (bp - d.site_xpos[s]).round(3).tolist() for lv, s in site.items()},
                                 eef=obs["robot0_eef_pos"].round(3).tolist(), done=bool(done)))
        q0 = rows[0]["q"]
        summ = dict(cond=a.cond, ep=ep, eef_dev_max=round(max(dev), 4), eef_dev_at50=round(dev[50], 4),
                    q_init=q0, q_min={lv: min(r["q"][lv] for r in rows) for lv in q0}, q_max={lv: max(r["q"][lv] for r in rows) for lv in q0},
                    q_end=rows[-1]["q"], bowl_end=rows[-1]["bowl"], bowl_minus_site_end=rows[-1]["bowl_minus_site"], done_any=any(r["done"] for r in rows))
        json.dump(dict(summary=summ, rows=rows), open(HERE / "main" / "runs" / f"drawer47_{a.cond}" / f"diag_{a.cond}_dev{ep:02d}.json", "w"), indent=1)
        print(json.dumps(summ), flush=True)
    env.close()


if __name__ == "__main__":
    main()
