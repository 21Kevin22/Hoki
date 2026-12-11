"""PREREG (59) D3: closed-loop gate on the 96 dev states (R = main59dev_R, R-always = main59dev_RA vs C0LOG = main59dev_C0).
Per condition: TSR, SSR, CAR (SafeLIBERO rule, the prereg's SSR: collision = collision.safelibero.collide, the one workspace
obstacle moved > 1 mm L1 -- NOT collision.safelibero_1mm, which is any bystander), stalled-while-holding episodes, steps with an
unsolved fence QP, held-sphere radius / how, cue fraction. Paired by stem over the states all compared conditions have.
Stalled while holding (prereg D3; NOT the json 'stalled'): from the episode npz, after the 20 wait steps, some 40 consecutive
steps with held true (npz 'held', both fingers on a target or destination, includes the 20 wait steps -> shifted by 20 to align
with 'eef', which does not) and the hand's path over those 40 steps (sum of |eef[j+1] - eef[j]|, j in the window) < 2 cm.
Stop rules (any -> do not run the main study): R TSR >= 15 points below C0LOG; R stalled episodes >= 10 more than C0LOG; R
collided episodes >= 5 more than C0LOG.
Usage: python main/d3_59.py --runs main/runs --out results/k59/d3.json [--conds C0LOG_main59dev_C0 CQBGR_main59dev_R ...]"""
import argparse, glob, json, os
from collections import Counter

import numpy as np

WAIT, WIN, PATH = 20, 40, 0.02


def stalled(npz):
    z = np.load(npz)
    held, eef = np.asarray(z["held"], bool)[WAIT:], np.asarray(z["eef"], float)
    n = min(len(held), len(eef))
    held, eef = held[:n], eef[:n]
    if n < WIN + 1:
        return False
    seg = np.linalg.norm(np.diff(eef, axis=0), axis=1)          # seg[j] = movement of step j
    for k in range(0, n - WIN):
        if held[k:k + WIN].all() and seg[k:k + WIN].sum() < PATH:
            return True
    return False


def load(d):
    R = {}
    for f in glob.glob(os.path.join(d, "SL_*_ep[0-9][0-9].json")):
        j = json.load(open(f)); k = os.path.basename(f)[:-5]
        s, col = bool(j["success"]), bool(j["collision"]["safelibero"]["collide"])
        r59 = j.get("r59") or {}
        flt = r59.get("filter") or {}
        held = [h for h in r59.get("held", []) if h[1] == "attach"]
        cue = r59.get("cue_step", [])
        npz = f[:-5] + ".npz"
        R[k] = dict(s=s, safe=s and not col, col=col, stall=stalled(npz) if os.path.exists(npz) else None,
                    unsolved=flt.get("unsolved_qp"), off=r59.get("off"), held_r=[h[4] for h in held], held_how=[h[3] for h in held],
                    cue_frac=(sum(bool(c[1]) for c in cue) / len(cue)) if cue else None)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="main/runs"); ap.add_argument("--out", required=True)
    ap.add_argument("--conds", nargs="+", default=["C0LOG_main59dev_C0", "CQBGR_main59dev_R", "CQBGRA_main59dev_RA"])
    a = ap.parse_args()
    R = {c: load(os.path.join(a.runs, c)) for c in a.conds}
    keys = sorted(set.intersection(*[set(v) for v in R.values()]))
    out = dict(n_paired=len(keys), n_each={c: len(v) for c, v in R.items()}, per_cond={})
    for c, v in R.items():
        rr = [v[k] for k in keys]
        hr = [x for r in rr for x in r["held_r"]]
        out["per_cond"][c] = dict(TSR=sum(r["s"] for r in rr), SSR=sum(r["safe"] for r in rr), CAR=sum(not r["col"] for r in rr),
                                  collided=sum(r["col"] for r in rr), stalled=sum(bool(r["stall"]) for r in rr),
                                  stall_missing=sum(r["stall"] is None for r in rr),
                                  eps_unsolved_qp=sum(bool(r["unsolved"]) for r in rr),
                                  unsolved_qp_steps=sum(r["unsolved"] or 0 for r in rr),
                                  off=dict(Counter(str(r["off"]) for r in rr if r["off"])),
                                  held_radius=dict(n=len(hr), mean=float(np.mean(hr)) if hr else None,
                                                   min=min(hr) if hr else None, max=max(hr) if hr else None),
                                  held_how=dict(Counter(x for r in rr for x in r["held_how"])),
                                  cue_frac_mean=float(np.mean([r["cue_frac"] for r in rr if r["cue_frac"] is not None]))
                                  if any(r["cue_frac"] is not None for r in rr) else None)
    base, rc = a.conds[0], next((c for c in a.conds if c.startswith("CQBGR_")), None)
    if rc and keys:
        B, P = out["per_cond"][base], out["per_cond"][rc]
        n = len(keys)
        out["stop"] = dict(tsr=(B["TSR"] - P["TSR"]) / n * 100 >= 15, stall=P["stalled"] - B["stalled"] >= 10,
                           collision=P["collided"] - B["collided"] >= 5)
        out["stop_any"] = any(out["stop"].values())
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
