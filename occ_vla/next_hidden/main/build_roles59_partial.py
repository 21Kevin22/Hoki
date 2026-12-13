"""PREREG (59) 追記 7: the two one-privilege records for the 96 dev states (no policy, no simulator; numpy only).

  gtrole_depthobs : roles (target / destination masks) from ground truth = the RGT record; obstacles made at run time from
                    the step-20 depth (追記 4 §2, cqbgr.depth_obstacle_masks), flag obstacles_from_depth.
  intent_gtobs    : roles from pi0.5's own grasp intent (追記 4 §1, the D1 masks made from the C0LOG chunks of the same
                    state, results/k59/intent_c0log/d1i_masks.npz; the grasp numbers come from d1i_points.json and each
                    mask is chosen as in d1i_59.score); obstacles = every
                    ground-truth object mask of the RGT record (obstacles + targets + destinations) except objects with
                    >= half of their pixels on the chosen role masks, minus the role-mask pixels; prefiltered.
                    A role with no mask -> status "no_intent" (§5 (a): the layer is off for the whole episode).
                    Masks of one role with IoU > 0.5 to an earlier mask of the same role (a repeated grasp of the same
                    thing) are dropped. DEVIATION from d1i_59.score, where such a pair makes the state undetermined
                    (§5 (c)); it changes the masks of 5 long states (PREREG (59) 追記 7).

Usage: python main/build_roles59_partial.py
"""
import glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from roles59_io import load_record, save_record  # noqa: E402

RGT = os.path.join(HERE, "roles59/dev16_rule7_rgt")
MASKS = os.path.join(HERE, "../results/k59/intent_c0log/d1i_masks.npz")
POINTS = os.path.join(HERE, "../results/k59/intent_c0log/d1i_points.json")
OUT = {k: os.path.join(HERE, "roles59", "dev16_rule7_" + k) for k in ("gtrole_depthobs", "intent_gtobs")}
CAP = 0.25                                     # = d1i_59.CAP


def iou(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else 0.0


def main():
    M = np.load(MASKS)
    J = json.load(open(POINTS))
    nmax = max(int(k.split("|")[2]) for k in M.files if k.count("|") == 3)
    assert all(int(k.split("|")[2]) < len(J[k.split("|")[0]][k.split("|")[1]]) for k in M.files if k.count("|") == 3), nmax
    for d in OUT.values():
        os.makedirs(d, exist_ok=True)
    summary = {}
    for f in sorted(glob.glob(RGT + "/*.npz")):
        stem = os.path.basename(f)[:-4]
        rec = load_record(f)
        z = np.load(f)
        meta = {k: z[k] for k in z.files if k.endswith("md5")}
        shape = tuple(int(x) for x in z["shape"])
        assert rec["status"] == "ok" and rec["prefiltered"], stem
        # gtrole_depthobs
        save_record(os.path.join(OUT["gtrole_depthobs"], stem + ".npz"), "ok", shape, targets=rec["targets"],
                    dests=rec["dests"], obstacles_from_depth=True, built_from=f"rgt:{stem}", **meta)
        # intent_gtobs
        roles = {}
        for k in ("tgt", "dst"):
            ms = []
            for n in range(len(J[stem][k])):
                if k == "tgt":
                    key = f"{stem}|tgt|{n}|single"
                    m = M[key] if key in M.files else None
                else:
                    c = [M[f"{stem}|dst|{n}|{i}"] for i in range(3) if f"{stem}|dst|{n}|{i}" in M.files]
                    c = [x for x in c if x.sum() <= CAP * x.size]
                    m = max(c, key=lambda x: x.sum()) if c else None
                if m is None or not m.any():
                    continue
                if any(iou(m, x) > 0.5 for x in ms):
                    continue
                ms.append(np.asarray(m, bool))
            roles[k] = ms
        status = "ok" if roles["tgt"] and roles["dst"] else "no_intent"
        union = np.zeros(shape, bool)
        for m in roles["tgt"] + roles["dst"]:
            union |= m
        objs = rec["obstacles"] + rec["targets"] + rec["dests"]
        obs, taken = [], 0
        for o in objs:
            if o.sum() and (o & union).sum() >= 0.5 * o.sum():
                taken += 1
                continue
            r = o & ~union
            if r.any():
                obs.append(r)
        save_record(os.path.join(OUT["intent_gtobs"], stem + ".npz"), status, shape, targets=roles["tgt"],
                    dests=roles["dst"], obstacles=obs, prefiltered=True, built_from=f"intent+rgt:{stem}", **meta)
        summary[stem] = dict(status=status, n_tgt=len(roles["tgt"]), n_dst=len(roles["dst"]), n_obs=len(obs),
                             n_gt_objects=len(objs), n_gt_taken_by_roles=taken)
    json.dump(summary, open(os.path.join(OUT["intent_gtobs"], "_summary.json"), "w"), indent=1)
    s = list(summary.values())
    print("states", len(s), "intent ok", sum(x["status"] == "ok" for x in s),
          "no_intent", sum(x["status"] != "ok" for x in s))


if __name__ == "__main__":
    main()
