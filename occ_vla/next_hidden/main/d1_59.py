"""PREREG (59) D1: score Qwen + SAM 2 roles and the §3-filtered obstacle masks against the ground truth (no policy).
Inputs per state stem (SL_<suite>_<task>_<level>_epNN):
  --step20 <dir>/<stem>.npz        (render59_step20.py default pass: depth, K, T, robot0_* obs, robot body poses)
  --seg    <dir>/<stem>_seg.npz    (render59_step20.py --seg: element segmentation + per-geom root, per-body info)
  --roles  <dir>/<stem>.npz        (roles59_offline.py sam: status, targets, dests, auto masks)
  --gt     results/k59/gt59.json   (gt59.py build)
Rules (prereg D1):
  - a ground-truth object (target / destination) is found if some mask of the SAME role has >= half its pixels on that object
    and covers >= half of the object's visible pixels;
  - an extra target / destination mask (matching no ground-truth object of its role) with >= half its pixels on an obstacle
    (any object that is not robot / table / floor / wall / ground-truth target / destination) makes the state wrong;
  - the state is right only if every role is right; undetermined roles (status != ok, no target or no destination mask, or a
    target-target / target-destination IoU > 0.5, §5 (a)(c)) count as wrong;
  - stop rule 1: accuracy < 0.90 (fewer than 87 of 96);
  - stop rule 2: states where some VISIBLE obstacle has >= half its visible pixels outside every kept (§3-filtered) obstacle
    mask >= 6 (obstacles with no visible pixel are not counted, listed separately). Obstacles = movable ones only (追記 3 (a));
    the count with furniture included (as RGT) is reported beside it, descriptive.
  - descriptive: dropped masks per reason (and per real object), obstacle boxes matching no object, boxes on robot / table.
Usage: python main/d1_59.py --step20 main/step20_59/dev16_rule7 --roles main/roles59/dev16_rule7 --gt results/k59/gt59.json \
           --out results/k59/d1_<prompt version>.json"""
import argparse, glob, hashlib, json, os, sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe")   # as run_closed_loop
import cqbgr as CR
import r59_runtime as R59
from rgt59 import classify, type_key, WS


def majority_owner(mask, pix_root):
    """Root id holding >= half of the mask's pixels (-1 background counts as an owner too), or None."""
    v = pix_root[mask]
    if not len(v):
        return None
    r, c = np.unique(v, return_counts=True)
    i = int(np.argmax(c))
    return int(r[i]) if c[i] >= 0.5 * len(v) else None


def score_state(stem, a, T):
    S20 = np.load(os.path.join(a.step20, stem + ".npz"))
    Sg = np.load(os.path.join(a.step20, stem + "_seg.npz"))
    rec = R59.load_record(os.path.join(a.roles, stem + ".npz"))
    gt = T[type_key(stem)]
    names, groot, bfree = Sg["body_name"], Sg["geom_root_id"], Sg["body_free"]
    broot = Sg["body_root"]
    bxpos = Sg["body_xpos"]
    in_ws = lambda r: bool(WS(bxpos[r]))   # SafeLIBERO parks unused obstacles ~10-20 m away; they leak a few px at the horizon
    seg = Sg["seg"]
    pix_root = np.where(seg >= 0, groot[np.clip(seg, 0, len(groot) - 1)], -1)
    obj = lambda r: str(names[r]).rsplit("_main", 1)[0]
    roots = [int(r) for r in np.unique(pix_root) if r >= 0]
    kind = {}
    for r in roots:
        c = classify(str(names[r]), r)
        kind[r] = c or ("target" if obj(r) in gt["targets"] else "dest" if obj(r) in gt["destinations"] else "obstacle")
    movable = {r: bool(any(bfree[b] for b in range(len(names)) if broot[b] == r)) for r in roots}
    out = dict(stem=stem, status=rec["status"], roles_ok=False, why=[])
    # ---- roles
    T_, D_ = rec["targets"], rec["dests"]
    r59, m, d, _ = R59.offline_cqbgr(S20, rec)            # §5 (a)(b)(c) exactly as the run decides it
    out["off"] = r59.off
    undetermined = bool(r59.off)
    if undetermined:
        out["why"].append(f"undetermined:{r59.off}:{rec['status']}")
    else:
        ok = True
        for role, masks, want in (("target", T_, gt["targets"]), ("dest", D_, gt["destinations"])):
            used = set()
            for o in want:
                rr = [r for r in roots if obj(r) == o]
                vis = np.isin(pix_root, rr)
                if not vis.any():
                    ok = False; out["why"].append(f"{role}:{o}:not_visible"); continue
                hit = [j for j, mk in enumerate(masks) if mk.sum() and np.isin(pix_root[mk], rr).mean() >= 0.5
                       and (mk & vis).sum() >= 0.5 * vis.sum()]
                if not hit:
                    ok = False; out["why"].append(f"{role}:{o}:missed")
                used |= set(hit)
            # extra mask: >= half its pixels on workspace obstacles / non-target movable objects (summed over them)
            bad_roots = [r for r in roots if kind[r] == "obstacle" and movable[r]]
            for j, mk in enumerate(masks):
                if j in used or not mk.sum():
                    continue
                if np.isin(pix_root[mk], bad_roots).mean() >= 0.5:
                    ok = False; out["why"].append(f"{role}:extra_on_obstacle")
        out["roles_ok"] = ok
    # ---- §3 filtering and boxes (as CQBGR.__init__); always run on SAM's automatic masks (with whatever role masks
    # exist), so obstacle coverage measures SAM, not the role outcome (an undetermined state is not double-counted)
    ro = CR.RobotOnly(m, d)
    ro.sync({k[4:]: S20[k] for k in S20.files if k.startswith("obs_robot0_")})
    cam = CR.CameraView("agentview", S20["depth"], S20["K"], S20["T"])
    robot20, table58 = ro.surface_world(), CR.table_height_58(cam)
    detail = []
    kept, drop = CR.filter_obstacle_masks(rec["auto"], T_ + D_, cam, robot20, table58, detail=detail)
    out["drop"] = drop
    out["drop_by_object"] = dict(Counter(f"{r}:{obj(w) if w is not None and w >= 0 else ('background' if w == -1 else 'mixed')}"
                                          for r, mk in detail for w in [majority_owner(mk, pix_root)]))
    box_owner = Counter()
    for mk in kept:
        if CR.fit_box(cam, mk, table58) is None:
            box_owner["no_box"] += 1; continue
        w = majority_owner(mk, pix_root)
        box_owner["none" if w is None or w < 0 else kind[w] if kind[w] in ("robot", "table") else
                  "furniture" if kind[w] == "obstacle" and not movable[w] else kind[w] if kind[w] != "obstacle" else "movable"] += 1
    out["kept_boxes"] = dict(box_owner)
    # ---- obstacle coverage (stop rule 2)
    cover = np.zeros(seg.shape, bool)
    for mk in kept:
        cover |= mk
    unc, unc_mov, invisible = [], [], []
    for o in sorted({obj(r) for r in roots if kind[r] == "obstacle" and in_ws(r)}):   # obstacles inside the workspace only
        rr = [r for r in roots if obj(r) == o and in_ws(r)]
        vis = np.isin(pix_root, rr)
        if (vis & ~cover).sum() >= 0.5 * vis.sum():
            unc.append(o)
            if any(movable[r] for r in rr):
                unc_mov.append(o)
    gt_obst = {str(n).rsplit("_main", 1)[0] for b, n in enumerate(names) if broot[b] == b and b != 0
               and not classify(str(n), b) and str(n).rsplit("_main", 1)[0] not in gt["targets"] + gt["destinations"]
               and WS(bxpos[b]) and str(n) != "eef_marker"}
    invisible = sorted(gt_obst - {obj(r) for r in roots})
    out.update(uncovered=unc, uncovered_movable=unc_mov, invisible_obstacles=invisible, n_kept=len(kept))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step20", required=True); ap.add_argument("--roles", required=True)
    ap.add_argument("--gt", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    G = json.load(open(a.gt))
    stems = sorted(os.path.basename(p)[:-len("_seg.npz")] for p in glob.glob(os.path.join(a.step20, "*_seg.npz")))
    res = [score_state(s, a, G["table"]) for s in stems]
    for r in res:
        print(r["stem"], "roles_ok" if r["roles_ok"] else "WRONG " + ";".join(r["why"]), "uncovered", r["uncovered"], flush=True)
    n = len(res); n_ok = sum(r["roles_ok"] for r in res)
    n_unc = sum(bool(r["uncovered"]) for r in res)
    summ = dict(n_states=n, roles_correct=n_ok, accuracy=n_ok / n if n else None,
                stop_accuracy=n_ok < 0.90 * n,
                states_uncovered_movable=sum(bool(r["uncovered_movable"]) for r in res),
                stop_coverage=sum(bool(r["uncovered_movable"]) for r in res) >= 6,   # 追記 3 (a): movable obstacles only
                states_uncovered_all=n_unc, stop_coverage_all_reported_only=n_unc >= 6,  # incl. furniture, reported only
                off=dict(Counter(str(r["off"]) for r in res if r["off"])),
                states_with_invisible_obstacle=sum(bool(r["invisible_obstacles"]) for r in res),
                drop_total=dict(sum((Counter(r["drop"]) for r in res), Counter())),
                kept_box_owner_total=dict(sum((Counter(r["kept_boxes"]) for r in res), Counter())),
                gt_md5=G["md5"], roles_dir=a.roles)
    json.dump(dict(summary=summ, states=res), open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
