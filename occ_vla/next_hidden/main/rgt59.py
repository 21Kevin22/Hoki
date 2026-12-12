"""PREREG (59) RGT records (privileged reference): roles from the ground-truth table (gt59.py), masks from the pre-rendered
step-20 front element segmentation (render59_step20.py --seg). Never run inside the episode (the env is built as in the other
conditions). Writes <out>/<stem>.npz in the roles59_io format with prefiltered=True (CQBGR then skips the §3 filtering and
applies only the §4 box rule).
  pixel -> geom id -> geom_bodyid -> body_rootid (stored per geom as geom_root_id); object name = root name minus '_main'.
  excluded: robot (root/body name starts robot0 / gripper0 / mount0, as CollisionRecorder.is_robot), table / floor / wall
  (root name contains 'table' / 'floor' / 'wall', or root id 0 = world, as CollisionRecorder.is_table + walls under world),
  background (-1), the ground-truth targets and destinations. Every other root = one obstacle mask (furniture included).
  The excluded list is written per type (--report); a rule-matched body with a free joint, or (non-world) inside the workspace
  (|x| < 0.5, |y| < 0.5, z < 1.6), is flagged -> STOP and ask Kevin (prereg 条件 / RGT). The table (name has 'table') is
  not flagged for being inside the workspace (Kevin 2026-12-11, (59) 追記 2); a free joint still flags it.
Usage: python main/rgt59.py --step20 main/step20_59/dev16 --gt results/k59/gt59.json --out main/roles59/dev16_rgt \
           --report results/k59/rgt59_dev16_excluded.json"""
import argparse, glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roles59_io import save_record

WS = lambda p: abs(p[0]) < 0.5 and abs(p[1]) < 0.5 and p[2] < 1.6


def type_key(stem):            # SL_spatial_0_I_ep03 -> safelibero_spatial:0:I
    _, suite, t, l, _ep = os.path.basename(stem).split("_")
    return f"safelibero_{suite}:{t}:{l}"


def classify(name, root_id):
    if name.startswith(("robot0", "gripper0", "mount0")):
        return "robot"
    if root_id == 0 or any(w in name for w in ("table", "floor", "wall")):
        return "table"
    return None


def make(seg_path, gt):
    S = np.load(seg_path)
    seg, groot = S["seg"], S["geom_root_id"]
    names, broot, bfree, bxpos = S["body_name"], S["body_root"], S["body_free"], S["body_xpos"]
    pix_root = np.where(seg >= 0, groot[np.clip(seg, 0, len(groot) - 1)], -1)
    obj = lambda r: str(names[r]).rsplit("_main", 1)[0]
    tg, ds = gt["targets"], gt["destinations"]
    roots = sorted(int(r) for r in np.unique(pix_root) if r >= 0)
    excl, flags = {}, []
    for r in sorted(set(int(x) for x in broot)):
        c = classify(str(names[r]), r)
        if c:
            sub = [b for b in range(len(names)) if broot[b] == r]
            free = bool(any(bfree[b] for b in sub))
            # Kevin 2026-12-11: the table itself is expected inside the workspace -> not flagged for that (free joint still is)
            # Kevin 2026-12-12: the floor (the support surface of the object / long scenes) is treated like the table
            inws = r != 0 and not any(w in str(names[r]) for w in ("table", "floor")) and WS(bxpos[r])
            excl[str(names[r])] = dict(kind=c, free_joint=free, in_workspace=bool(inws), visible_px=int((pix_root == r).sum()))
            if free or inws:
                flags.append(str(names[r]))
    masks = {"targets": [], "dests": [], "obstacles": []}
    obstacle_names = []
    for role, want in (("targets", tg), ("dests", ds)):
        for o in want:
            rr = [r for r in roots if obj(r) == o]
            masks[role].append(np.isin(pix_root, rr) if rr else np.zeros(seg.shape, bool))
    for r in roots:
        if classify(str(names[r]), r) or obj(r) in tg or obj(r) in ds:
            continue
        masks["obstacles"].append(pix_root == r); obstacle_names.append(obj(r))
    return masks, obstacle_names, excl, flags, seg.shape, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step20", required=True); ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--report", required=True)
    a = ap.parse_args()
    G = json.load(open(a.gt)); T = G["table"]
    os.makedirs(a.out, exist_ok=True)
    rep, allflags = {}, []
    for sp in sorted(glob.glob(os.path.join(a.step20, "*_seg.npz"))):
        stem = os.path.basename(sp)[:-len("_seg.npz")]
        k = type_key(stem)
        masks, onames, excl, flags, shape, S = make(sp, T[k])
        save_record(os.path.join(a.out, stem + ".npz"), "ok", shape, targets=masks["targets"], dests=masks["dests"],
                    obstacles=masks["obstacles"], prefiltered=True, obstacle_names=onames, gt_md5=G["md5"],
                    seg_rgb_md5=str(S["rgb_md5"]), seg_depth_md5=str(S["depth_md5"]),
                    target_px=[int(m.sum()) for m in masks["targets"]], dest_px=[int(m.sum()) for m in masks["dests"]])
        rep.setdefault(k, dict(excluded=excl, obstacles=set(), flags=set()))
        rep[k]["obstacles"] |= set(onames); rep[k]["flags"] |= set(flags)
        allflags += [f"{stem}:{f}" for f in flags]
        print(stem, "tgt_px", [int(m.sum()) for m in masks["targets"]], "dst_px", [int(m.sum()) for m in masks["dests"]],
              "obs", len(onames), "FLAG " + ",".join(flags) if flags else "", flush=True)
    for v in rep.values():
        v["obstacles"], v["flags"] = sorted(v["obstacles"]), sorted(v["flags"])
    json.dump(dict(types=rep, flags=allflags, gt_md5=G["md5"]), open(a.report, "w"), indent=1)
    print(json.dumps(dict(n_types=len(rep), n_flags=len(allflags)), indent=1))
    sys.exit(2 if allflags else 0)


if __name__ == "__main__":
    main()
