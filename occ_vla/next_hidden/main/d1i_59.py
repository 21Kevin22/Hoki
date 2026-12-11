"""PREREG (59) 追記 4: the new D1 -- roles from pi0.5's own grasp intent (C0LOG chunks), SAM 2 point prompts on the step-20
image, scored with the D1 rule. Two steps around roles59_intent.py (adam, SAM 2):
  points: for each C0LOG episode, the first query whose chunk (first 8 actions) holds a close command (gripper > 0) for 3
          steps in a row -> hand p = eef(query) + seq_to_path(chunk)[k]; the destination = the first later query whose chunk
          holds an open command after the close (or else its last step) with the hand >= 10 cm (horizontal) from the grasp p.
          Pixel = the highest step-20 depth point within 5 cm (horizontal) of p, below p + 2 cm, > 2 cm from the step-20 robot
          surface, above the table + 1 cm (among points within 1 cm of the top height, the one horizontally nearest p).
  score:  target mask = SAM's single mask; destination mask = the largest of SAM's 3 masks with area <= 25 % of the image.
          A role is right if a mask has >= half its pixels on a ground-truth object of that role and covers >= half of the
          object's visible pixels; EVERY ground-truth object of the role must be found (long: 2 targets, the 2nd from the next
          grasp after the gripper has actually opened at the destination), and an unmatched mask mostly on an obstacle makes
          the role wrong (the D1 rule of d1_59.py). Stop rule: on the C0LOG episodes that succeeded, both roles right < 0.85.
          All 96 reported. Mask keys: <stem>|tgt|<n>|single, <stem>|dst|<n>|<0..2> (n = grasp number).
Segmentation (step-20 *_seg.npz) is read only in `score`.
Usage: python main/d1i_59.py points --c0log main/runs/C0LOG_main59dev_C0 --step20 main/step20_59/dev16_rule7 \
           --roles main/roles59/dev16_rule7 --gt results/k59/gt59.json --out results/k59/d1i_points.json
       python main/d1i_59.py score --points results/k59/d1i_points.json --masks results/k59/d1i_masks.npz \
           --step20 main/step20_59/dev16_rule7 --out results/k59/d1i.json"""
import argparse, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe")
R_XY, K_CLOSE, MOVE, ABOVE, TOP = 0.05, 3, 0.10, 0.02, 0.01
CAP = 0.25
STOP = 0.85


def first_run(flags, k):
    for i in range(len(flags) - k + 1):
        if all(flags[i:i + k]):
            return i
    return None


def points(a):
    import cqbgr as CR, r59_runtime as R59
    from rgt59 import type_key
    GT = json.load(open(a.gt))["table"]
    out = {}
    for f in sorted(glob.glob(os.path.join(a.c0log, "*_c0log.npz"))):
        stem = os.path.basename(f)[:-len("_c0log.npz")]
        L = np.load(f); js = json.load(open(f[:-len("_c0log.npz")] + ".json"))
        S20 = np.load(os.path.join(a.step20, stem + ".npz"))
        rec = R59.load_record(os.path.join(a.roles, stem + ".npz"))
        _, m, d, _ = R59.offline_cqbgr(S20, rec)
        ro = CR.RobotOnly(m, d); ro.sync({k[4:]: S20[k] for k in S20.files if k.startswith("obs_robot0_")})
        cam = CR.CameraView("agentview", S20["depth"], S20["K"], S20["T"]); tz = CR.table_height_58(cam)
        H, W = S20["depth"].shape; rr, cc = np.mgrid[0:H, 0:W]; rr, cc = rr.ravel(), cc.ravel()
        P = CR.back_project(cam, rr, cc); fin = np.isfinite(P).all(1)
        rob = np.zeros(len(P), bool); rob[fin] = CR.drop_robot(P[fin], ro.surface_world())
        okp = fin & ~rob & (P[:, 2] > tz + 0.01)

        def pick(p):
            msk = okp & (np.linalg.norm(P[:, :2] - p[:2], axis=1) < R_XY) & (P[:, 2] < p[2] + ABOVE)
            if msk.sum() < 20:
                return None
            idx = np.nonzero(msk)[0]; z = P[idx, 2]; top = idx[z >= z.max() - TOP]
            i = int(top[np.argmin(np.linalg.norm(P[top, :2] - p[:2], axis=1))])
            return dict(px=[int(rr[i]), int(cc[i])], p=P[i].round(4).tolist(), hand=np.round(p, 4).tolist())

        ts = list(L["t"]); eef = L["eef"]; u = np.asarray(L["u"], float)
        row = dict(gt=GT[type_key(stem)], success=bool(js["success"]), tgt=[], dst=[], tgt_t=[], dst_t=[])
        grasp, after = None, -1      # after: queries at or before this env step are skipped (placing not yet done)
        for qi, tq in enumerate(L["chunk_t"]):
            tq = int(tq)
            if tq not in ts or tq <= after:
                continue
            e = eef[ts.index(tq)]; ch = np.asarray(L["chunk"][qi], float)[:CR.H]
            path = e[None] + CR.seq_to_path(list(ch))
            close = list(ch[:, 6] > 0)
            if grasp is None:
                k = first_run(close, K_CLOSE)
                if k is not None:
                    grasp = path[k]; row["tgt"].append(pick(grasp)); row["tgt_t"].append(tq)
                continue
            ko = next((j for j in range(1, len(close)) if not close[j] and close[j - 1]), None)
            pd = path[ko] if ko is not None else path[-1]
            if np.linalg.norm(pd[:2] - grasp[:2]) >= MOVE:
                row["dst"].append(pick(pd)); row["dst_t"].append(tq)
                # descriptive only (no rule): was the gripper actually closed / how wide, when the destination was set
                iq = ts.index(tq)
                row.setdefault("dst_diag", []).append(dict(u_closed=bool(u[iq, 6] > 0),
                                                           gq_width=round(float(np.sum(np.abs(L["gq"][iq]))), 4)))
                # 追記 4 (long): "置いた後に新しいつかむ命令が出たら、同じやり方で次の対象物を決める" -- the next target is looked
                # for only after the robot has actually opened the gripper (executed u[6] <= 0) at or after this query
                # only for the task types with 2 or more targets (long); every other type stops at the first placing
                op = [t for t, g in zip(ts, u[:, 6]) if t >= tq and g <= 0]
                if stem.split("_")[1] != "long" or not op:
                    break
                grasp, after = None, op[0]
        out[stem] = row
    json.dump(out, open(a.out, "w"), indent=1)
    print("episodes", len(out), "with a target point", sum(any(r["tgt"]) for r in out.values()),
          "with a destination point", sum(any(r["dst"]) for r in out.values()),
          "target points", sum(x is not None for r in out.values() for x in r["tgt"]),
          "destination points", sum(x is not None for r in out.values() for x in r["dst"]))


def score(a):
    """D1 rule (prereg D1, as d1_59.py): a ground-truth object of a role is found if some mask of that role has >= half its
    pixels on it and covers >= half of its visible pixels; a role is right only if EVERY ground-truth object of that role is
    found (long tasks have 2 targets: 追記 4 finds the 2nd one from the next grasp after placing) and no unmatched mask of that
    role has >= half its pixels on movable obstacles (summed; as d1_59.py); undetermined (= wrong) if a role has no mask,
    target-target / target-destination IoU > 0.5 (§5 (c)) or a target mask gives no §4 box (< 20 points, §5 (b))."""
    import cqbgr as CR
    from rgt59 import classify
    J = json.load(open(a.points)); M = np.load(a.masks)
    bad_keys = [k for k in M.files if k != "sam_ckpt_md5" and not (k.count("|") == 3 and k.split("|")[1] in ("tgt", "dst"))]
    assert not bad_keys, f"masks not in the <stem>|tgt|<n>|single / <stem>|dst|<n>|<i> format: {bad_keys[:3]}"

    def choose(s, k, n):
        if k == "tgt":
            return M[f"{s}|tgt|{n}|single"] if f"{s}|tgt|{n}|single" in M.files else None
        ms = [M[f"{s}|dst|{n}|{i}"] for i in range(3) if f"{s}|dst|{n}|{i}" in M.files]
        ms = [x for x in ms if x.sum() <= CAP * x.size]
        return max(ms, key=lambda x: x.sum()) if ms else None

    res = {}
    for s, r in J.items():
        sg = np.load(os.path.join(a.step20, s + "_seg.npz"), allow_pickle=True)
        names, groot, seg = sg["body_name"], sg["geom_root_id"], sg["seg"]
        pr = np.where(seg >= 0, groot[np.clip(seg, 0, len(groot) - 1)], -1)
        nm = lambda x: str(names[x]).rsplit("_main", 1)[0]
        roles = r["gt"]["targets"] + r["gt"]["destinations"]
        roots = [int(x) for x in np.unique(pr) if x >= 0]
        bfree, broot = sg["body_free"], sg["body_root"]
        # as d1_59.py: extra masks are judged against the movable obstacles, share summed over them
        bad_roots = [x for x in roots if not classify(str(names[x]), x) and nm(x) not in roles
                     and any(bfree[b] for b in range(len(names)) if broot[b] == x)]
        S20 = np.load(os.path.join(a.step20, s + ".npz"))
        cam = CR.CameraView("agentview", S20["depth"], S20["K"], S20["T"]); tz = CR.table_height_58(cam)
        masks = {k: [m for m in (choose(s, k, n) for n in range(len(r[k]))) if m is not None and m.any()] for k in ("tgt", "dst")}
        row = dict(success=r["success"], n_tgt_masks=len(masks["tgt"]), n_dst_masks=len(masks["dst"]), why=[])
        pairs = [(x, y) for i, x in enumerate(masks["tgt"]) for y in masks["tgt"][i + 1:]] + \
                [(x, y) for x in masks["tgt"] for y in masks["dst"]]
        undetermined = (not masks["tgt"] or not masks["dst"] or any(CR.iou(x, y) > 0.5 for x, y in pairs)   # §5 (a)(c)
                        or any(CR.fit_box(cam, mk, tz) is None for mk in masks["tgt"]))                     # §5 (b)
        if undetermined:
            row["why"].append("undetermined")
        for k, key in (("tgt", "targets"), ("dst", "destinations")):
            ok, used = not undetermined, set()
            for o in r["gt"][key]:
                rr = [x for x in roots if nm(x) == o]; vis = np.isin(pr, rr)
                hit = [j for j, mk in enumerate(masks[k]) if vis.any() and np.isin(pr[mk], rr).mean() >= 0.5
                       and (mk & vis).sum() >= 0.5 * vis.sum()]
                if not hit:
                    ok = False; row["why"].append(f"{k}:{o}:missed")
                used |= set(hit)
            for j, mk in enumerate(masks[k]):
                if j in used:
                    continue
                if np.isin(pr[mk], bad_roots).mean() >= 0.5:
                    ok = False; row["why"].append(f"{k}:extra_on_obstacle")
            row[k] = ok
        row["both"] = row["tgt"] and row["dst"]
        res[s] = row
    succ = [s for s in res if res[s]["success"]]
    acc = sum(res[s]["both"] for s in succ) / len(succ) if succ else None
    summ = dict(n=len(res), n_success=len(succ), both_right_success=sum(res[s]["both"] for s in succ),
                acc_success=acc, stop=(acc is None or acc < STOP),
                all_tgt=sum(r["tgt"] for r in res.values()), all_dst=sum(r["dst"] for r in res.values()),
                all_both=sum(r["both"] for r in res.values()),
                no_target_point=sum(not any(J[s]["tgt"]) for s in J), no_dest_point=sum(not any(J[s]["dst"]) for s in J))
    json.dump(dict(summary=summ, states=res), open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("points", "score"))
    for k in ("--c0log", "--step20", "--roles", "--gt", "--points", "--masks", "--out"):
        ap.add_argument(k)
    a = ap.parse_args()
    {"points": points, "score": score}[a.what](a)
