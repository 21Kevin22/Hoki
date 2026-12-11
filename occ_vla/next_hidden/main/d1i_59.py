"""PREREG (59) 追記 4: the new D1 -- roles from pi0.5's own grasp intent (C0LOG chunks), SAM 2 point prompts on the step-20
image, scored with the D1 rule. Two steps around roles59_intent.py (adam, SAM 2):
  points: for each C0LOG episode, the first query whose chunk (first 8 actions) holds a close command (gripper > 0) for 3
          steps in a row -> hand p = eef(query) + seq_to_path(chunk)[k]; the destination = the first later query whose chunk
          holds an open command after the close (or else its last step) with the hand >= 10 cm (horizontal) from the grasp p.
          Pixel = the highest step-20 depth point within 5 cm (horizontal) of p, below p + 2 cm, > 2 cm from the step-20 robot
          surface, above the table + 1 cm (among points within 1 cm of the top height, the one horizontally nearest p).
  score:  target mask = SAM's single mask; destination mask = the largest of SAM's 3 masks with area <= 25 % of the image.
          A role is right if a mask has >= half its pixels on a ground-truth object of that role and covers >= half of the
          object's visible pixels. Stop rule: on the C0LOG episodes that succeeded, both roles right < 0.85. All 96 reported.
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

        ts = list(L["t"]); eef = L["eef"]
        row = dict(gt=GT[type_key(stem)], success=bool(js["success"]), tgt=None, dst=None, tgt_t=None, dst_t=None)
        grasp = None
        for qi, tq in enumerate(L["chunk_t"]):
            if int(tq) not in ts:
                continue
            e = eef[ts.index(int(tq))]; ch = np.asarray(L["chunk"][qi], float)[:CR.H]
            path = e[None] + CR.seq_to_path(list(ch))
            close = list(ch[:, 6] > 0)
            if grasp is None:
                k = first_run(close, K_CLOSE)
                if k is not None:
                    grasp = path[k]; row["tgt"] = pick(grasp); row["tgt_t"] = int(tq)
                continue
            ko = next((j for j in range(1, len(close)) if not close[j] and close[j - 1]), None)
            pd = path[ko] if ko is not None else path[-1]
            if np.linalg.norm(pd[:2] - grasp[:2]) >= MOVE:
                row["dst"] = pick(pd); row["dst_t"] = int(tq)
                break
        out[stem] = row
    json.dump(out, open(a.out, "w"), indent=1)
    print("episodes", len(out), "target point", sum(r["tgt"] is not None for r in out.values()),
          "destination point", sum(r["dst"] is not None for r in out.values()))


def score(a):
    J = json.load(open(a.points)); M = np.load(a.masks)

    def choose(s, k):
        if k == "tgt":
            return M[f"{s}|tgt|single"] if f"{s}|tgt|single" in M.files else None
        ms = [M[f"{s}|dst|{i}"] for i in range(3) if f"{s}|dst|{i}" in M.files]
        ms = [x for x in ms if x.sum() <= CAP * x.size]
        return max(ms, key=lambda x: x.sum()) if ms else None

    res = {}
    for s, r in J.items():
        sg = np.load(os.path.join(a.step20, s + "_seg.npz"), allow_pickle=True)
        names, groot, seg = sg["body_name"], sg["geom_root_id"], sg["seg"]
        pr = np.where(seg >= 0, groot[np.clip(seg, 0, len(groot) - 1)], -1)
        nm = lambda x: str(names[x]).rsplit("_main", 1)[0]
        row = dict(success=r["success"])
        for k, key in (("tgt", "targets"), ("dst", "destinations")):
            mk = choose(s, k); ok = False
            if mk is not None and mk.any():
                for o in r["gt"][key]:
                    roots = [x for x in np.unique(pr) if x >= 0 and nm(x) == o]; vis = np.isin(pr, roots)
                    if vis.any() and np.isin(pr[mk], roots).mean() >= 0.5 and (mk & vis).sum() >= 0.5 * vis.sum():
                        ok = True
            row[k] = ok
        row["both"] = row["tgt"] and row["dst"]
        res[s] = row
    succ = [s for s in res if res[s]["success"]]
    acc = sum(res[s]["both"] for s in succ) / len(succ) if succ else None
    summ = dict(n=len(res), n_success=len(succ), both_right_success=sum(res[s]["both"] for s in succ),
                acc_success=acc, stop=(acc is None or acc < STOP),
                all_tgt=sum(r["tgt"] for r in res.values()), all_dst=sum(r["dst"] for r in res.values()),
                all_both=sum(r["both"] for r in res.values()),
                no_target_point=sum(J[s]["tgt"] is None for s in J), no_dest_point=sum(J[s]["dst"] is None for s in J))
    json.dump(dict(summary=summ, states=res), open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("points", "score"))
    for k in ("--c0log", "--step20", "--roles", "--gt", "--points", "--masks", "--out"):
        ap.add_argument(k)
    a = ap.parse_args()
    {"points": points, "score": score}[a.what](a)
