#!/usr/bin/env python
"""PREREG (42) addendum 7 item 5 (T1-grasp): can the door be opened at the POINTED handle?

  points : for every hidden state of the split, target = the mug's microwave; one 256 px point per condition
           (qwen3b = the primary T1 variant's answer, dino = DINO "microwave handle." box centre, random = one uniform
           point in the target microwave's body pixels, fixed seed) -> 3D with the front depth (3x3 median) and the
           camera matrices of the extras npz. Writes <root>/grasp/<split>/points.json and jobs.txt.
           GT = the usual expert = the stage-2 "present" open run of the same state (same settings, not rerun).
  summary: door_open_predicate per state and condition; GT from open/<split>/<lab>/present.
Pixel convention (validated on the handle): our image is the robosuite render flipped [::-1, ::-1]; for our pixel
(fr, fc) the robosuite pixel is (row, col) = (fr, R-1-fc) in depth_raw[::-1]; world = inv(world2pix) @ [col z, row z, z, 1].
Usage: python main/k42_grasp.py points --split test --variant v1   (then results/k42/grasp_run.sh)
       python main/k42_grasp.py summary --split test
"""
import argparse, json, os
import numpy as np

CONDS = ["qwen3b", "dino", "random", "molmo"]     # molmo: add. 8 item 3 (c), descriptive (prompt v3)
MOLMO_V = "v3"
RAND_SEED = 4207


def to_world(pt, ex, R=256):
    fc, fr = int(round(pt[0])), int(round(pt[1]))
    if not (0 <= fc < R and 0 <= fr < R):
        return None
    d = ex["depth_raw"][::-1]
    row, col = fr, R - 1 - fc
    z = float(np.median(d[max(0, row - 1):row + 2, max(0, col - 1):col + 2]))
    p = np.linalg.inv(ex["world2pix"]) @ np.array([col * z, row * z, z, 1.0])
    return (p[:3] / p[3]).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["points", "summary"])
    ap.add_argument("--root", default="results/k42")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--variant", help="primary T1 prompt variant (fixed on dev, hash in PREREG_main.md)")
    ap.add_argument("--n-dev", type=int, default=20)
    a = ap.parse_args()
    G = f"{a.root}/grasp/{a.split}"
    if a.cmd == "points":
        items = [i for i in json.load(open(f"{a.root}/items_{a.split}.json"))["items"] if i["test"] == "T1" and i["mug_mw"]]
        items.sort(key=lambda i: (i["mug_in"], i["state"]))
        if a.split == "dev":                      # dev: 20 states (10 lower + 10 upper), checks only
            items = [i for i in items if i["mug_in"] == "lower"][:a.n_dev // 2] + [i for i in items if i["mug_in"] == "upper"][:a.n_dev // 2]
        qw = {r["id"]: r for r in json.load(open(f"{a.root}/vlm/{a.split}/3b_{a.variant}.json"))["rows"]}
        dn = {r["id"]: r for r in json.load(open(f"{a.root}/dino/{a.split}/t1_handle.json"))["rows"]}
        mf = f"{a.root}/vlm/{a.split}/molmo_{MOLMO_V}.json"
        mo = {r["id"]: r for r in json.load(open(mf))["rows"]} if os.path.exists(mf) else None
        out, jobs = [], []
        for n, it in enumerate(items):
            ex = np.load(it["extras"])
            body = ex[f"mw_{it['target']}"]
            ys, xs = np.nonzero(body)
            j = np.random.default_rng([RAND_SEED, n]).integers(len(xs))
            pts = dict(qwen3b=qw[it["id"]]["point_256"], dino=dn[it["id"]]["point_256"], random=[float(xs[j]), float(ys[j])],
                       molmo=mo[it["id"]]["point_256"] if mo else None)
            rec = dict(id=it["id"], mug_in=it["mug_in"], state=it["state"], seed=it["seed"], points=pts, world={})
            for c in CONDS:
                w = to_world(pts[c], ex) if pts[c] else None
                rec["world"][c] = w
                if w is not None:
                    jobs.append(f"{a.split} {it['mug_in']} {it['state']} {c} {w[0]:.5f},{w[1]:.5f},{w[2]:.5f}")
            out.append(rec)
        os.makedirs(G, exist_ok=True)
        json.dump(dict(variant=a.variant, rows=out), open(f"{G}/points.json", "w"), indent=1)
        open(f"{G}/jobs.txt", "w").write("".join(j + "\n" for j in jobs))
        print(len(out), "states,", len(jobs), "jobs (no 3D point = counted as failure)")
        return
    P = json.load(open(f"{G}/points.json"))["rows"]
    rows = []
    for p in P:
        r = dict(id=p["id"], mug_in=p["mug_in"], state=p["state"])
        gt = f"{a.root}/open/{a.split}/{p['mug_in']}/present/state{p['state']}"
        ok_gt = os.path.exists(gt + ".seed") and int(open(gt + ".seed").read()) == p["seed"]
        r["gt"] = json.load(open(gt + ".json"))["summary"]["phases"].get("door_open_predicate", False) if ok_gt else None
        for c in CONDS:
            f = f"{G}/{c}/{p['mug_in']}/state{p['state']}"
            if p["world"][c] is None:
                r[c] = False; r[c + "_note"] = "no_3d_point"
            elif not os.path.exists(f + ".done"):
                r[c] = None; r[c + "_note"] = "missing_run"
            else:
                ph = json.load(open(f + ".json"))["summary"]["phases"]
                r[c] = bool(ph.get("door_open_predicate", False)); r[c + "_err_m"] = ph.get("bar0_err_m")
        rows.append(r)
    summ = {c: f"{sum(bool(r[c]) for r in rows)}/{len(rows)}" for c in ["gt"] + CONDS}
    summ["missing"] = sum(r[c] is None for r in rows for c in ["gt"] + CONDS)
    json.dump(dict(summary=summ, rows=rows), open(f"{G}/summary.json", "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
