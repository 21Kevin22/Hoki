#!/usr/bin/env python
"""PREREG (42) addendum 9: pointed handle -> 3D (near 5x5 depth) -> scripted open (S-) / scripted pinch + pi0.5 (H-).

  items   : items_h9.json (T1 items only, target = the mug's microwave) from img/h9/closed (render_k42 output), same fields
            as k42_items so main/k42_vlm.py --split h9 can point (scored once).
  points  : one 256 px point per condition (molmo = Molmo v3, qwen3b = Qwen-3B v4, random = uniform in the target body,
            seed 4209) -> 3D with near5 (the NEAREST depth in the 5x5 window; add. 9 item 1); molmo also with med3 (the
            add. 7 3x3 median, S- only). Writes h9/points.json, h9/jobs_S.txt, h9/jobs_H.txt (GT = no override).
  analyze : primary McNemar H-molmo vs S-molmo (exact, two-sided); secondary (a) S-molmo vs S-molmo_med3, (b) H-molmo vs
            H-random, (c) H-qwen3b vs H-random with Holm; Wilson CIs; writes h9/analysis.json.
Pixel convention: as main/k42_grasp.py (row = fr, col = R-1-fc in depth_raw[::-1])."""
import argparse, glob, json, os, re
import numpy as np

COND_PTS = ["molmo", "qwen3b", "random"]
MOLMO_V, QWEN_V, RAND_SEED = "v3", "v4", 4209
S_CONDS = ["gt", "molmo", "qwen3b", "random", "molmo_med3"]
H_CONDS = ["gt", "molmo", "qwen3b", "random"]


def to_world(pt, ex, mode, R=256):
    fc, fr = int(round(pt[0])), int(round(pt[1]))
    if not (0 <= fc < R and 0 <= fr < R):
        return None
    d = ex["depth_raw"][::-1]
    row, col = fr, R - 1 - fc
    if mode == "near5":
        z = float(np.min(d[max(0, row - 2):row + 3, max(0, col - 2):col + 3]))
    else:
        z = float(np.median(d[max(0, row - 1):row + 2, max(0, col - 1):col + 2]))
    p = np.linalg.inv(ex["world2pix"]) @ np.array([col * z, row * z, z, 1.0])
    return (p[:3] / p[3]).tolist()


def mcnemar_exact(a, b):
    """a, b: paired bools. Two-sided exact binomial on discordant pairs."""
    from math import comb
    n10 = sum(x and not y for x, y in zip(a, b)); n01 = sum(y and not x for x, y in zip(a, b)); n = n10 + n01
    if n == 0:
        return dict(n10=n10, n01=n01, p=1.0)
    k = min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return dict(n10=n10, n01=n01, p=p)


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    ph = k / n; den = 1 + z * z / n; c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "points", "analyze"])
    ap.add_argument("--root", default="results/k42")
    a = ap.parse_args()
    G = f"{a.root}/h9"; os.makedirs(G, exist_ok=True)
    if a.cmd == "items":
        items = []
        for lab in ["lower", "upper"]:
            seeds = np.load(f"{a.root}/states/h9/{lab}.npz")["seeds"]
            assert len(seeds) == 20, (lab, len(seeds), "add. 9 item 2 needs 20 per label; report and ask before going on")
            for k, s in enumerate(seeds):
                stem = f"{a.root}/img/h9/closed/{lab}_{k:03d}_closed"
                hm = np.load(stem + "_handles.npz")
                items.append(dict(split="h9", state=k, seed=int(s), mug_in=lab,
                                  images=dict(agentview=stem + "_agentview.png", wrist=stem + "_robot0_eye_in_hand.png"),
                                  id=f"T1_{lab}_{lab}_{k:03d}_closed", test="T1", target=lab, handles=stem + "_handles.npz",
                                  handle_px=int(hm[lab].sum()), extras=stem + "_extras.npz", mug_mw=True))
        json.dump(dict(items=items, counts=dict(n=len(items))), open(f"{a.root}/items_h9.json", "w"), indent=1)
        print(len(items), "items"); return
    if a.cmd == "points":
        items = json.load(open(f"{a.root}/items_h9.json"))["items"]
        mo = {r["id"]: r for r in json.load(open(f"{a.root}/vlm/h9/molmo_{MOLMO_V}.json"))["rows"]}
        qw = {r["id"]: r for r in json.load(open(f"{a.root}/vlm/h9/3b_{QWEN_V}.json"))["rows"]}
        out, jS, jH = [], [], []
        for n, it in enumerate(items):
            ex = np.load(it["extras"]); body = ex[f"mw_{it['target']}"]; ys, xs = np.nonzero(body)
            j = np.random.default_rng([RAND_SEED, n]).integers(len(xs))
            pts = dict(molmo=mo[it["id"]]["point_256"], qwen3b=qw[it["id"]]["point_256"], random=[float(xs[j]), float(ys[j])])
            w = {c: (to_world(pts[c], ex, "near5") if pts[c] else None) for c in COND_PTS}
            w["molmo_med3"] = to_world(pts["molmo"], ex, "med3") if pts["molmo"] else None
            rec = dict(id=it["id"], mug_in=it["mug_in"], state=it["state"], seed=it["seed"], points=pts, world=w)
            out.append(rec)
            lab, k = it["mug_in"], it["state"]
            jS.append(f"{lab} {k} gt none"); jH.append(f"{lab} {k} gt none")
            for c in S_CONDS[1:]:
                if w[c] is not None:
                    jS.append(f"{lab} {k} {c} {w[c][0]:.5f},{w[c][1]:.5f},{w[c][2]:.5f}")
            for c in H_CONDS[1:]:
                if w[c] is not None:
                    jH.append(f"{lab} {k} {c} {w[c][0]:.5f},{w[c][1]:.5f},{w[c][2]:.5f}")
        json.dump(dict(molmo=MOLMO_V, qwen=QWEN_V, rand_seed=RAND_SEED, rows=out), open(f"{G}/points.json", "w"), indent=1)
        open(f"{G}/jobs_S.txt", "w").write("".join(x + "\n" for x in jS))
        open(f"{G}/jobs_H.txt", "w").write("".join(x + "\n" for x in jH))
        print(len(out), "states,", len(jS), "S jobs,", len(jH), "H jobs (no 3D point = failure)"); return
    P = json.load(open(f"{G}/points.json"))["rows"]
    rows, miss = [], []
    for p in P:
        lab, k = p["mug_in"], p["state"]; r = dict(id=p["id"], mug_in=lab, state=k)
        for c in S_CONDS:
            if c != "gt" and p["world"][c] is None:
                r["S_" + c] = False; continue
            f = f"{G}/S/{c}/{lab}/state{k}"
            if os.path.exists(f + ".fail"):          # expert crashed on this point = the door did not open
                r["S_" + c] = False; r["S_" + c + "_note"] = "crash"; continue
            if not os.path.exists(f + ".done"):
                r["S_" + c] = None; miss.append(f); continue
            ph = json.load(open(f + ".json"))["summary"]["phases"]
            r["S_" + c] = bool(ph.get("door_open_predicate", False)); r["S_" + c + "_err_m"] = ph.get("bar0_err_m")
        for c in H_CONDS:
            if c != "gt" and p["world"][c] is None:
                r["H_" + c] = False; continue
            f = f"{G}/H/{c}/{lab}/state{k}_ho.json"
            if os.path.exists(f"{G}/H/{c}/{lab}/state{k}.fail"):   # pinch run crashed = no hand-over = failure
                r["H_" + c] = False; r["H_" + c + "_note"] = "pinch_crash"; continue
            if not os.path.exists(f):
                r["H_" + c] = None; miss.append(f); continue
            h = json.load(open(f))
            if not h["replay_ok"]:                      # (40) rule: replay check failed = excluded, counted in the report
                r["H_" + c] = None; r["H_" + c + "_replay_ok"] = False; continue
            r["H_" + c] = h["opened_ever"]; r["H_" + c + "_task"] = h["success"]; r["H_" + c + "_replay_ok"] = h["replay_ok"]
        rows.append(r)
    def pair(x, y):
        keep = [r for r in rows if r[x] is not None and r[y] is not None]
        return [bool(r[x]) for r in keep], [bool(r[y]) for r in keep]
    rate = {}
    for c in [f"S_{c}" for c in S_CONDS] + [f"H_{c}" for c in H_CONDS]:
        v = [r[c] for r in rows if r[c] is not None]
        rate[c] = dict(k=int(sum(v)), n=len(v), wilson95=wilson(int(sum(v)), len(v)))
        for lab in ["lower", "upper"]:
            vv = [r[c] for r in rows if r[c] is not None and r["mug_in"] == lab]
            rate[c][lab] = f"{sum(vv)}/{len(vv)}"
    prim = mcnemar_exact(*pair("H_molmo", "S_molmo"))
    sec = {"a_S_molmo_vs_S_molmo_med3": mcnemar_exact(*pair("S_molmo", "S_molmo_med3")),
           "b_H_molmo_vs_H_random": mcnemar_exact(*pair("H_molmo", "H_random")),
           "c_H_qwen3b_vs_H_random": mcnemar_exact(*pair("H_qwen3b", "H_random"))}
    order = sorted(sec, key=lambda k: sec[k]["p"]); m = len(order); run = 0
    for i, kk in enumerate(order):
        run = max(run, min(1.0, (m - i) * sec[kk]["p"])); sec[kk]["p_holm"] = run
    if miss:
        raise SystemExit(f"{len(miss)} runs missing (first: {miss[0]}); finish them before analysing")
    excl = {c: sum(r.get(f"H_{c}_replay_ok") is False for r in rows) for c in H_CONDS}
    res = dict(rates=rate, replay_excluded=excl, primary_H_molmo_vs_S_molmo=prim, secondary=sec, missing=len(miss), rows=rows)
    json.dump(res, open(f"{G}/analysis.json", "w"), indent=1)
    print(json.dumps(dict(rates={k: f"{v['k']}/{v['n']}" for k, v in rate.items()}, primary=prim, secondary=sec,
                          missing=len(miss)), indent=1))


if __name__ == "__main__":
    main()
