#!/usr/bin/env python
"""PREREG (42) addendum 10: the open stage fixed as Molmo v3 point -> 3D (front, item 1) -> scripted pinch -> pi0.5 (H-),
on the new hidden states h10 (lower 20, upper 20).

  items   : items_h10.json from img/h10/closed (same fields as k42_h9 items, so main/k42_vlm.py --split h10 can point once).
  points  : one Molmo v3 point per state -> 3D with front (main/k42_lift.py lift(..., "front")) and near5 (add. 9 item 1).
            Writes h10/points.json, h10/jobs_S.txt (gt, front), h10/jobs_H.txt (gt, front, near5). No 3D point = failure.
  analyze : primary McNemar H_front vs H_near5 (exact, two-sided); Wilson CIs; upper/lower; env done; 3D errors from the
            true bar (bar0_true of the GT run): perpendicular (y) and height (z). Writes h10/analysis.json.
Counting (item 8): expert crash = not opened; replay check failed = excluded (reported); missing runs = no analysis."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k42_h9 import to_world, mcnemar_exact, wilson   # noqa: E402
from k42_lift import lift                             # noqa: E402

MOLMO_V = "v3"
S_CONDS = ["gt", "front"]
H_CONDS = ["gt", "front", "near5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "points", "analyze"])
    ap.add_argument("--root", default="results/k42")
    a = ap.parse_args()
    G = f"{a.root}/h10"; os.makedirs(G, exist_ok=True)
    if a.cmd == "items":
        items = []
        for lab in ["lower", "upper"]:
            seeds = np.load(f"{a.root}/states/h10/{lab}.npz")["seeds"]
            assert len(seeds) == 20, (lab, len(seeds), "add. 10 item 2 needs 20 per label; report and ask before going on")
            for k, s in enumerate(seeds):
                stem = f"{a.root}/img/h10/closed/{lab}_{k:03d}_closed"
                hm = np.load(stem + "_handles.npz")
                items.append(dict(split="h10", state=k, seed=int(s), mug_in=lab,
                                  images=dict(agentview=stem + "_agentview.png", wrist=stem + "_robot0_eye_in_hand.png"),
                                  id=f"T1_{lab}_{lab}_{k:03d}_closed", test="T1", target=lab, handles=stem + "_handles.npz",
                                  handle_px=int(hm[lab].sum()), extras=stem + "_extras.npz", mug_mw=True))
        json.dump(dict(items=items, counts=dict(n=len(items))), open(f"{a.root}/items_h10.json", "w"), indent=1)
        print(len(items), "items"); return
    if a.cmd == "points":
        items = json.load(open(f"{a.root}/items_h10.json"))["items"]
        mo = {r["id"]: r for r in json.load(open(f"{a.root}/vlm/h10/molmo_{MOLMO_V}.json"))["rows"]}
        out, jS, jH = [], [], []
        for it in items:
            ex = np.load(it["extras"]); pt = mo[it["id"]]["point_256"]
            w = dict(front=(lift(pt, ex, "front")[0] if pt else None), near5=(to_world(pt, ex, "near5") if pt else None))
            out.append(dict(id=it["id"], mug_in=it["mug_in"], state=it["state"], seed=it["seed"], point=pt, world=w))
            lab, k = it["mug_in"], it["state"]
            jS.append(f"{lab} {k} gt none"); jH.append(f"{lab} {k} gt none")
            for c in ["front", "near5"]:
                if w[c] is None:
                    continue
                line = f"{lab} {k} {c} {w[c][0]:.5f},{w[c][1]:.5f},{w[c][2]:.5f}"
                if c in S_CONDS:
                    jS.append(line)
                jH.append(line)
        json.dump(dict(molmo=MOLMO_V, rows=out), open(f"{G}/points.json", "w"), indent=1)
        open(f"{G}/jobs_S.txt", "w").write("".join(x + "\n" for x in jS))
        open(f"{G}/jobs_H.txt", "w").write("".join(x + "\n" for x in jH))
        print(len(out), "states,", len(jS), "S jobs,", len(jH), "H jobs"); return
    P = json.load(open(f"{G}/points.json"))["rows"]
    rows, miss = [], []
    for p in P:
        lab, k = p["mug_in"], p["state"]; r = dict(id=p["id"], mug_in=lab, state=k)
        gtj = f"{G}/S/gt/{lab}/state{k}.json"
        bt = json.load(open(gtj))["summary"]["phases"].get("bar0_true") if os.path.exists(gtj) else None
        for c in ["front", "near5"]:
            if bt is not None and p["world"][c] is not None:
                e = np.array(p["world"][c]) - np.array(bt); r[f"err_{c}_y_m"] = float(abs(e[1])); r[f"err_{c}_z_m"] = float(abs(e[2]))
        for c in S_CONDS:
            if c != "gt" and p["world"][c] is None:
                r["S_" + c] = False; continue
            f = f"{G}/S/{c}/{lab}/state{k}"
            if os.path.exists(f + ".fail"):
                r["S_" + c] = False; r["S_" + c + "_note"] = "crash"; continue
            if not os.path.exists(f + ".done"):
                r["S_" + c] = None; miss.append(f); continue
            r["S_" + c] = bool(json.load(open(f + ".json"))["summary"]["phases"].get("door_open_predicate", False))
        for c in H_CONDS:
            if c != "gt" and p["world"][c] is None:
                r["H_" + c] = False; continue
            f = f"{G}/H/{c}/{lab}/state{k}_ho.json"
            if os.path.exists(f"{G}/H/{c}/{lab}/state{k}.fail"):
                r["H_" + c] = False; r["H_" + c + "_note"] = "pinch_crash"; continue
            if not os.path.exists(f):
                r["H_" + c] = None; miss.append(f); continue
            h = json.load(open(f))
            if not h["replay_ok"]:
                r["H_" + c] = None; r["H_" + c + "_replay_ok"] = False; continue
            r["H_" + c] = h["opened_ever"]; r["H_" + c + "_task"] = h["success"]; r["H_" + c + "_replay_ok"] = True
        rows.append(r)
    if miss:
        raise SystemExit(f"{len(miss)} runs missing (first: {miss[0]}); finish them before analysing")
    def pair(x, y):
        keep = [r for r in rows if r[x] is not None and r[y] is not None]
        return [bool(r[x]) for r in keep], [bool(r[y]) for r in keep]
    rate = {}
    for c in [f"S_{c}" for c in S_CONDS] + [f"H_{c}" for c in H_CONDS] + [f"H_{c}_task" for c in H_CONDS]:
        v = [r[c] for r in rows if r.get(c) is not None]
        rate[c] = dict(k=int(sum(v)), n=len(v), wilson95=wilson(int(sum(v)), len(v)))
        for lab in ["lower", "upper"]:
            vv = [r[c] for r in rows if r.get(c) is not None and r["mug_in"] == lab]
            rate[c][lab] = f"{sum(vv)}/{len(vv)}"
    err = {f"{c}_{ax}": dict(median=float(np.median(v)), within1cm=int(np.sum(np.array(v) <= 0.01)), n=len(v))
           for c in ["front", "near5"] for ax in ["y", "z"]
           for v in [[r[f"err_{c}_{ax}_m"] for r in rows if f"err_{c}_{ax}_m" in r]] if v}
    prim = mcnemar_exact(*pair("H_front", "H_near5"))
    excl = {c: sum(r.get(f"H_{c}_replay_ok") is False for r in rows) for c in H_CONDS}
    res = dict(rates=rate, errors=err, replay_excluded=excl, primary_H_front_vs_H_near5=prim, rows=rows)
    json.dump(res, open(f"{G}/analysis.json", "w"), indent=1)
    print(json.dumps(dict(rates={k: f"{v['k']}/{v['n']}" for k, v in rate.items()}, errors=err, primary=prim,
                          replay_excluded=excl), indent=1))


if __name__ == "__main__":
    main()
