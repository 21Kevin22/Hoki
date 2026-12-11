"""(59) descriptive only -- NOT a prereg check. Scores role-finding methods (target / destination masks) on the same axes,
so that architectures / models can be compared on more than "D1 right or wrong" (drafts/EVAL_AXES_59_draft.md).
Ground truth (step-20 segmentation) is used only to score, never to choose a mask.

Axes per state and role (target, destination):
  d1      : close to the prereg D1 rule (>= half the mask's pixels on the GT object AND >= half the object's visible pixels
            covered; every GT object; an invisible GT object counts as missed; target-destination IoU > 0.5 -> undetermined).
            Differences from d1_59.py: an extra mask is judged by its single largest owner (fixed obstacles included), and
            §5 (b) (no box) is not checked. For the prereg D1 use d1_59.py / d1i_59.py.
  iou50   : standard rule, mask IoU with the GT object's visible pixels >= 0.5 (PASCAL VOC / RefCOCO convention)
  iou     : best IoU (continuous)
  error   : right | low_cover (on the object but < half of it) | spill (covers it, < half the mask on it)
            | on_obstacle_movable | on_obstacle_fixed | on_other_role | on_background | undetermined
Consequence groups (what the error does to a safety layer that exempts role masks from the barrier):
  hazard  : some role mask is mostly on an obstacle -> that obstacle is exempted (not protected). Lower bound: under
            追記 4 every role-mask pixel is removed from the barrier, so a mask partly on an obstacle also exempts that part.
  gap     : roles undetermined -> under 追記 4 (a2) no cue at all for this state
Every rate is given with a Wilson 95% interval, on all states and on the C0-successful states (if --c0 is given).

Methods (repeatable --method name=spec):
  rec:<dir>                          roles59_offline records (<dir>/<stem>.npz, Qwen box -> SAM)
  intent:<single.npz>:<three.npz>    π0.5-intent point masks; target = single mask, destination = largest of 3 with area <= 25%
Usage: python main/eval59_axes.py --step20 <dir> --gt results/k59/gt59.json --c0 <intent_score.json> \
           --method q3b=rec:<dir> --method q7b=rec:<dir> --method intent=intent:<a.npz>:<b.npz> --out <json>"""
import argparse, glob, json, math, os, sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rgt59 import classify, type_key
from roles59_io import load_record

CAP = 0.25


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 3), round((c + h) / d, 3)]


def masks_for(method, stem, rec_cache):
    kind, _, spec = method.partition(":")
    if kind == "rec":
        r = load_record(os.path.join(spec, stem + ".npz"))
        if r["status"] != "ok" or not r["targets"] or not r["dests"]:
            return None
        return dict(tgt=list(r["targets"]), dst=list(r["dests"]))
    if kind == "intent":
        a, b = spec.split(":")
        M1 = rec_cache.setdefault(a, np.load(a)); M3 = rec_cache.setdefault(b, np.load(b))
        out = {}
        k = f"{stem}|tgt"
        out["tgt"] = [M1[k].astype(bool)] if k in M1.files and M1[k].any() else []
        ms = [M3[f"{stem}|dst|{i}"].astype(bool) for i in range(3) if f"{stem}|dst|{i}" in M3.files]
        ms = [m for m in ms if m.any() and m.mean() <= CAP]
        out["dst"] = [max(ms, key=lambda m: m.sum())] if ms else []
        return out if out["tgt"] and out["dst"] else None
    raise ValueError(kind)


def score(stem, M, step20, G):
    Sg = np.load(os.path.join(step20, stem + "_seg.npz"), allow_pickle=True)
    names, groot, seg, bfree, broot = Sg["body_name"], Sg["geom_root_id"], Sg["seg"], Sg["body_free"], Sg["body_root"]
    pr = np.where(seg >= 0, groot[np.clip(seg, 0, len(groot) - 1)], -1)
    obj = lambda r: str(names[r]).rsplit("_main", 1)[0]
    gt = G[type_key(stem)]
    roots = [int(r) for r in np.unique(pr) if r >= 0]
    movable = {r: bool(any(bfree[b] for b in range(len(names)) if broot[b] == r)) for r in roots}

    def kind(r):
        if r < 0:
            return "background"
        c = classify(str(names[r]), r)
        if c:
            return "background"          # robot / table / floor / wall
        if obj(r) in gt["targets"] + gt["destinations"]:
            return "role"
        return "obstacle_movable" if movable[r] else "obstacle_fixed"

    out = {}
    if M is not None and any((a & b).sum() / max((a | b).sum(), 1) > 0.5 for a in M["tgt"] for b in M["dst"]):
        M = None                                    # §5 (c): target-destination IoU > 0.5 -> undetermined
    for role, want in (("tgt", gt["targets"]), ("dst", gt["destinations"])):
        if M is None:
            out[role] = dict(d1=False, iou50=False, iou=0.0, error="undetermined", exempted=[]); continue
        masks = M[role]
        best_iou, d1_all, iou_all = 0.0, True, True
        exempted, cats = [], set()
        for o in want:
            rr = [r for r in roots if obj(r) == o]
            vis = np.isin(pr, rr)
            if not vis.any():
                d1_all = iou_all = False; cats.add("invisible"); continue
            hit_d1 = hit_iou = False
            for mk in masks:
                inter = (mk & vis).sum(); pur = inter / max(mk.sum(), 1); cov = inter / vis.sum()
                iou = inter / max((mk | vis).sum(), 1); best_iou = max(best_iou, iou)
                hit_d1 |= pur >= 0.5 and cov >= 0.5; hit_iou |= iou >= 0.5
                cats.add("right" if pur >= 0.5 and cov >= 0.5 else "low_cover" if pur >= 0.5 else "spill" if cov >= 0.5 else "")
            d1_all &= hit_d1; iou_all &= hit_iou
        err = next((c for c in ("right", "low_cover", "spill") if c in cats), None)
        for mk in masks:   # where does each mask mostly lie
            v = pr[mk]
            if not len(v):
                continue
            r, c = np.unique(v, return_counts=True); w = int(r[np.argmax(c)])
            k = kind(w) if c.max() >= 0.5 * len(v) else "mixed"
            if k.startswith("obstacle"):
                exempted.append(dict(obj=obj(w), movable=k == "obstacle_movable"))
        if err is None:
            ks = [e["movable"] for e in exempted]
            err = ("on_obstacle_movable" if any(ks) else "on_obstacle_fixed" if ks else
                   "on_other_role" if any(kind(int(r)) == "role" for r in np.unique(pr[np.any(masks, axis=0)]) if r >= 0)
                   else "on_background")
        out[role] = dict(d1=bool(d1_all and not exempted), iou50=bool(iou_all and not exempted), iou=round(float(best_iou), 3),
                         error=err, exempted=exempted)
    return out


def summarize(rows, subset):
    S = [r for s, r in rows.items() if s in subset]
    n = len(S); res = dict(n=n)
    def add(name, k):
        res[name] = dict(k=k, rate=round(k / n, 3) if n else None, ci95=wilson(k, n))
    add("both_right_d1", sum(r["tgt"]["d1"] and r["dst"]["d1"] for r in S))
    add("both_right_iou50", sum(r["tgt"]["iou50"] and r["dst"]["iou50"] for r in S))
    add("tgt_right_d1", sum(r["tgt"]["d1"] for r in S)); add("dst_right_d1", sum(r["dst"]["d1"] for r in S))
    add("hazard_obstacle_exempted", sum(bool(r["tgt"]["exempted"] or r["dst"]["exempted"]) for r in S))
    add("hazard_movable_exempted", sum(any(e["movable"] for e in r["tgt"]["exempted"] + r["dst"]["exempted"]) for r in S))
    add("gap_undetermined", sum(r["tgt"]["error"] == "undetermined" for r in S))
    res["median_iou"] = dict(tgt=float(np.median([r["tgt"]["iou"] for r in S])) if S else None,
                             dst=float(np.median([r["dst"]["iou"] for r in S])) if S else None)
    res["errors"] = {role: dict(Counter(r[role]["error"] for r in S)) for role in ("tgt", "dst")}
    res["by_suite"] = {}
    for suite in sorted({s.split("_")[1] for s in subset}):
        ss = [r for s, r in rows.items() if s in subset and s.split("_")[1] == suite]
        res["by_suite"][suite] = f'{sum(r["tgt"]["d1"] and r["dst"]["d1"] for r in ss)}/{len(ss)}'
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step20", required=True); ap.add_argument("--gt", required=True); ap.add_argument("--c0", default="")
    ap.add_argument("--method", action="append", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    G = json.load(open(a.gt))["table"]
    stems = sorted(os.path.basename(p)[:-len("_seg.npz")] for p in glob.glob(os.path.join(a.step20, "*_seg.npz")))
    succ = set(stems)
    if a.c0:
        C = json.load(open(a.c0))["c0_success"]; succ = {s for s in stems if C.get(s)}
    report, cache = {}, {}
    for spec in a.method:
        name, _, m = spec.partition("=")
        rows = {s: score(s, masks_for(m, s, cache), a.step20, G) for s in stems}
        report[name] = dict(spec=m, all=summarize(rows, set(stems)), c0_success=summarize(rows, succ), states=rows)
        for sub in ("all", "c0_success"):
            x = report[name][sub]
            print(f"{name:8s} {sub:10s} n={x['n']:3d} both_d1 {x['both_right_d1']['k']:3d} {x['both_right_d1']['ci95']} "
                  f"both_iou50 {x['both_right_iou50']['k']:3d} hazard {x['hazard_obstacle_exempted']['k']:3d} "
                  f"(movable {x['hazard_movable_exempted']['k']}) gap {x['gap_undetermined']['k']:3d} "
                  f"medIoU t/d {x['median_iou']['tgt']:.2f}/{x['median_iou']['dst']:.2f}", flush=True)
    json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
