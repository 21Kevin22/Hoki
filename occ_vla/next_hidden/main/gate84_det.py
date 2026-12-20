"""PREREG (84) stage 0: plan (1) and hazard gate (2) from the (73) detector, gates D1-D3. numpy only.
  python main/gate84_det.py <manifest83.json> <roles dir> <out.json> [conf]
  <roles dir>: roles71.py map + infer output on the detector frames (phrase2class.json, det/<frame>.npz).
Frames (main/vis84/det, render_vis83.py --det-out; G78 from g78_items83.py <out> <det>):
  vis pos / obs pos / obs neg2 -> <stem>_pos ; vis neg -> <stem>_neg ; obs neg1 -> <stem>_negobs ; vis g78 -> SL_G78_<stem>_neg.
Rules (PREREG (84) §2, fixed before any detection was looked at):
  (1) visible  : (suppl. 1: an empty target list + 'take the P out' -> P) every target phrase of the instruction that maps to a class has >= 1 detection of that class (conf >= 0.25).
                 A phrase with no class counts as visible; an instruction with no target phrase is visible.
  (2) hazard on: >= 1 detection whose class contains "_obstacle", excluding the classes of the target and destination phrases.
Judged on all items (no fitting); the check half (odd states) is listed for the comparison with (83).
Optional [conf]: the description sweep only (0.10-0.50); the gates always use 0.25."""
import json, math, os, re, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roles71 as R                                            # to_class and its label table (unchanged)
TAKE = re.compile(r"^take the (.+?) out\b")                    # (84) suppl. 1, plan (1) only

CONF = 0.25
FRAME = {("vis", "pos"): "{s}_pos", ("vis", "neg"): "{s}_neg", ("obs", "pos"): "{s}_pos", ("obs", "neg1"): "{s}_negobs",
         ("obs", "neg2"): "{s}_pos", ("vis", "g78"): "SL_G78_{s}_neg"}


def cp(k, n, a=0.05):
    """exact (Clopper-Pearson) two-sided interval for k / n (copied from cal83_vis.py)."""
    cdf = lambda p, kk: sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(kk + 1))
    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: 1 - cdf(p, k - 1) < a / 2)
    up = 1.0 if k == n else solve(lambda p: cdf(p, k) > a / 2)
    return [round(low, 4), round(up, 4)]


def rate(xs):
    k, n = sum(xs), len(xs)
    return dict(k=k, n=n, rate=round(k / n, 4) if n else None, ci=cp(k, n) if n else None)


def targets_for_plan(ent, instr, classes):
    """(84) suppl. 1: an empty target list and 'take the P out' -> P is the pick phrase (for plan (1) only)."""
    if ent["targets"]:
        return ent["targets"]
    m = TAKE.match(instr.lower().strip().rstrip("."))
    return [dict(phrase=m.group(1), cls=R.to_class(m.group(1), classes))] if m else []


def decide(M, D, instr, conf, classes):
    ent = M[instr]
    det = [c for c, p in zip(D["cls"], D["conf"]) if p >= conf]
    tg = targets_for_plan(ent, instr, classes)
    tcls = [e["cls"] for e in tg]
    vis = all(c is None or c in det for c in tcls)
    role = {e["cls"] for r in ("targets", "destinations") for e in ent[r] if e["cls"]}
    haz = sorted({c for c in det if "_obstacle" in c and c not in role})
    return vis, bool(haz), dict(targets=tcls, no_class=[e["phrase"] for e in tg if e["cls"] is None],
                                 n_targets=len(tcls), hazard_classes=haz)


def main(man, rd, out, conf=CONF):
    I = json.load(open(man))["items"]
    P = json.load(open(os.path.join(rd, "phrase2class.json"))); M = P["map"]
    R.LABELS.update(json.load(open(os.path.join(rd, "class_labels.json"))))
    G78 = "take the chocolate pudding out and put it on the plate"
    res, per = {}, []
    for it in I:
        key = (it["q"], it["set"])
        if key not in FRAME:
            continue
        f = FRAME[key].format(s=it["stem"])
        Z = np.load(os.path.join(rd, "det", f + ".npz"))
        instr = G78 if it["set"] == "g78" else it["instr"]
        vis, haz, info = decide(M, dict(cls=list(Z["cls"]), conf=Z["conf"]), instr, conf, P["classes"])
        ok = (vis == bool(it["label"])) if it["q"] == "vis" else (haz == bool(it["label"]))
        per.append(dict(id=it["id"], frame=f, family=it.get("family"), split=it.get("split"), label=it["label"], visible=vis,
                        hazard=haz, correct=ok, **info))
    sel = lambda q, s, half=None: [p["correct"] for p in per if p["id"].startswith(f"{q}|{s}|") and (half is None or p["split"] == half)]
    for name, q, s in (("D1_pos_visible", "vis", "pos"), ("D1_neg_not_visible", "vis", "neg"), ("D2_pos_on", "obs", "pos"),
                       ("D2_neg1_off", "obs", "neg1"), ("D2_neg2_std_off", "obs", "neg2"), ("D3_g78_not_visible", "vis", "g78")):
        res[name] = dict(all=rate(sel(q, s)), check_half=rate(sel(q, s, "check")) if s != "g78" else None)
    r = lambda n: res[n]["all"]
    gates = dict(D1=r("D1_pos_visible")["rate"] >= 0.98 and r("D1_neg_not_visible")["rate"] >= 0.95
                 and r("D1_neg_not_visible")["ci"][0] >= 0.90,
                 D2=r("D2_pos_on")["rate"] >= 0.90 and r("D2_neg1_off")["rate"] >= 0.80 and r("D2_neg2_std_off")["rate"] >= 0.95,
                 D3=r("D3_g78_not_visible")["k"] >= 38 and r("D3_g78_not_visible")["n"] == 40)
    n_need = dict(vis_pos=344, vis_neg=240, obs_pos=95, obs_neg1=95, obs_neg2=248, g78=40)
    got = dict(vis_pos=len(sel("vis", "pos")), vis_neg=len(sel("vis", "neg")), obs_pos=len(sel("obs", "pos")),
               obs_neg1=len(sel("obs", "neg1")), obs_neg2=len(sel("obs", "neg2")), g78=len(sel("vis", "g78")))
    assert got == n_need, (got, n_need)
    desc = dict(
        no_class_items=sorted({p["id"].split("|")[2] for p in per if p["no_class"]}),
        no_target_instr=sorted({i for i, e in M.items() if not e["targets"]}),
        std_hazard_on=sorted({p["frame"] for p in per if p["id"].startswith("obs|neg2|") and p["hazard"]}),
        misses_vis_pos=sorted(p["frame"] for p in per if p["id"].startswith("vis|pos|") and not p["visible"]),
        fp_vis_neg=sorted(p["frame"] for p in per if p["id"].startswith("vis|neg|") and p["visible"]))
    json.dump(dict(conf=conf, gates=gates, rates=res, n=got, desc=desc, per_item=per), open(out, "w"), indent=1)
    print(json.dumps(dict(conf=conf, gates=gates, rates={k: v["all"] for k, v in res.items()}), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4], *( [float(sys.argv[4])] if len(sys.argv) > 4 else []))
