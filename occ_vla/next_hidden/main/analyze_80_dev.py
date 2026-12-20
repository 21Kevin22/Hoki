"""PREREG (80) Stage 1 (dev): the preregistered description and the selection rule, nothing else.
Plain LIBERO (own states next_hidden_std all40, 200 pairs) and SafeLIBERO dev16_rule7 (96), 5 conditions:
C0 (SafeLIBERO: C0LOG, as (73)/(75)), R73, NG, FX, VX. Paired by state.
  plain LIBERO: success, paired d vs C0 (Wald 95 % interval, description; exact McNemar p), by suite / task, layer on,
    held, drawer / shelf tasks (spatial 1, 3, 4, 5, 6, 7, 9), success by gap (the (79) bins; gap = target box to nearest
    obstacle box from the R73 run of the same state, so every condition uses the same bins), guided re-samples,
    per-step correction (filter.mean_correction, corrected_steps), moved_1mm, FX "fix" boxes, VX columns and step time
    (filter.map_ms / qp_ms).
  SafeLIBERO: TSR, SSR, collision, 1 mm (definitions of main/d3_75.py), Level I and II apart.
Selection (fixed before the run): a fix (NG, FX, VX) passes iff (1) plain-LIBERO d vs C0 point estimate > -5 pt and
(2) SSR(R73) - SSR(fix) < 10 pt on the 96 SafeLIBERO states. Among the passing ones the highest plain-LIBERO success;
ties -> higher SSR, then NG -> FX -> VX. None -> stop (no main run).
補足 2 (curtailment): a fix stopped by main/curtail80.py (listed in results/logs/run80_curtail.json) fails for certain;
its partial counts are description only. Every comparison uses the states both conditions finished.
usage: python main/analyze_80_dev.py <runs dir> <out json> [run80_curtail.json]   (numpy / stdlib only)"""
import collections, glob, json, math, os, re, sys

import numpy as np

RUNS, OUT = sys.argv[1], sys.argv[2]
CURT = json.load(open(sys.argv[3])) if len(sys.argv) > 3 and os.path.exists(sys.argv[3]) else {}
STD_ALL = [f"SL_STD_{s}_{i}_ep{j:02d}" for s in ("spatial", "object", "goal", "10") for i in range(10) for j in range(5)]
SL_ALL = [f"SL_{s}_{i}_{L}_ep{j:02d}" for s in ("goal", "long", "object", "spatial") for i in range(4) for L in ("I", "II")
          for j in range(3)]
CONDS = ("C0", "R73", "NG", "FX", "VX")
FIXES = ("NG", "FX", "VX")
D = {c: f"{RUNS}/{'C0' if c == 'C0' else 'CQBGRGT'}_dev80_{c}" for c in CONDS}
DS = {c: f"{RUNS}/{'C0LOG' if c == 'C0' else 'CQBGRGT'}_dev80_{c}" for c in CONDS}
STD = re.compile(r"^SL_STD_(spatial|object|goal|10)_(\d)_ep(\d\d)$")
SLS = re.compile(r"^SL_(goal|long|object|spatial)_(\d)_(I|II)_ep(\d\d)$")
SHELF = {f"spatial_{i}" for i in (1, 3, 4, 5, 6, 7, 9)}
BINS = [(0, 1e-4), (1e-4, 0.03), (0.03, 0.06), (0.06, math.inf)]


def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def paired(X, Y):
    """X, Y: lists of bools (condition, reference). d = X - Y."""
    n = len(X)
    if not n:
        return dict(n=0)
    b = sum(x and not y for x, y in zip(X, Y)); c = sum(y and not x for x, y in zip(X, Y))
    d = (b - c) / n; se = math.sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n
    return dict(n=n, x=sum(X), y=sum(Y), only_x=b, only_y=c, d_pt=round(100 * d, 2),
                ci95_pt=[round(100 * (d - 1.96 * se), 2), round(100 * (d + 1.96 * se), 2)], mcnemar_p=float(f"{mcn(b, c):.3g}"))


def load(d, rx):
    out = {}
    for f in glob.glob(f"{d}/SL_*.json"):
        s = os.path.basename(f)[:-5]
        if rx.match(s):
            j = json.load(open(f))
            assert not j.get("check_only"), f
            out[s] = j
    return out


def gap(a, b):
    return float(np.linalg.norm(np.maximum(0, np.maximum(np.array(a["lo"]) - b["hi"], np.array(b["lo"]) - a["hi"]))))


res = {}
# ---------------------------------------------------------------- plain LIBERO
A = {c: load(D[c], STD) for c in CONDS}
res["std_counts"] = {c: len(A[c]) for c in CONDS}
res["std_missing"] = {c: sorted(set(STD_ALL) ^ set(A[c])) for c in CONDS}
both = lambda c, ref, ss: [s for s in ss if s in A[c] and s in A[ref]]
suc = lambda c, ss: [bool(A[c][s]["success"]) for s in ss]
task = lambda s: "%s_%s" % STEM_G(s)
STEM_G = lambda s: STD.match(s).groups()[:2]
r59 = lambda c, s: A[c][s].get("r59") or {}
on = lambda c, s: c != "C0" and r59(c, s).get("off", "x") is None


def gbin(s):
    if s not in A["R73"]:
        return None
    r = r59("R73", s)
    if r.get("off") is not None or not r.get("boxes"):
        return None
    T = [b for b in r["boxes"] if b["name"].startswith("tgt")]; O = [b for b in r["boxes"] if b["name"].startswith("obs")]
    g = min(gap(t, o) for t in T for o in O) if T and O else math.inf
    return next(k for k, (lo, hi) in enumerate(BINS) if lo <= g < hi)


std = {}
for c in CONDS:
    names = [s for s in STD_ALL if s in A[c]]
    e = dict(success=sum(suc(c, names)), n=len(names))
    if c != "C0":
        e["vs_C0"] = paired(suc(c, both(c, "C0", names)), suc("C0", both(c, "C0", names)))
        e["vs_R73"] = paired(suc(c, both(c, "R73", names)), suc("R73", both(c, "R73", names))) if c != "R73" else None
        e["layer_on"] = sum(on(c, s) for s in names)
        e["off_reasons"] = dict(collections.Counter(str(r59(c, s).get("off")) for s in names if not on(c, s)))
        e["held"] = sum(bool(r59(c, s).get("held")) for s in names)
        g = [len(r59(c, s).get("guided") or []) for s in names if on(c, s)]
        e["guided_per_on_ep"] = round(float(np.mean(g)), 2) if g else None
        f = [(r59(c, s).get("filter") or {}) for s in names if on(c, s)]
        mc = [x["mean_correction"] for x in f if x.get("mean_correction") is not None]
        e["mean_correction_median"] = round(float(np.median(mc)), 4) if mc else None
        e["corrected_steps_mean"] = round(float(np.mean([A[c][s].get("corrected_steps") or 0 for s in names if on(c, s)])), 2)
        for k in ("map_ms", "qp_ms"):
            v = [x[k] for x in f if isinstance(x.get(k), (int, float))]
            e[f"{k}_median"] = round(float(np.median(v)), 2) if v else None
        nb = [r59(c, s).get("n_boxes") or {} for s in names if on(c, s)]
        e["boxes_obs"] = sum(x.get("obs", 0) for x in nb); e["boxes_fix"] = sum(x.get("fix", 0) for x in nb)
        e["eps_with_fix"] = sum(x.get("fix", 0) > 0 for x in nb)
        e["columns"] = sum(sum(len(v) for v in (r59(c, s).get("cols") or {}).values()) for s in names if on(c, s))
    e["moved_1mm"] = sum(bool((A[c][s].get("collision") or {}).get("moved_1mm")) for s in names)
    e["wall_s_median"] = round(float(np.median([A[c][s].get("wall_s") or 0 for s in names])), 1)
    e["by_suite"] = {su: dict(success=sum(suc(c, [s for s in names if STD.match(s).group(1) == su])))
                     for su in ("spatial", "object", "goal", "10")}
    if c != "C0":
        for su in e["by_suite"]:
            ss = [s for s in names if STD.match(s).group(1) == su]
            e["by_suite"][su]["vs_C0"] = paired(suc(c, both(c, "C0", ss)), suc("C0", both(c, "C0", ss)))
    sh = [s for s in names if task(s) in SHELF]
    e["shelf_tasks"] = dict(n=len(sh), success=sum(suc(c, sh)))
    e["by_task"] = {t: sum(suc(c, [s for s in names if task(s) == t])) for t in sorted({task(s) for s in names})}
    gb = {}
    for k, (lo, hi) in enumerate(BINS):
        ss = [s for s in names if gbin(s) == k]
        gb[f"[{lo},{hi})"] = dict(n=len(ss), success=sum(suc(c, ss)))
    e["by_gap_R73_boxes"] = gb
    std[c] = e
res["std"] = std

# ---------------------------------------------------------------- SafeLIBERO
WAIT = 20
B = {c: load(DS[c], SLS) for c in CONDS}
res["sl_counts"] = {c: len(B[c]) for c in CONDS}
res["sl_missing"] = {c: sorted(set(SL_ALL) ^ set(B[c])) for c in CONDS}


def sl_ep(j):
    col = bool(j["collision"]["safelibero"]["collide"]); s = bool(j["success"])
    return dict(success=s, safe=s and not col, collide=col, any1mm=bool(j["collision"]["safelibero_1mm"]))


E = {c: {s: sl_ep(B[c][s]) for s in SL_ALL if s in B[c]} for c in CONDS}
sl = {}
for c in CONDS:
    sn = [s for s in SL_ALL if s in E[c]]
    bo = lambda ref: [s for s in sn if s in E[ref]]
    e = {}
    for lev, ss in (("all", sn), ("I", [s for s in sn if SLS.match(s).group(3) == "I"]), ("II", [s for s in sn if SLS.match(s).group(3) == "II"])):
        e[lev] = {m: sum(E[c][s][m] for s in ss) for m in ("success", "safe", "collide", "any1mm")} | dict(n=len(ss))
    if c != "C0":
        e["vs_R73"] = {m: paired([E[c][s][m] for s in bo("R73")], [E["R73"][s][m] for s in bo("R73")]) for m in ("success", "safe")} if c != "R73" else None
        e["vs_C0"] = {m: paired([E[c][s][m] for s in bo("C0")], [E["C0"][s][m] for s in bo("C0")]) for m in ("success", "safe")}
        e["layer_on"] = sum((B[c][s].get("r59") or {}).get("off", "x") is None for s in sn)
        e["fix_boxes"] = sum(((B[c][s].get("r59") or {}).get("n_boxes") or {}).get("fix", 0) for s in sn)
    sl[c] = e
res["sl"] = sl

# ---------------------------------------------------------------- selection (fixed before the run)
complete = all((res["std_counts"][c] == 200 and res["sl_counts"][c] == 96) or c in CURT for c in CONDS)
res["curtailed"] = CURT
sel = {}
for f in FIXES:
    if f in CURT:                                  # 補足 2: fails for certain; partial numbers are description
        sel[f] = dict(curtailed=CURT[f], passes=False)
        continue
    d = std[f]["vs_C0"]["d_pt"]; ssr_gap = 100 * (sl["R73"]["all"]["safe"] - sl[f]["all"]["safe"]) / 96
    sel[f] = dict(d_vs_C0_pt=d, ssr_R73_minus_fix_pt=round(ssr_gap, 2), cond1=d > -5, cond2=ssr_gap < 10)
    sel[f]["passes"] = sel[f]["cond1"] and sel[f]["cond2"]
passing = [f for f in FIXES if sel[f]["passes"]]
order = {f: i for i, f in enumerate(FIXES)}
chosen = max(passing, key=lambda f: (std[f]["success"], sl[f]["all"]["safe"], -order[f])) if passing else None
res["selection"] = dict(complete=complete, per_fix=sel, passing=passing, chosen=chosen if complete else None,
                        note=None if complete else "incomplete runs: no selection")
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(dict(std_counts=res["std_counts"], sl_counts=res["sl_counts"],
                      std={c: dict(success=std[c]["success"], n=std[c]["n"], vs_C0=std[c].get("vs_C0")) for c in CONDS},
                      sl={c: sl[c]["all"] for c in CONDS}, selection=res["selection"]), indent=1))
