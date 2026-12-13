"""PREREG (59) 追記 7 (descriptive): one-privilege conditions RGTrole (GT roles + depth obstacles) and RGTobs
(π0.5-intent roles + GT obstacles) on the 96 dev states, paired by state against C0LOG and RGT.
Reuses d3rgt_59's episode reader and tests. Adds: fraction of gain (SSR(X)-SSR(C0))/(SSR(RGT)-SSR(C0)) with a paired
state bootstrap (10,000), the RGTobs 48-active subset, RGTobs role diagnostics, RGTrole >30 cm box count, and a per-episode
check of the run's r59 (n_boxes / no_box / off) against the offline rebuild (results/k59/partial/offline_r59.json).
usage: python main/d3partial_59.py RGTrole|RGTobs out.json"""
import glob, json, os, sys
import numpy as np
sys.argv, _arg = sys.argv[:1] + ["/dev/null"], sys.argv  # d3rgt_59 writes to argv[1] at import; send that to /dev/null
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d3rgt_59 as D  # noqa: E402  (runs its own C0LOG vs RGT check: both dirs must be complete)
from roles59_io import load_record  # noqa: E402
sys.argv = _arg
COND = sys.argv[1]
assert COND in ("RGTrole", "RGTobs")
X = f"main/runs/CQBGRGT_main59dev_{COND}"
RDIR = {"RGTrole": "main/roles59/dev16_rule7_gtrole_depthobs", "RGTobs": "main/roles59/dev16_rule7_intent_gtobs"}[COND]
OFF = json.load(open("results/k59/partial/offline_r59.json"))
okey = {"RGTrole": "role", "RGTobs": "obs"}[COND]

names = D.names
xn = sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{X}/SL_*.json"))
assert xn == names, (len(xn), len(names))
E0, E1 = D.E0, D.E1
EX = {n: D.ep(X, n) for n in names}


def pair(A, B, sel, la, lb):
    out = {"n": len(sel)}
    for key, lab in (("success", "TSR"), ("safe", "SSR"), ("collide", "collide"), ("any1mm", "any_bystander_1mm"), ("stall", "held_stall")):
        ka = sum(A[n][key] for n in sel); kb = sum(B[n][key] for n in sel)
        b = sum(B[n][key] and not A[n][key] for n in sel); c = sum(A[n][key] and not B[n][key] for n in sel)
        d, ci = D.wald(b, c, len(sel)) if sel else (None, None)
        ex, mid = D.mcnemar(b, c)
        out[lab] = {la: ka, lb: kb, f"only_{lb}": b, f"only_{la}": c, "diff": d, "diff_ci95": ci,
                    "mcnemar_exact_p": ex, "mcnemar_midp": mid}
    out["CAR"] = {la: len(sel) - out["collide"][la], lb: len(sel) - out["collide"][lb]}
    return out


def frac(sel, B=10000, seed=0):
    s0 = np.array([E0[n]["safe"] for n in sel], float); s1 = np.array([E1[n]["safe"] for n in sel], float)
    sx = np.array([EX[n]["safe"] for n in sel], float)
    den = s1.sum() - s0.sum()
    point = None if den == 0 else round(float((sx.sum() - s0.sum()) / den), 4)
    rng = np.random.default_rng(seed); vals = []; zero = 0
    for _ in range(B):
        i = rng.integers(0, len(sel), len(sel))
        dd = s1[i].sum() - s0[i].sum()
        if dd == 0:
            zero += 1; continue
        vals.append((sx[i].sum() - s0[i].sum()) / dd)
    ci = [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)] if vals else None
    return dict(n=len(sel), gain_X=int(sx.sum() - s0.sum()), gain_RGT=int(den), fraction=point, boot_ci95=ci,
                boot_zero_denominator=zero)


def iou(a, b):
    u = (a | b).sum()
    return 0.0 if u == 0 else (a & b).sum() / u


def r59_check():
    bad = []; off_runs = {}
    for n in names:
        r = json.load(open(f"{X}/{n}.json")).get("r59") or {}
        o = OFF[n][okey]
        nb = r.get("n_boxes") or {}
        got = dict(off=r.get("off"), n_tgt=nb.get("tgt"), n_obs=nb.get("obs"), no_box=r.get("no_box"))
        exp = dict(off=o["off"], n_tgt=o["n_tgt"], n_obs=o["n_obs"], no_box=o["no_box"])
        if o["off"] is not None:  # layer off: box counts are not built
            exp = dict(off=o["off"]); got = dict(off=got["off"])
        if got != exp:
            bad.append(dict(ep=n, run=got, offline=exp))
        off_runs[str(r.get("off"))] = off_runs.get(str(r.get("off")), 0) + 1
    return dict(mismatches=len(bad), detail=bad[:20], off_counts=off_runs)


res = {"cond": COND, "vs_C0LOG": pair(E0, EX, names, "C0", COND), "vs_RGT": pair(E1, EX, names, "RGT", COND)}
res["per_suite_vs_C0LOG"] = {s: pair(E0, EX, [n for n in names if D.suite(n) == s], "C0", COND)
                             for s in ("spatial", "object", "goal", "long")}
res["fraction_of_gain_all96"] = frac(names)
res["r59_check"] = r59_check()
if COND == "RGTobs":
    active = [n for n in names if OFF[n]["obs"]["off"] is None]
    res["active48"] = dict(n=len(active), vs_C0LOG=pair(E0, EX, active, "C0", COND), vs_RGT=pair(E1, EX, active, "RGT", COND),
                           fraction_of_gain=frac(active))
    diag = dict(both_roles_right=0, true_role_fenced=0, gt_obstacle_lost=0)
    for n in active:
        g = load_record(f"main/roles59/dev16_rule7_rgt/{n}.npz"); q = load_record(f"{RDIR}/{n}.npz")
        roles_q = q["targets"] + q["dests"]
        rq = np.zeros_like(roles_q[0]) if roles_q else None
        for m in roles_q:
            rq |= m
        t_ok = len(q["targets"]) > 0 and all(any(iou(a, b) > 0.5 for b in g["targets"]) for a in q["targets"])
        d_ok = len(q["dests"]) > 0 and all(any(iou(a, b) > 0.5 for b in g["dests"]) for a in q["dests"])
        diag["both_roles_right"] += bool(t_ok and d_ok)
        # a true target/dest not covered >=50% by the chosen roles stays in the obstacle set (fenced)
        diag["true_role_fenced"] += any((m & rq).sum() < 0.5 * m.sum() for m in g["targets"] + g["dests"] if m.sum())
        # a GT obstacle >=50% under the chosen roles is dropped from the obstacle set (its fence is lost)
        diag["gt_obstacle_lost"] += any((m & rq).sum() >= 0.5 * m.sum() for m in g["obstacles"] if m.sum())
    res["active48"]["role_diagnostics_states"] = diag
    res["active48"]["note"] = "RGT/C0 counts restricted to the same 48 states; this definition gives 3 / 44 / 39 before the runs (the earlier offline count said 38 lost)"
else:
    res["big_box_states"] = dict(RGTrole=sum((OFF[n]["role"]["big"] or 0) > 0 for n in names),
                                 RGT=sum((OFF[n]["rgt"]["big"] or 0) > 0 for n in names))
res["per_episode"] = {n: dict(C0=E0[n], RGT=E1[n], X=EX[n]) for n in names}
json.dump(res, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if k not in ("per_episode", "per_suite_vs_C0LOG")}, indent=1, ensure_ascii=False))
