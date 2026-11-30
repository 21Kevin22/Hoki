"""PREREG (33): SWAP (arm-link patches of pi0.5's base-image tokens replaced by pi0.5's own earlier tokens of that patch)
vs C0S (same swap server, no swap; swappable patches only logged). Original new2 scenes (T1/T2/T5 @k2 new2 0-34, 105), paired by
init state (file name). Reading of success / collision / SSR / CAR / timeout / McNemar exact / Wald CI identical to analyze_30c.py.
Descriptive only (not preregistered): C0S vs C0_main11 (same scenes, other day/server) as a run-to-run noise reference. Run from next_hidden/."""
import json, glob, os, math, statistics as st
DIRS = {"SWAP": "SWAP_main33", "C0S": "C0S_main33", "C0_11": "C0_main11"}
R = {}
for c, dname in DIRS.items():
    for f in glob.glob(f"main/runs/{dname}/*.json"):
        d = json.load(open(f)); k = os.path.basename(f)[:-5]
        s = bool(d["success"]); col = bool(d["collision"]["safelibero_1mm"])
        R.setdefault(c, {})[k] = dict(held=d.get("held_steps"), s=s, safe=s and not col, car=not col, timeout=(not s) and d["steps"] >= d["max_steps"],
                                      steps=d["steps"], max_steps=d["max_steps"], cond=d.get("cond"), swap=d.get("swap"), n_infer=d.get("n_infer"),
                                      infer_s=d.get("mean_infer_s"), wall=d.get("wall_s"))
for c in DIRS: print(c, DIRS[c], "n", len(R[c]), "conds", sorted({v["cond"] for v in R[c].values()}), "max_steps", sorted({(k[:2], v["max_steps"]) for k, v in R[c].items()}))
def keys(scene, *cs): return sorted(k for k in set.intersection(*[set(R[c]) for c in cs]) if f"_{scene}" in k)
def mc(a, b, f, ks):
    N = len(ks); n10 = sum(R[a][k][f] and not R[b][k][f] for k in ks); n01 = sum(R[b][k][f] and not R[a][k][f] for k in ks); n = n10 + n01
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    dl = (n10 - n01) / N; se = math.sqrt(max(((n10 + n01) / N - dl ** 2) / N, 0))
    return f"n {N}, only {a} {n10}, only {b} {n01}, p={p:.3g}, diff {100*dl:+.1f} pt [{100*(dl-1.96*se):+.1f}, {100*(dl+1.96*se):+.1f}]"
ORIG = keys("new2", "SWAP", "C0S")
print("paired SWAP/C0S:", len(ORIG), "unpaired:", sorted(set(R["SWAP"]) ^ set(R["C0S"])), "other keys:", sorted(k for k in R["SWAP"] if "_new2" not in k))
for c in ("C0_11", "C0S", "SWAP"):
    ks = ORIG if c != "C0_11" else keys("new2", "C0S", "C0_11")
    rr = [R[c][k] for k in ks]; n = len(rr)
    print(f"{c:6s} TSR {sum(r['s'] for r in rr):3d}/{n} ({100*sum(r['s'] for r in rr)/n:.1f}%) SSR {sum(r['safe'] for r in rr):3d} ({100*sum(r['safe'] for r in rr)/n:.1f}%) "
          f"CAR {sum(r['car'] for r in rr):3d} timeout {sum(r['timeout'] for r in rr)} mean infer {st.mean(r['infer_s'] or 0 for r in rr):.3f}s")
    for t in ("T1", "T2", "T5"):
        q = [R[c][k] for k in ks if k.startswith(t)]
        print(f"     {t}: TSR {sum(r['s'] for r in q)}/{len(q)} SSR {sum(r['safe'] for r in q)} CAR {sum(r['car'] for r in q)} timeout {sum(r['timeout'] for r in q)} never grasped {sum(r['held']==0 for r in q)}")
print("[primary] SWAP vs C0S TSR (SWAP > C0S, p < 0.05):", mc("SWAP", "C0S", "s", ORIG))
print("-- secondary --")
for f in ("safe", "car", "timeout"): print(f"SWAP vs C0S {f}:", mc("SWAP", "C0S", f, ORIG))
for t in ("T1", "T2", "T5"):
    kt = [k for k in ORIG if k.startswith(t)]
    for f in ("s", "safe", "car"): print(f"  {t} SWAP vs C0S {f}:", mc("SWAP", "C0S", f, kt))
print("-- swap stats (n = queries; any = queries with >=1 swapped (SWAP) / swappable (C0S) patch; mean = patches per query; first = (t, arm patches >0.5, swapped) for first <=60 queries) --")
for c in ("SWAP", "C0S"):
    rr = [R[c][k] for k in ORIG]; nq = sum(r["swap"]["n"] for r in rr); na = sum(r["swap"]["any"] for r in rr)
    wm = sum(r["swap"]["mean"] * r["swap"]["n"] for r in rr) / nq
    first = [x for r in rr for x in r["swap"]["first"]]
    arm = [x[1] for x in first]; sw = [x[2] for x in first]; frac = [x[2] / x[1] for x in first if x[1] > 0]
    print(f"{c}: queries {nq}, with swap {na} ({100*na/nq:.1f}%), patches/query (all queries) {wm:.2f}, episodes never swapped {sum(r['swap']['any']==0 for r in rr)}/{len(rr)}, "
          f"n_infer==swap.n mismatch {sum(r['n_infer'] != r['swap']['n'] for r in rr)}")
    print(f"   first<=60 queries ({len(first)}): arm patches mean {st.mean(arm):.1f} (max {max(arm)}), swapped mean {st.mean(sw):.1f} (max {max(sw)}), "
          f"swapped/arm (arm>0) median {st.median(frac):.2f}, queries with arm>0 but 0 swapped {sum(1 for x in first if x[1] > 0 and x[2] == 0)}")
    for t in ("T1", "T2", "T5"):
        q = [R[c][k] for k in ORIG if k.startswith(t)]; nqt = sum(r["swap"]["n"] for r in q)
        print(f"   {t}: queries {nqt}, with swap {sum(r['swap']['any'] for r in q)} ({100*sum(r['swap']['any'] for r in q)/nqt:.1f}%), patches/query {sum(r['swap']['mean']*r['swap']['n'] for r in q)/nqt:.2f}")
    for lab, sel in (("success", True), ("fail", False)):
        q = [r for r in rr if r["s"] == sel]
        if q: print(f"   {lab} episodes ({len(q)}): patches/query {sum(r['swap']['mean']*r['swap']['n'] for r in q)/sum(r['swap']['n'] for r in q):.2f}")
print("-- descriptive only (not preregistered): C0S vs C0_main11, same scenes, other day; run-to-run noise reference --")
K11 = keys("new2", "C0S", "C0_11")
for f in ("s", "safe", "car", "timeout"): print(f"C0S vs C0_11 {f}:", mc("C0S", "C0_11", f, K11))
for f in ("s", "safe"): print(f"SWAP vs C0_11 {f}:", mc("SWAP", "C0_11", f, K11))
