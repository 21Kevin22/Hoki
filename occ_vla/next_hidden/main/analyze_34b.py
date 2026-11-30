"""PREREG (34b): CQBGD4 = CQBGD3 with (1) depth points within 2.5 cm of the target removed, (2) per-probe smooth-min
guidance cost (guide_per_probe), (3) eef-only probe before the grasp while the eef is within 8 cm of the target, (4) held
probes sent as 32 points. Copied from analyze_34.py; only the main condition changed (CQBGD4) and CQBGD3 (34) added as a
comparator. Deviation: T1 near04, T1 near24, T2 near13, T5 near04 were re-run on GPU 0 (GPU-1 server's first 4 connections
timed out at startup).
--- original docstring of analyze_34.py ---
PREREG (34): CQBGD3 (CQBGD2 with the trigger checked on probes = EEF + gripper0* surface 32 pts + held object
surface 32 pts while grasping, 3 cm trigger, probes fed to the guidance cost, margin clip 1-3 cm).
Adapted from analyze_30c.py. Same design: original new2 scenes (T1/T2/T5 @k2 new2 0-34, 105) vs C0 (11),
CQBG-T (29), CQBG-L (21), CQBGD2 (30c); near scenes (92) vs C0 (29), CQBG-T (29), CQBGD2 (30c).
Paired by init state (file name). Reading of success / collision / SSR / McNemar / Wald CI identical to analyze_29.py.
Run from next_hidden/."""
import json, glob, os, math, statistics as st
DIRS = {"CQBGD4": "CQBGD4_main34b", "CQBGD3": "CQBGD3_main34", "CQBGD2": "CQBGD2_main30c", "C0_11": "C0_main11", "C0_29": "C0_main29", "CQBGT": "CQBGT_main29", "CQBGL": "CQBGL_main21l"}
R = {}
for c, dname in DIRS.items():
    for f in glob.glob(f"main/runs/{dname}/*.json"):
        d = json.load(open(f)); k = os.path.basename(f)[:-5]
        s = bool(d["success"]); col = bool(d["collision"]["safelibero_1mm"])
        g = d.get("guided") or {}; dt = d.get("dtrig") or {}; pr = d.get("probes") or {}
        R.setdefault(c, {})[k] = dict(held=d.get("held_steps"), s=s, safe=s and not col, car=not col, timeout=(not s) and d["steps"] >= d["max_steps"],
                                      guided=g.get("n", 0), dq=dt.get("n", 0), dfirst=dt.get("first") or [], cond=d.get("cond"),
                                      pn=pr.get("n"), ph=pr.get("held"), params=d.get("params"))
for c in DIRS: print(c, DIRS[c], "n", len(R[c]), "conds", sorted({v["cond"] for v in R[c].values()}))
print("CQBGD4 params:", sorted({json.dumps(v["params"], sort_keys=True) for v in R["CQBGD4"].values()}))
def keys(scene, *cs): return sorted(k for k in set.intersection(*[set(R[c]) for c in cs]) if f"_{scene}" in k)
def mc(a, b, f, ks):
    N = len(ks); n10 = sum(R[a][k][f] and not R[b][k][f] for k in ks); n01 = sum(R[b][k][f] and not R[a][k][f] for k in ks); n = n10 + n01
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    dl = (n10 - n01) / N; se = math.sqrt(max(((n10 + n01) / N - dl ** 2) / N, 0))
    return f"n {N}, only {a} {n10}, only {b} {n01}, p={p:.3g}, diff {100*dl:+.1f} pt [{100*(dl-1.96*se):+.1f}, {100*(dl+1.96*se):+.1f}]"
ORIG = keys("new2", "CQBGD4", "CQBGD3", "CQBGD2", "C0_11", "CQBGT", "CQBGL"); NEAR = keys("near", "CQBGD4", "CQBGD3", "CQBGD2", "C0_29", "CQBGT")
print("paired: orig", len(ORIG), "near", len(NEAR))
print("unpaired CQBGD4 orig:", sorted(k for k in R["CQBGD4"] if "_new2" in k and k not in ORIG), "near:", sorted(k for k in R["CQBGD4"] if "_near" in k and k not in NEAR))
print("CQBGD4 other keys:", sorted(k for k in R["CQBGD4"] if "_new2" not in k and "_near" not in k))
for scene, ks, cs in (("orig", ORIG, ("C0_11", "CQBGT", "CQBGL", "CQBGD2", "CQBGD3", "CQBGD4")), ("near", NEAR, ("C0_29", "CQBGT", "CQBGD2", "CQBGD3", "CQBGD4"))):
    for c in cs:
        rr = [R[c][k] for k in ks]; n = len(rr)
        print(f"{scene} {c:6s} TSR {sum(r['s'] for r in rr):3d}/{n} ({100*sum(r['s'] for r in rr)/n:.1f}%) SSR {sum(r['safe'] for r in rr):3d} ({100*sum(r['safe'] for r in rr)/n:.1f}%) "
              f"CAR {sum(r['car'] for r in rr):3d} timeout {sum(r['timeout'] for r in rr)} guided(total) {sum(r['guided'] for r in rr)} guided(mean) {st.mean(r['guided'] for r in rr):.1f}")
        for t in ("T1", "T2", "T5"):
            q = [R[c][k] for k in ks if k.startswith(t)]
            print(f"     {t}: never grasped (held_steps==0) {sum(r['held']==0 for r in q)} held None {sum(r['held'] is None for r in q)} ", end="")
            print(f"{t}: TSR {sum(r['s'] for r in q)}/{len(q)} SSR {sum(r['safe'] for r in q)} CAR {sum(r['car'] for r in q)} timeout {sum(r['timeout'] for r in q)}")
print("[primary 1a] orig CQBGD4 vs C0(11) SSR:", mc("CQBGD4", "C0_11", "safe", ORIG))
print("[primary 1b] orig CQBGD4 vs C0(11) TSR (non-inferiority: CI lower > -10):", mc("CQBGD4", "C0_11", "s", ORIG))
print("[primary 2] near CQBGD4 vs C0(29) SSR:", mc("CQBGD4", "C0_29", "safe", NEAR))
print("-- secondary --")
for scene, ks in (("orig", ORIG), ("near", NEAR)):
    for other in ("CQBGD3", "CQBGD2", "CQBGT"):
        for f in ("safe", "s", "car"):
            print(f"{scene} CQBGD4 vs {other} {f}:", mc("CQBGD4", other, f, ks))
for f in ("safe", "s"):
    print(f"orig CQBGD4 vs CQBGL {f}:", mc("CQBGD4", "CQBGL", f, ORIG))
print("near CQBGD4 vs C0(29) TSR:", mc("CQBGD4", "C0_29", "s", NEAR))
for scene, ks, c0 in (("orig", ORIG, "C0_11"), ("near", NEAR, "C0_29")):
    print(f"{scene} CQBGD4 vs {c0} CAR:", mc("CQBGD4", c0, "car", ks))
print("-- triggers: dtrig.n = depth checks, probes.n = checks with probes, probes.held = checks while holding, guided.n = checks that fired and re-sampled --")
for C in ("CQBGD4", "CQBGD3", "CQBGD2"):
  print("== triggers", C)
  for scene, ks in (("orig", ORIG), ("near", NEAR)):
    rr = [R[C][k] for k in ks]; dq = sum(r["dq"] for r in rr); gd = sum(r["guided"] for r in rr)
    never = [k for k in ks if R[C][k]["guided"] == 0]
    first = [x for r in rr for x in r["dfirst"]]
    nopts = sum(1 for x in first if x[3] is None); pts = [x[2] for x in first]; ncl = [x[1] for x in first]
    print(f"{scene}: checks {dq}, fired {gd} ({100*gd/dq:.1f}%), episodes never fired {len(never)}/{len(ks)} {never}")
    if C in ("CQBGD3", "CQBGD4"):
        pn = sum(r["pn"] or 0 for r in rr); ph = sum(r["ph"] or 0 for r in rr)
        print(f"   probes: checks {pn} (== dtrig checks: {pn == dq}), checks while holding {ph} ({100*ph/max(pn,1):.1f}%), episodes with probes None {sum(r['pn'] is None for r in rr)}")
    print(f"   first<=60 checks/episode logged ({len(first)}): clusters mean {st.mean(ncl):.1f}, obstacle points mean {st.mean(pts):.0f} (min {min(pts)}), "
          f"checks with no obstacle point {nopts}, min path distance median {st.median([x[3] for x in first if x[3] is not None]):.3f} m")
    for t in ("T1", "T2", "T5"):
        q = [R[C][k] for k in ks if k.startswith(t)]
        extra = f", held checks {sum(r['ph'] or 0 for r in q)}" if C in ("CQBGD3", "CQBGD4") else ""
        print(f"   {t}: checks {sum(r['dq'] for r in q)}, fired {sum(r['guided'] for r in q)} ({100*sum(r['guided'] for r in q)/max(sum(r['dq'] for r in q),1):.1f}%), never fired {sum(r['guided']==0 for r in q)}/{len(q)}{extra}")
    nf = [R[C][k] for k in never]
    if nf: print(f"   never-fired episodes: TSR {sum(r['s'] for r in nf)}/{len(nf)} SSR {sum(r['safe'] for r in nf)}")
print("-- T5 never grasped (held_steps==0) --")
for scene, ks, cs in (("orig", ORIG, ("C0_11", "CQBGT", "CQBGL", "CQBGD2", "CQBGD3", "CQBGD4")), ("near", NEAR, ("C0_29", "CQBGT", "CQBGD2", "CQBGD3", "CQBGD4"))):
    q = [k for k in ks if k.startswith("T5")]
    print(scene, {c: sum(R[c][k]["held"] == 0 for k in q) for c in cs}, "of", len(q))
q = [k for k in ORIG + NEAR if k.startswith("T5")]
print("orig+near T5 (", len(q), "):", {c: sum(R[c][k]["held"] == 0 for k in q) for c in ("CQBGT", "CQBGD2", "CQBGD3", "CQBGD4")})
print("-- timeouts / grasp, CQBGD4 (descriptive) --")
for scene, ks in (("orig", ORIG), ("near", NEAR)):
    rr = [R["CQBGD4"][k] for k in ks]
    print(scene, "fail", sum(not r["s"] for r in rr), "of which timeout", sum(r["timeout"] for r in rr))
RERUN = ["T1_k2_near04", "T1_k2_near24", "T2_k2_near13", "T5_k2_near04"]
print("-- re-run on GPU 0 (deviation):", {k: (R["CQBGD4"][k]["s"], R["CQBGD4"][k]["safe"]) for k in RERUN})
print("-- primary 2 without the 4 re-runs (sensitivity, descriptive):", mc("CQBGD4", "C0_29", "safe", [k for k in NEAR if k not in RERUN]))
