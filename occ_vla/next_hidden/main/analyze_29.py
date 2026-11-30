"""PREREG (29): CQBG-T on near scenes (C0, CQB, CQBG, CQBG-T) and original new2 scenes (CQBG re-run, CQBG-T); paired by init state."""
import json, glob, os, math, statistics as st
R = {}
for c in ("C0", "CQB", "CQBG", "CQBGT"):
    for f in glob.glob(f"main/runs/{c}_main29/*.json"):
        d = json.load(open(f)); k = os.path.basename(f)[:-5]
        s = bool(d["success"]); col = bool(d["collision"]["safelibero_1mm"])
        R.setdefault(c, {})[k] = dict(s=s, safe=s and not col, timeout=(not s) and d["steps"] >= d["max_steps"],
                                      guided=(d.get("guided") or {}).get("n", 0), held=d.get("held_steps"),
                                      shrunk=sum(1 for x in ((d.get("margin") or {}).get("first") or []) if x[1] < 6.0))
def keys(scene, *cs): return sorted(k for k in set.intersection(*[set(R[c]) for c in cs]) if f"_{scene}" in k)
def mc(a, b, f, ks):
    N = len(ks); n10 = sum(R[a][k][f] and not R[b][k][f] for k in ks); n01 = sum(R[b][k][f] and not R[a][k][f] for k in ks); n = n10 + n01
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    dl = (n10 - n01) / N; se = math.sqrt(max(((n10 + n01) / N - dl ** 2) / N, 0))
    return f"only {a} {n10}, only {b} {n01}, p={p:.3g}, diff {100*dl:+.1f} pt [{100*(dl-1.96*se):+.1f}, {100*(dl+1.96*se):+.1f}]"
NEAR = keys("near", "C0", "CQB", "CQBG", "CQBGT"); ORIG = keys("new2", "CQBG", "CQBGT")
print("near n", len(NEAR), "orig n", len(ORIG))
for scene, ks, cs in (("near", NEAR, ("C0", "CQB", "CQBG", "CQBGT")), ("orig", ORIG, ("CQBG", "CQBGT"))):
    for c in cs:
        rr = [R[c][k] for k in ks]
        print(f"{scene} {c:6s} TSR {sum(r['s'] for r in rr):3d}/{len(rr)} ({100*sum(r['s'] for r in rr)/len(rr):.1f}%) SSR {sum(r['safe'] for r in rr):3d} ({100*sum(r['safe'] for r in rr)/len(rr):.1f}%) timeout {sum(r['timeout'] for r in rr)} guided(mean) {st.mean(r['guided'] for r in rr):.1f} held(mean) {st.mean((r['held'] or 0) for r in rr):.1f}")
        for t in ("T1", "T2", "T5"):
            q = [R[c][k] for k in ks if k.startswith(t)]
            print(f"     {t}: TSR {sum(r['s'] for r in q)}/{len(q)} SSR {sum(r['safe'] for r in q)}")
print("[primary 1] near CQBGT vs CQBG TSR:", mc("CQBGT", "CQBG", "s", NEAR))
print("[primary 2] near CQBGT vs C0 SSR:", mc("CQBGT", "C0", "safe", NEAR))
print("orig CQBGT vs CQBG SSR (non-inf -10):", mc("CQBGT", "CQBG", "safe", ORIG))
print("orig CQBGT vs CQBG TSR:", mc("CQBGT", "CQBG", "s", ORIG))
for a, b, f in (("CQBGT", "CQB", "s"), ("CQBGT", "CQB", "safe"), ("CQBG", "C0", "s"), ("CQBG", "C0", "safe"), ("CQBGT", "C0", "s"), ("CQBGT", "CQBG", "safe")):
    print(f"near {a} vs {b} {f}:", mc(a, b, f, NEAR))
print("CQBGT queries with shrunk margin (first 40 logged): near mean", st.mean(R["CQBGT"][k]["shrunk"] for k in NEAR), "orig mean", st.mean(R["CQBGT"][k]["shrunk"] for k in ORIG))
