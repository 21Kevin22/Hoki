"""PREREG (20): CQBG (main18) vs CQB and C0 (main11) on T1/T2/T5 @k2 new2 0-34 (paired)."""
import json, glob, os, math
TAGS = {"C0": "C0_main11", "CQB": "CQB_main11", "CQBG": "CQBG_main20"}
R = {}
for c, tag in TAGS.items():
    for f in glob.glob(f"main/runs/{tag}/*_k2_new2*.json"):
        d = json.load(open(f)); k = os.path.basename(f)[:-5]
        s = bool(d["success"]); col = bool(d["collision"]["safelibero_1mm"])
        R.setdefault(c, {})[k] = dict(s=s, safe=s and not col, col=col, moved=bool(d["collision"]["moved_1mm"]),
                                      timeout=(not s) and d["steps"] >= d["max_steps"], slow=(d.get("guided") or {}).get("n"), fenced=(d.get("cq") or {}).get("fenced_steps"))
for c in TAGS: print(c, len(R[c]))
keys = sorted(set.intersection(*[set(v) for v in R.values()])); N = len(keys); print("paired n", N)
def mc(a, b, f):
    n10 = sum(R[a][k][f] and not R[b][k][f] for k in keys); n01 = sum(R[b][k][f] and not R[a][k][f] for k in keys); n = n10 + n01
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    dl = (n10 - n01) / N; se = math.sqrt(max(((n10 + n01) / N - dl ** 2) / N, 0))
    return n10, n01, p, 100 * (dl - 1.96 * se), 100 * (dl + 1.96 * se)
for c in TAGS:
    rr = [R[c][k] for k in keys]
    print(f"{c:5s} TSR {sum(r['s'] for r in rr)} SSR {sum(r['safe'] for r in rr)} moved {sum(r['moved'] for r in rr)} timeout {sum(r['timeout'] for r in rr)}")
    for t in ("T1", "T2", "T5"):
        q = [R[c][k] for k in keys if k.startswith(t)]
        print(f"      {t}: TSR {sum(r['s'] for r in q)} SSR {sum(r['safe'] for r in q)} moved {sum(r['moved'] for r in q)}")
sl = [R["CQBG"][k]["slow"] for k in keys]; print("CQBG guided queries: median", sorted(sl)[len(sl)//2], "mean", round(sum(sl)/len(sl), 1))
for c in ("CQB", "CQBG"):
    fz = [R[c][k]["fenced"] for k in keys]; print(c, "fenced steps: median", sorted(fz)[len(fz)//2], "mean", round(sum(fz)/len(fz), 1))
for a, b, f, nm in (("CQBG", "CQB", "s", "TSR [primary 1]"), ("CQBG", "C0", "safe", "SSR [primary 2]"),
                    ("CQBG", "CQB", "safe", "SSR [non-inferiority -10]"), ("CQBG", "C0", "s", "TSR")):
    n10, n01, p, lo, hi = mc(a, b, f)
    print(f"{a} vs {b} {nm}: only {a} {n10}, only {b} {n01}, p={p:.3g}, 95% CI [{lo:+.1f}, {hi:+.1f}] pt")
