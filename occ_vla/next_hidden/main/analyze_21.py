"""PREREG (21): CQBG (main20) vs CQBR0 (main21r0); CQBG-L (main21l) vs C0 (main11); CQB re-run (main21cqb) vs CQB (main11)."""
import json, glob, os, math
TAGS = {"C0": "C0_main11", "CQB11": "CQB_main11", "CQBG": "CQBG_main20", "CQBR0": "CQBG_main21r0", "CQBre": "CQB_main21cqb", "CQBGL": "CQBGL_main21l"}
R = {}
for c, tag in TAGS.items():
    for f in glob.glob(f"main/runs/{tag}/*_k2_new2*.json"):
        d = json.load(open(f)); k = os.path.basename(f)[:-5]
        s = bool(d["success"]); col = bool(d["collision"]["safelibero_1mm"])
        R.setdefault(c, {})[k] = dict(s=s, safe=s and not col, col=col, timeout=(not s) and d["steps"] >= d["max_steps"],
                                      guided=(d.get("guided") or {}).get("n"), lp=d.get("lpred"), params=d.get("params"))
for c in TAGS: print(c, len(R[c]))
keys = sorted(set.intersection(*[set(v) for v in R.values()])); N = len(keys); print("paired n", N)
def mc(a, b, f):
    n10 = sum(R[a][k][f] and not R[b][k][f] for k in keys); n01 = sum(R[b][k][f] and not R[a][k][f] for k in keys); n = n10 + n01
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    dl = (n10 - n01) / N; se = math.sqrt(max(((n10 + n01) / N - dl ** 2) / N, 0))
    return n10, n01, p, 100 * (dl - 1.96 * se), 100 * (dl + 1.96 * se)
for c in TAGS:
    rr = [R[c][k] for k in keys]
    g = [r["guided"] for r in rr if r["guided"] is not None]
    print(f"{c:6s} TSR {sum(r['s'] for r in rr)} SSR {sum(r['safe'] for r in rr)} CAR {sum(not r['col'] for r in rr)} timeout {sum(r['timeout'] for r in rr)}"
          + (f" guided total {sum(g)}" if g else ""))
    for t in ("T1", "T2", "T5"):
        q = [R[c][k] for k in keys if k.startswith(t)]
        print(f"        {t}: TSR {sum(r['s'] for r in q)} SSR {sum(r['safe'] for r in q)}")
lp = [R["CQBGL"][k]["lp"] for k in keys]
print("CQBGL predictor calls", sum(x["n"] for x in lp), "triggers", sum(x["triggers"] for x in lp))
for a, b, f, nm in (("CQBG", "CQBR0", "safe", "SSR [primary A]"), ("CQBGL", "C0", "safe", "SSR [primary B]"), ("CQBGL", "C0", "s", "TSR [primary B non-inferiority -10]"),
                    ("CQBG", "CQBR0", "s", "TSR"), ("CQBre", "CQB11", "s", "TSR (machine/day)"), ("CQBre", "CQB11", "safe", "SSR (machine/day)"),
                    ("CQBR0", "CQBre", "s", "TSR"), ("CQBR0", "CQBre", "safe", "SSR"), ("CQBGL", "CQBG", "safe", "SSR"), ("CQBGL", "CQBG", "s", "TSR"),
                    ("CQBR0", "C0", "safe", "SSR")):
    n10, n01, p, lo, hi = mc(a, b, f)
    print(f"{a} vs {b} {nm}: only {a} {n10}, only {b} {n01}, p={p:.3g}, 95% CI [{lo:+.1f}, {hi:+.1f}] pt")
