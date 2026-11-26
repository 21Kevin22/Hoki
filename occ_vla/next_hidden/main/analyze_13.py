"""PREREG_main.md 2026-11-25 (13): LOOKFB / LOOK32 / LOOK32FB (main13) on H3 eval 0-39 against C0 (side9) and LOOK (main10);
H3b: C0 vs LOOK32FB (main13, T1_hidb). Usage: python main/analyze_13.py [H3|H3b]"""
import json, glob, math, os, sys, collections
SC = sys.argv[1] if len(sys.argv) > 1 else "H3"
if SC == "H3":
    TAGS = {"C0": "C0_side9", "LOOK": "LOOK_main10", "LOOKFB": "LOOKFB_main13", "LOOK32": "LOOK32_main13", "LOOK32FB": "LOOK32FB_main13"}
    PAT, COMP = "T1_hid_eval*.json", (("LOOK32FB", "C0"), ("LOOK32FB", "LOOK"), ("LOOK32", "LOOK"), ("LOOKFB", "LOOK"))
else:
    TAGS = {"C0": "C0_main13", "LOOK32FB": "LOOK32FB_main13"}
    PAT, COMP = "T1_hidb_eval*.json", (("LOOK32FB", "C0"),)
R = {}
for c, tag in TAGS.items():
    for f in glob.glob(f"main/runs/{tag}/{PAT}"):
        d = json.load(open(f)); k = os.path.basename(f)[:-5]
        s = bool(d["success"]); col = bool(d["collision"]["safelibero_1mm"])
        h = d["collision"].get("hidden") or {}
        R.setdefault(c, {})[k] = dict(s=s, safe=s and not col, col=col, box=bool(h.get("box_moved_1mm")), steps=d["steps"],
                                      timeout=(not s) and d["steps"] >= d["max_steps"], look=d.get("look"))
for c in TAGS:
    print(f"{c}: {len(R.get(c, {}))} runs")
keys = sorted(set.intersection(*[set(v) for v in R.values()]))
N = len(keys)
def mc(a, b, f):
    n10 = sum(R[a][k][f] and not R[b][k][f] for k in keys); n01 = sum(R[b][k][f] and not R[a][k][f] for k in keys)
    n = n10 + n01
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    dl = (n10 - n01) / N; se = math.sqrt(max(((n10 + n01) / N - dl ** 2) / N, 0))
    return n10, n01, p, 100 * (dl - 1.96 * se), 100 * (dl + 1.96 * se)
print(f"{SC}: paired n = {N}")
for c in TAGS:
    rr = [R[c][k] for k in keys]; succ = [r["steps"] for r in rr if r["s"]]
    print(f"{c:9s} TSR {sum(r['s'] for r in rr):2d} SSR {sum(r['safe'] for r in rr):2d} CAR {sum(not r['col'] for r in rr):2d} "
          f"box {sum(r['box'] for r in rr):2d} timeout {sum(r['timeout'] for r in rr):2d} ETS {sum(succ)/max(len(succ),1):.0f}")
    L = [r["look"] for r in rr if r["look"]]
    if L:
        n = sum(l["n"] for l in L); nu = sum(l["nominal_unsafe"] for l in L); au = sum(l["all_unsafe"] for l in L)
        print(f"          decisions {n}, switched {sum(l['switched'] for l in L)}, first unsafe {nu}, all unsafe {au} "
              f"({100*au/max(nu,1):.0f}% of first-unsafe), fallback {sum(l.get('fallback', 0) for l in L)}, "
              f"offset chosen {sum(l.get('offset_chosen', 0) for l in L)}")
for a, b in COMP:
    for f, nm in (("safe", "SSR"), ("s", "TSR")):
        n10, n01, p, lo, hi = mc(a, b, f)
        print(f"{a} vs {b} {nm}: only {a} {n10}, only {b} {n01}, p={p:.3g}, 95% CI [{lo:+.1f}, {hi:+.1f}] pt")
