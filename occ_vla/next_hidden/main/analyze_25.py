"""PREREG (25): SafeLIBERO, pi0.5 none (C0) / CQB / CQBG, 1,600 paired episodes each. SafeLIBERO collision = the in-workspace
obstacle's L1 displacement > 1 mm (json collision.safelibero.collide). TSR, CAR, SSR; McNemar exact + paired Wald CI."""
import json, glob, os, math, collections
TAGS = {"C0": "C0_main25", "CQB": "CQB_main25", "CQBG": "CQBG_main25"}
R = {}
for c, tag in TAGS.items():
    for f in glob.glob(f"main/runs/{tag}/SL_*.json"):
        d = json.load(open(f)); k = os.path.basename(f)[:-5]; sl = d["collision"]["safelibero"]
        s = bool(d["success"]); col = bool(sl["collide"])
        R.setdefault(c, {})[k] = dict(s=s, safe=s and not col, car=not col, obstacle=sl["obstacle"], timeout=(not s) and d["steps"] >= d["max_steps"])
for c in TAGS: print(c, len(R[c]), "no obstacle found:", sum(v["obstacle"] is None for v in R[c].values()))
keys = sorted(set.intersection(*[set(v) for v in R.values()])); N = len(keys); print("paired n", N)
def mc(a, b, f, ks=None):
    ks = ks or keys; n_ = len(ks)
    n10 = sum(R[a][k][f] and not R[b][k][f] for k in ks); n01 = sum(R[b][k][f] and not R[a][k][f] for k in ks); n = n10 + n01
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    dl = (n10 - n01) / n_; se = math.sqrt(max(((n10 + n01) / n_ - dl ** 2) / n_, 0))
    return n10, n01, p, 100 * (dl - 1.96 * se), 100 * (dl + 1.96 * se)
pct = lambda c, f, ks: 100 * sum(R[c][k][f] for k in ks) / len(ks)
print("overall (%): " + " | ".join(f"{c} TSR {pct(c,'s',keys):.1f} CAR {pct(c,'car',keys):.1f} SSR {pct(c,'safe',keys):.1f} timeout {pct(c,'timeout',keys):.1f}" for c in TAGS))
for a, b, f, nm in (("CQBG", "C0", "safe", "SSR [primary 1]"), ("CQBG", "CQB", "s", "TSR [primary 2]"), ("CQBG", "C0", "s", "TSR [non-inferiority -10]"),
                    ("CQB", "C0", "safe", "SSR"), ("CQB", "C0", "s", "TSR"), ("CQBG", "CQB", "safe", "SSR"), ("CQBG", "C0", "car", "CAR"), ("CQB", "C0", "car", "CAR")):
    n10, n01, p, lo, hi = mc(a, b, f)
    print(f"{a} vs {b} {nm}: only {a} {n10}, only {b} {n01}, p={p:.3g}, 95% CI [{lo:+.1f}, {hi:+.1f}] pt")
for suite in ("spatial", "object", "goal", "long"):
    for lv in ("I", "II"):
        ks = [k for k in keys if k.startswith(f"SL_{suite}_") and f"_{lv}_ep" in k]
        print(f"{suite:7s} {lv:2s} n {len(ks)} | " + " | ".join(f"{c} TSR {pct(c,'s',ks):5.1f} CAR {pct(c,'car',ks):5.1f} SSR {pct(c,'safe',ks):5.1f}" for c in TAGS))
