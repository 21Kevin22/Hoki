"""PREREG (54): run-to-run agreement of success / SSR on the 105 dev scenes (new2).
Usage: python main/analyze_54.py DIR_A DIR_B [label]   (dirs of per-episode json)"""
import json, glob, os, sys, math
def binom_p(k, n):  # two-sided exact McNemar
    if n == 0: return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)
def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "*_new2*.json")):
        k = os.path.basename(f)[:-5]
        j = json.load(open(f))
        c = j.get("collision") or {}
        out[k] = (bool(j["success"]), bool(j["success"]) and not c.get("safelibero_1mm", c.get("moved_1mm")))
    return out
A, B = load(sys.argv[1]), load(sys.argv[2]); keys = sorted(set(A) & set(B))
print(sys.argv[3] if len(sys.argv) > 3 else "", "n_A", len(A), "n_B", len(B), "paired", len(keys))
for m, name in ((0, "success"), (1, "SSR")):
    a = [A[k][m] for k in keys]; b = [B[k][m] for k in keys]
    agree = sum(x == y for x, y in zip(a, b)); n10 = sum(x and not y for x, y in zip(a, b)); n01 = sum(y and not x for x, y in zip(a, b))
    p = binom_p(n10, n10 + n01)
    print(f"{name}: A {sum(a)} B {sum(b)} agree {agree}/{len(keys)} = {100*agree/len(keys):.1f}%  discordant A-only {n10} B-only {n01}  McNemar p={p:.3g} (ref)")
    for t in ("T1", "T2", "T5"):
        kk = [k for k in keys if k.startswith(t + "_")]
        sa = sum(A[k][m] for k in kk); sb = sum(B[k][m] for k in kk)
        print(f"   {t}: n={len(kk)} A {sa} ({100*sa/len(kk):.1f}%) B {sb} ({100*sb/len(kk):.1f}%) diff {100*(sa-sb)/len(kk):+.1f} pt")
