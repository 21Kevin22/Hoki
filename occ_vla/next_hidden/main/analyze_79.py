"""PREREG (79): requirement 2 on plain LIBERO -- the preregistered analysis only.
Main (one test): paired success difference d = CQBG-R - C0 over ALL pairs (expected 2,000; episodes where CQBG-R turned
itself off are included). b = CQBG-R only success, c = C0 only success, n pairs:
    d = (b - c) / n,  SE = sqrt((b + c) - (b - c)^2 / n) / n,  95 % Wald interval d +- 1.96 SE.
    "does not lower" holds iff the lower end > -0.05.
Description (no test): exact McNemar p (two-sided), success by suite / task and their differences, the share of CQBG-R
episodes where the layer worked and the off reasons (by task), the same difference / interval on the pairs where the layer
worked, guided re-samples, share of episodes that moved an unrelated object > 1 mm (collision.moved_1mm), missing / error
episodes.
Usage: python main/analyze_79.py --c0 main/runs/C0_run79 --r main/runs/CQBGRGT_run79 --out results/k79 [--expect 2000]
       python main/analyze_79.py --selftest
numpy / stdlib only."""
import argparse, collections, glob, json, math, os, re, sys

MARGIN = -0.05
STEM = re.compile(r"^SL_STD_(spatial|object|goal|10)_(\d)_ep(\d\d)$")
SUITES = ("spatial", "object", "goal", "10")


def paired(pairs):
    """pairs: list of (c0_success, r_success) -> dict with the main numbers."""
    n = len(pairs)
    b = sum(1 for c0, r in pairs if r and not c0)
    c = sum(1 for c0, r in pairs if c0 and not r)
    if n == 0:
        return dict(n=0)
    d = (b - c) / n
    se = math.sqrt(max((b + c) - (b - c) ** 2 / n, 0.0)) / n
    return dict(n=n, c0=sum(p[0] for p in pairs) / n, r=sum(p[1] for p in pairs) / n, b=b, c=c, d=d, se=se,
                lo=d - 1.96 * se, hi=d + 1.96 * se, mcnemar_p=mcnemar_exact(b, c))


def mcnemar_exact(b, c):
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m
    return min(1.0, 2 * tail)


def load(d):
    out, bad = {}, []
    for f in sorted(glob.glob(os.path.join(d, "SL_STD_*.json"))):
        s = os.path.basename(f)[:-5]
        if not STEM.match(s):
            bad.append((s, "name")); continue
        try:
            j = json.load(open(f))
        except Exception as e:                          # noqa: BLE001
            bad.append((s, f"unreadable {e}")); continue
        if j.get("check_only"):
            bad.append((s, "check_only")); continue
        out[s] = j
    return out, bad


def analyze(c0dir, rdir, expect):
    A, badA = load(c0dir)
    B, badB = load(rdir)
    stems = sorted(set(A) | set(B))
    both = [s for s in stems if s in A and s in B]
    res = dict(c0_dir=c0dir, r_dir=rdir, expect=expect, n_c0=len(A), n_r=len(B), n_pairs=len(both),
               only_c0=sorted(set(A) - set(B)), only_r=sorted(set(B) - set(A)), bad=badA + badB)
    pr = lambda ss: [(bool(A[s]["success"]), bool(B[s]["success"])) for s in ss]
    res["main"] = paired(pr(both))
    res["main"]["holds"] = res["main"].get("n", 0) > 0 and res["main"]["lo"] > MARGIN
    res["complete"] = len(both) == expect and not res["bad"]
    off = lambda s: (B[s].get("r59") or {}).get("off", "no_r59")
    on = [s for s in both if off(s) is None]
    res["on_share"] = len(on) / len(both) if both else None
    res["off_reasons"] = dict(collections.Counter(str(off(s)) for s in both))
    res["on_subset"] = paired(pr(on))
    key = lambda s: "%s_%s" % STEM.match(s).groups()[:2]
    res["by_suite"] = {su: paired(pr([s for s in both if STEM.match(s).group(1) == su])) for su in SUITES}
    tasks = sorted({key(s) for s in both}, key=lambda k: (SUITES.index(k.rsplit("_", 1)[0]), int(k.rsplit("_", 1)[1])))
    res["by_task"] = {}
    for t in tasks:
        ss = [s for s in both if key(s) == t]
        p = paired(pr(ss))
        res["by_task"][t] = dict(n=p["n"], c0=p["c0"], r=p["r"], d=p["d"], b=p["b"], c=p["c"],
                                 on=sum(off(s) is None for s in ss), off=dict(collections.Counter(str(off(s)) for s in ss if off(s) is not None)))
    g = [(B[s].get("guided") or {}).get("n", 0) for s in on]
    res["guided_on"] = dict(n_eps=len(g), mean=(sum(g) / len(g)) if g else None, eps_with_any=sum(x > 0 for x in g))
    mv = lambda D: sum(bool((D[s].get("collision") or {}).get("moved_1mm")) for s in both) / len(both) if both else None
    res["moved_1mm"] = dict(c0=mv(A), r=mv(B))
    return res


def fmt(res):
    m = res["main"]; L = []
    pc = lambda x: "nan" if x is None else f"{100 * x:.1f}"
    L.append(f"pairs {res['n_pairs']} (expected {res['expect']}); complete={res['complete']}; only C0 {len(res['only_c0'])}, only CQBG-R {len(res['only_r'])}, bad {len(res['bad'])}")
    if m.get("n"):
        L.append(f"MAIN: success C0 {pc(m['c0'])} / CQBG-R {pc(m['r'])}; d = {100 * m['d']:+.2f} pt [{100 * m['lo']:+.2f}, {100 * m['hi']:+.2f}]"
                 f"; b {m['b']} c {m['c']}; lower > -5 pt: {'HOLDS' if m['holds'] else 'does NOT hold'}; McNemar exact p = {m['mcnemar_p']:.3g}")
    L.append(f"layer worked in {pc(res['on_share'])} % of CQBG-R episodes; reasons {res['off_reasons']}")
    o = res["on_subset"]
    if o.get("n"):
        L.append(f"(description) pairs where the layer worked: n {o['n']}, C0 {pc(o['c0'])} / CQBG-R {pc(o['r'])}, d {100 * o['d']:+.2f} [{100 * o['lo']:+.2f}, {100 * o['hi']:+.2f}]")
    for su, p in res["by_suite"].items():
        if p.get("n"):
            L.append(f"  {su:8s} n {p['n']:4d}  C0 {pc(p['c0']):>5s}  CQBG-R {pc(p['r']):>5s}  d {100 * p['d']:+6.1f} [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}]")
    L.append("by task: n, C0, CQBG-R, d (pt), layer on / n, off reasons")
    for t, p in res["by_task"].items():
        L.append(f"  {t:10s} {p['n']:3d}  {pc(p['c0']):>5s}  {pc(p['r']):>5s}  {100 * p['d']:+6.1f}  {p['on']}/{p['n']}  {p['off'] or ''}")
    L.append(f"guided (layer-on episodes): {res['guided_on']}; moved >1 mm: C0 {pc(res['moved_1mm']['c0'])} / CQBG-R {pc(res['moved_1mm']['r'])}")
    return "\n".join(L)


def selftest():
    import tempfile
    # 1. formula against a hand calculation: n = 2000, b = 30, c = 50 -> d = -0.01, SE = sqrt(80 - 400/2000)/2000
    p = paired([(0, 1)] * 30 + [(1, 0)] * 50 + [(1, 1)] * 1500 + [(0, 0)] * 420)
    se = math.sqrt(80 - 400 / 2000) / 2000
    assert p["n"] == 2000 and p["b"] == 30 and p["c"] == 50 and abs(p["d"] + 0.01) < 1e-12 and abs(p["se"] - se) < 1e-12
    assert abs(p["lo"] - (-0.01 - 1.96 * se)) < 1e-12 and abs(p["c0"] - 0.775) < 1e-12 and abs(p["r"] - 0.765) < 1e-12
    # 2. exact McNemar: b = 0, c = 5 -> 2 * 0.5^5 = 0.0625; b = c -> 1; b = 2, c = 8 -> 2 * (1 + 10 + 45) / 1024
    assert abs(mcnemar_exact(0, 5) - 0.0625) < 1e-12 and mcnemar_exact(4, 4) == 1.0
    assert abs(mcnemar_exact(2, 8) - 2 * 56 / 1024) < 1e-12
    # 3. the decision at the margin: lower end exactly above / below -5 pt
    hold = paired([(1, 0)] * 40 + [(1, 1)] * 1960); fail = paired([(1, 0)] * 140 + [(1, 1)] * 1860)
    assert hold["lo"] > MARGIN and fail["lo"] < MARGIN
    # 4. end to end on synthetic run files, with the layer off in some pairs, a missing pair and a check-only file
    with tempfile.TemporaryDirectory() as T:
        a, r = os.path.join(T, "a"), os.path.join(T, "r"); os.makedirs(a); os.makedirs(r)
        k = 0
        for su in SUITES:
            for t in range(2):
                for e in range(5):
                    s = f"SL_STD_{su}_{t}_ep{e:02d}"; k += 1
                    json.dump(dict(success=True, collision=dict(moved_1mm=False)), open(os.path.join(a, s + ".json"), "w"))
                    off = "roles" if su == "goal" else None
                    ok = not (su == "spatial" and t == 0 and e < 3)          # 3 pairs lost by CQBG-R
                    json.dump(dict(success=ok, r59=dict(off=off), guided=dict(n=0 if off else 4),
                                   collision=dict(moved_1mm=(su == "10"))), open(os.path.join(r, s + ".json"), "w"))
        os.remove(os.path.join(r, "SL_STD_object_1_ep04.json"))
        json.dump(dict(check_only=True, success=False), open(os.path.join(r, "SL_STD_object_1_ep04.json"), "w"))
        res = analyze(a, r, 40)
        assert res["n_pairs"] == 39 and not res["complete"] and res["only_c0"] == ["SL_STD_object_1_ep04"]
        assert res["main"]["c"] == 3 and res["main"]["b"] == 0 and abs(res["main"]["d"] + 3 / 39) < 1e-12
        assert res["off_reasons"] == {"roles": 10, "None": 29} and res["on_subset"]["n"] == 29 and res["on_subset"]["c"] == 3
        assert res["by_task"]["spatial_0"]["d"] == -0.6 and res["by_task"]["goal_0"]["on"] == 0
        assert res["guided_on"]["mean"] == 4 and abs(res["moved_1mm"]["r"] - 10 / 39) < 1e-12
        fmt(res)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c0"); ap.add_argument("--r"); ap.add_argument("--out"); ap.add_argument("--expect", type=int, default=2000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    res = analyze(a.c0, a.r, a.expect)
    txt = fmt(res)
    print(txt)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(res, open(os.path.join(a.out, "analyze79.json"), "w"), indent=1)
        open(os.path.join(a.out, "analyze79.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
