"""(78) stage A analysis. Draft v3 drafts/PREREG_78_split_hidden_draft.md, section 仮説. NOT frozen yet.
Inputs:
  --vlm    results/stageA78_<model>_new.jsonl (main/stageA78_vlm.py)
  --human  JSON list of answer sheets exported from the survey Artifact: [{"answers": {object: 0..100 microwave}}, ...]
Kevin 2026-12-17 "小さくする案で固定してください": primary = P2 and P3 only (Holm over the two, alpha 0.05), new 20 objects,
Qwen2.5-VL-3B. P1 is descriptive (computed the same way, p reported for reference, not in Holm). 3-5 human raters.
  s(o) = logit(max_mw p_yes) - logit(max_dr p_yes), presentation fronts, no cue, p_yes averaged over the 3 states first.
  h(o) = mean human microwave points.
  P1 (descriptive): Spearman rho(s, h), one-sided permutation p, 20,000 permutations, seed 0.
  P2: r_non(o) = share of the 20 (A, B) pairs, both container orders averaged, with p_yes(A) > p_yes(B); median > 0.5,
      one-sided sign test, r = 0.5 dropped.
  P3: r_ovl(o) - r_non(o) > 0, one-sided Wilcoxon signed-rank, exact over all 2^n sign flips (zeros dropped, mid-ranks).
  Human agreement ICC(2,k) (descriptive). P2/P3 do not use the human answers; --human may be omitted.
Descriptive: per-container mean p_yes, P2 wins split by A, mc shares per presentation.
  python main/stageA78_analysis.py --vlm ... --human ... [--out results/stageA78_analysis.json]
  python main/stageA78_analysis.py --selftest     (synthetic data, checks the tests)"""
import argparse, itertools, json, math
import numpy as np

MW, DR = ["mw_up", "mw_lo"], ["dr_top", "dr_mid", "dr_bot"]
CONT = MW + DR
logit = lambda p: math.log(p / (1 - p))


def load_vlm(path):
    return [json.loads(l) for l in open(path)]


def s_scores(rows, view="fronts"):
    acc = {}
    for r in rows:
        k = r["key"]
        if k[0] == "pres" and k[2] == view:
            acc.setdefault(k[1], {}).setdefault(k[4], []).append(r["p_yes"])
    s = {}
    for o, d in acc.items():
        m = {c: float(np.mean(v)) for c, v in d.items()}
        s[o] = logit(max(m[c] for c in MW)) - logit(max(m[c] for c in DR))
    return s


def r_scores(rows, ver):
    acc = {}
    for r in rows:
        k = r["key"]
        if k[0] == "graph" and k[2] == ver:
            acc.setdefault(k[1], {}).setdefault(k[3], {}).setdefault(k[5], []).append(r["p_yes"])
    out, by_a = {}, {}
    for o, pairs in acc.items():
        wins = []
        for ab, d in pairs.items():
            A, B = ab.split("|")
            w = float(np.mean(d[A]) > np.mean(d[B])); wins.append(w)
            by_a.setdefault(A, []).append(w)
        out[o] = float(np.mean(wins))
    return out, {a: f"{int(sum(v))}/{len(v)}" for a, v in by_a.items()}


def rank(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x))
    r[o] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        i = x == v; r[i] = r[i].mean()
    return r


def spearman_perm(x, y, n=20000, seed=0):
    rx, ry = rank(x), rank(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n)])
    return rho, float((1 + np.sum(null >= rho - 1e-12)) / (n + 1))


def sign_test(r):
    r = np.asarray(r, float); pos = int(np.sum(r > 0.5)); n = int(np.sum(r != 0.5))
    p = sum(math.comb(n, k) for k in range(pos, n + 1)) / 2 ** n if n else 1.0
    return pos, n, float(p)


def wilcoxon_exact(d):
    d = np.asarray(d, float); d = d[d != 0]; n = len(d)
    if n == 0:
        return 0.0, 0, 1.0
    rk = rank(np.abs(d)); w = float(rk[d > 0].sum())
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)   # n <= 20: 1M x 20
    null = signs @ rk
    return w, n, float(np.mean(null >= w - 1e-9))


def icc2k(M):
    """M: objects x raters (complete). ICC(2,k), two-way random, absolute agreement, average of k raters."""
    M = np.asarray(M, float); n, k = M.shape; g = M.mean()
    msr = k * np.sum((M.mean(1) - g) ** 2) / (n - 1)
    msc = n * np.sum((M.mean(0) - g) ** 2) / (k - 1)
    sse = np.sum((M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + g) ** 2)
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (msc - mse) / n))


def holm(ps):
    order = sorted(ps, key=ps.get); m = len(ps); out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k])); out[k] = run
    return out


def analyse(rows, sheets, objects):
    s = s_scores(rows)
    if sheets:
        H = np.array([[sh["answers"][o] for sh in sheets] for o in objects], float)
        h = H.mean(1); icc = icc2k(H) if H.shape[1] > 1 else float("nan")
        rho, p1 = spearman_perm([s[o] for o in objects], h)
    else:
        H = np.zeros((len(objects), 0)); h = np.full(len(objects), np.nan); icc = rho = p1 = float("nan")
    rn, by_a_non = r_scores(rows, "non"); ro, by_a_ovl = r_scores(rows, "ovl")
    pos, n2, p2 = sign_test([rn[o] for o in objects])
    w, n3, p3 = wilcoxon_exact([ro[o] - rn[o] for o in objects])
    ph = holm({"P2": p2, "P3": p3})
    desc = {"mean_p_yes_by_container": {}, "mc_share": {}}
    for view in ("text", "fronts", "orig"):
        desc["mean_p_yes_by_container"][view] = {c: round(float(np.mean([r["p_yes"] for r in rows
                                                 if r["key"][0] == "pres" and r["key"][2] == view and r["key"][4] == c
                                                 and r["key"][1] in objects])), 4) for c in CONT}
        sh = {"m": [], "d": [], "t": []}
        for r in rows:
            k = r["key"]
            if k[0] == "mc" and k[2] == view and k[1] in objects:
                z = sum(r["probs"].values())
                for letter, opt in zip("abc", k[4]):
                    sh[opt].append(r["probs"][letter] / z)
        desc["mc_share"][view] = {o: round(float(np.mean(v)), 4) for o, v in sh.items() if v}
    return {"n_objects": len(objects), "n_raters": int(H.shape[1]), "icc2k": icc,
            "P1_descriptive": {"rho": rho, "p_ref": p1},
            "P2": {"median_r_non": float(np.median([rn[o] for o in objects])), "above": pos, "n": n2, "p": p2, "p_holm": ph["P2"]},
            "P3": {"W_plus": w, "n": n3, "p": p3, "p_holm": ph["P3"], "median_diff": float(np.median([ro[o] - rn[o] for o in objects]))},
            "per_object": {o: {"s": s[o], "h": float(h[i]), "r_non": rn[o], "r_ovl": ro[o]} for i, o in enumerate(objects)},
            "descriptive": {**desc, "P2_wins_by_A_non": by_a_non, "P2_wins_by_A_ovl": by_a_ovl}}


def synth(seed, sem, word, n_rat=8):
    """Fake VLM rows + human sheets. sem: weight of the human mw-leaning in s and r_non; word: extra boost of ovl."""
    rng = np.random.default_rng(seed); objs = [f"obj{i}" for i in range(20)]
    h = {o: float(np.clip(80 - 60 * (i >= 10) + rng.normal(0, 10), 0, 100)) for i, o in enumerate(objs)}
    sheets = [{"answers": {o: float(np.clip(h[o] + rng.normal(0, 12), 0, 100)) for o in objs}} for _ in range(n_rat)]
    sig = lambda z: 1 / (1 + math.exp(-z)); rows = []
    for o in objs:
        lean = (h[o] - 50) / 25
        for view in ("text", "fronts", "orig"):
            for k in range(1 if view == "text" else 3):
                for c in CONT:
                    z = -1.0 + (sem * lean if c in MW else -sem * lean) + (0.8 if c in DR else 0) + rng.normal(0, 0.3)
                    rows.append({"key": ["pres", o, view, k, c], "p_yes": sig(z)})
                for perm in itertools.permutations("mdt"):
                    p = rng.dirichlet([1, 3, 2]); rows.append({"key": ["mc", o, view, k, "".join(perm)], "probs": dict(zip("abc", p))})
        for ver in ("non", "ovl"):
            for A in CONT:
                for B in CONT:
                    if A == B:
                        continue
                    for on in ("fwd", "rev"):
                        for c in CONT:
                            z = -1.5 + (0.3 * sem + (word if ver == "ovl" else 0)) * (c == A) + rng.normal(0, 0.5)
                            rows.append({"key": ["graph", o, ver, f"{A}|{B}", on, c], "p_yes": sig(z)})
    return rows, sheets, objs


def selftest():
    a = analyse(*synth(1, sem=1.0, word=1.5, n_rat=4))
    assert a["P1_descriptive"]["rho"] > 0.5 and a["P1_descriptive"]["p_ref"] < 0.01 and a["icc2k"] > 0.7, a["P1_descriptive"]
    assert a["P2"]["p"] < 0.01 and a["P3"]["p"] < 0.01, (a["P2"], a["P3"])
    b = analyse(*synth(2, sem=0.0, word=0.0))
    assert b["P1_descriptive"]["p_ref"] > 0.05 and b["P2"]["p"] > 0.05 and b["P3"]["p"] > 0.05, (b["P1_descriptive"], b["P2"], b["P3"])
    # exact tests against hand / known values
    assert abs(wilcoxon_exact([1, 2, 3])[2] - 1 / 8) < 1e-12 and sign_test([1, 1, 1, 0.5, 0])[:2] == (3, 4)
    assert abs(sign_test([1] * 5)[2] - 1 / 32) < 1e-12
    M = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]])
    assert abs(icc2k(M) - 0.6200) < 1e-3, icc2k(M)            # Shrout & Fleiss 1979 example, ICC(2,k) = 0.62
    c = analyse(synth(1, sem=1.0, word=1.5)[0], [], synth(1, sem=1.0, word=1.5)[2])   # no human answers: P2/P3 still run
    assert c["P2"]["p"] == a["P2"]["p"] and c["P3"]["p"] == a["P3"]["p"]
    print("selftest ok:", {k: round(a[k]["p"], 4) for k in ("P2", "P3")}, {k: round(b[k]["p"], 4) for k in ("P2", "P3")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm"); ap.add_argument("--human"); ap.add_argument("--out"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        rows = load_vlm(a.vlm); sheets = json.load(open(a.human)) if a.human else []
        objects = sorted({r["key"][1] for r in rows if r["key"][0] == "graph"})
        assert len(objects) == 20, len(objects)
        res = analyse(rows, sheets, objects)
        print(json.dumps({k: res[k] for k in ("n_raters", "icc2k", "P2", "P3", "P1_descriptive")}, indent=1))
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
