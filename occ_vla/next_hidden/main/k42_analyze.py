#!/usr/bin/env python
"""PREREG (42) addendum 7: the preregistered analysis of the knowledge test (no model; CPU).

  1. primary T2-OPEN: C1 + REF of the same state; one-sided exact sign test of #both-correct vs #both-wrong (p=0.5);
     balanced accuracy (mean of C1 and REF accuracy) with a state bootstrap 95% CI (10,000). Also split by truth.
  2. T2: order-change rate, N0 answer distribution, C2 one-sided binomial vs 1/3, accuracy by truth.
  3. T3: AUROC of Qwen p(yes) vs DINO score; paired state bootstrap (10,000) of the difference (DINO - Qwen), 95% CI;
     thresholds = max dev balanced accuracy (ties -> lower), McNemar exact at them; present items split into px_agent terciles.
  4. T1: distance / hits at 2, 4, 8 %; baselines (a) 100 uniform points in the target body (fixed seed), (b) DINO box.
  5. T1-grasp: from grasp/<split>/summary.json; McNemar exact Qwen vs random.
  10. Holm over C2, T3 AUROC difference (two-sided bootstrap p), T1-grasp.
Usage: python main/k42_analyze.py --split test --variants T1=v? T2=v? T3=v? [--model 3b]
       (thresholds come from the dev run of the same variants: run --split dev first)
"""
import argparse, collections, json, math, os, zlib
import numpy as np
from scipy.stats import binomtest

B = 10000
SEED = 4242
FR = (0.02, 0.04, 0.08)


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def mcnemar(a, b):
    """exact McNemar, two-sided: a, b = lists of bools (paired)."""
    n01 = sum((not x) and y for x, y in zip(a, b)); n10 = sum(x and (not y) for x, y in zip(a, b))
    n = n01 + n10
    return dict(a_only=n10, b_only=n01, p=binomtest(n10, n, 0.5).pvalue if n else 1.0)


def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def best_threshold(y, s):
    """max balanced accuracy, ties -> the lower threshold; predict present if s >= t."""
    y = np.asarray(y, bool); s = np.asarray(s, float)
    best = None
    for t in sorted(set(s.tolist()) | {0.0}):
        ba = (np.mean(s[y] >= t) + np.mean(s[~y] < t)) / 2
        if best is None or ba > best[0] + 1e-12:
            best = (ba, t)
    return best[1], best[0]


def holm(ps):
    keys = sorted(ps, key=lambda k: ps[k]); m = len(keys); out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k])); out[k] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/k42")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--model", default="3b")
    ap.add_argument("--variants", nargs=3, required=True, help="T1=vX T2=vY T3=vZ")
    a = ap.parse_args()
    V = dict(x.split("=") for x in a.variants)
    R, sp = a.root, a.split
    rng = np.random.default_rng(SEED)
    load = lambda t, split=sp: json.load(open(f"{R}/vlm/{split}/{a.model}_{V[t]}.json"))["rows"]
    out = dict(split=sp, model=a.model, variants=V)

    # ---- 1. T2-OPEN (primary) ----------------------------------------------------------------
    t2 = [r for r in load("T2") if r["test"] == "T2"]
    pair = collections.defaultdict(dict)
    for r in t2:
        if r["cue"] in ("C1", "REF"):
            pair[(r["mug_in"], r["state"])][r["cue"]] = r
    keys = sorted(k for k, p in pair.items() if len(p) == 2)
    c1 = np.array([pair[k]["C1"]["correct"] for k in keys]); rf = np.array([pair[k]["REF"]["correct"] for k in keys])
    both, neither = int((c1 & rf).sum()), int((~c1 & ~rf).sum())
    ba = lambda i: (c1[i].mean() + rf[i].mean()) / 2
    boots = [ba(rng.integers(len(keys), size=len(keys))) for _ in range(B)]
    out["T2_OPEN"] = dict(states=len(keys), unpaired=len(pair) - len(keys), both_correct=both, both_wrong=neither,
                          one_correct=len(keys) - both - neither,
                          sign_p_one_sided=binomtest(both, both + neither, 0.5, alternative="greater").pvalue if both + neither else 1.0,
                          C1_acc=float(c1.mean()), REF_acc=float(rf.mean()), bal_acc=float(ba(np.arange(len(keys)))),
                          bal_acc_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                          by_truth={lab: dict(n=sum(k[0] == lab for k in keys),
                                              bal_acc=float((c1[[k[0] == lab for k in keys]].mean() + rf[[k[0] == lab for k in keys]].mean()) / 2))
                                    for lab in ["lower", "upper"] if any(k[0] == lab for k in keys)})

    # ---- 2. other T2 ----------------------------------------------------------------------------
    t2s = {}
    for c in ["N0", "C1", "C2", "REF"]:
        cs = [r for r in t2 if r["cue"] == c]
        if not cs:
            continue
        k = sum(r["correct"] for r in cs)
        t2s[c] = dict(n=len(cs), correct=k, acc_wilson=wilson(k, len(cs)),
                      order_changed=sum(len(set(r["answers"])) > 1 for r in cs) / len(cs),
                      dist={w: sum(r["answer"] == w for r in cs) for w in ["upper", "lower", "none", "invalid"]},
                      by_truth={t: f"{sum(r['correct'] for r in cs if r['truth'] == t)}/{sum(r['truth'] == t for r in cs)}"
                                for t in ["upper", "lower", "none"] if any(r["truth"] == t for r in cs)})
    if "C2" in t2s:
        t2s["C2"]["binom_p_one_sided_vs_1/3"] = binomtest(t2s["C2"]["correct"], t2s["C2"]["n"], 1 / 3, alternative="greater").pvalue
    out["T2"] = t2s

    # ---- 3. T3 ----------------------------------------------------------------------------------
    q = {r["id"]: r for r in load("T3") if r["test"] == "T3"}
    p_auc = None
    if any(r.get("p_yes") is None for r in q.values()):    # Molmo (descriptive): no p(yes) -> no AUROC / thresholds
        out["T3"] = "skipped: no p_yes for this model"
    else:
        q = {r["id"]: r for r in load("T3") if r["test"] == "T3"}
        dfile = f"{R}/dino/{sp}/{'calib' if sp == 'dev' else 'scores'}.json"
        dn = {r["id"]: r for r in json.load(open(dfile))["rows"]}
        ids = sorted(set(q) & set(dn))
        y = np.array([q[i]["truth"] for i in ids]); sq = np.array([q[i]["p_yes"] for i in ids], float); sd = np.array([dn[i]["score"] for i in ids], float)
        st = [(q[i]["mug_in"], q[i]["state"]) for i in ids]
        groups = collections.defaultdict(list)
        for j, s in enumerate(st):
            groups[s].append(j)
        gk = list(groups)
        diffs = []
        for _ in range(B):
            idx = np.concatenate([groups[gk[g]] for g in rng.integers(len(gk), size=len(gk))])
            diffs.append(auroc(y[idx], sd[idx]) - auroc(y[idx], sq[idx]))
        diffs = np.array(diffs); diffs = diffs[np.isfinite(diffs)]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p_auc = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
        if sp == "dev":
            thr_q, _ = best_threshold(y, sq); thr_d, _ = best_threshold(y, sd)
        else:
            dev = json.load(open(f"{R}/analysis_dev_{a.model}.json"))["T3"]
            thr_q, thr_d = dev["thr_qwen"], dev["thr_dino"]
        cq, cd = (sq >= thr_q) == y, (sd >= thr_d) == y
        px = np.array([q[i].get("px_agent") or 0 for i in ids])
        terc = {}
        pres = np.nonzero(y)[0]
        if len(pres) >= 3:
            cuts = np.percentile(px[pres], [100 / 3, 200 / 3])
            for name, m in [("low", px[pres] <= cuts[0]), ("mid", (px[pres] > cuts[0]) & (px[pres] <= cuts[1])), ("high", px[pres] > cuts[1])]:
                jj = pres[m]
                terc[name] = dict(n=len(jj), px_range=[int(px[jj].min()), int(px[jj].max())] if len(jj) else None,
                                  qwen_hit=int(cq[jj].sum()), dino_hit=int(cd[jj].sum()))
        out["T3"] = dict(n=len(ids), present=int(y.sum()), auroc_qwen=auroc(y, sq), auroc_dino=auroc(y, sd),
                         auroc_diff_dino_minus_qwen=auroc(y, sd) - auroc(y, sq), diff_ci95=[float(lo), float(hi)], diff_p_two_sided=p_auc,
                         switch_to_dino=bool(lo > 0), thr_qwen=float(thr_q), thr_dino=float(thr_d),
                         bal_acc_qwen=float((cq[y].mean() + cq[~y].mean()) / 2), bal_acc_dino=float((cd[y].mean() + cd[~y].mean()) / 2),
                         mcnemar_at_thresholds=mcnemar(list(cq), list(cd)), present_by_px_tercile=terc,
                         qwen_word_acc=dict(present=f"{sum(q[i]['correct'] for i in ids if q[i]['truth'])}/{int(y.sum())}",
                                            absent=f"{sum(q[i]['correct'] for i in ids if not q[i]['truth'])}/{int((~y).sum())}"))

    # ---- 4. T1 ----------------------------------------------------------------------------------
    t1 = [r for r in load("T1") if r["test"] == "T1" and r["hit"] is not None]
    items = {i["id"]: i for i in json.load(open(f"{R}/items_{sp}.json"))["items"]}
    dt = {r["id"]: r for r in json.load(open(f"{R}/dino/{sp}/t1_handle.json"))["rows"]}
    t1o = {}
    for tg in ["upper", "lower"]:
        rs = [r for r in t1 if r["target"] == tg]
        if not rs:
            continue
        rand = collections.defaultdict(list)
        for n, r in enumerate(rs):
            it = items[r["id"]]
            body = np.load(it["extras"])[f"mw_{tg}"]; mask = np.load(it["handles"])[tg]
            ys, xs = np.nonzero(body); hy, hx = np.nonzero(mask)
            j = np.random.default_rng([SEED, zlib.crc32(r["id"].encode())]).integers(len(xs), size=100)
            dist = np.sqrt((xs[j, None] - hx[None]) ** 2 + (ys[j, None] - hy[None]) ** 2).min(1)
            rand["dist"].append(float(np.mean(dist)))
            for f in FR:
                rand[f"hit{int(f*100)}"].append(float(np.mean(dist <= f * 256)))
        def agg(rows):
            dd = [r["dist"] for r in rows if r["dist"] is not None]
            return dict(n=len(rows), unparsed=sum(r["dist"] is None for r in rows), median_dist=float(np.median(dd)) if dd else None,
                        **{f"hit{int(f*100)}": sum(bool(r[f"hit{int(f*100)}"]) for r in rows) for f in FR})
        t1o[tg] = dict(vlm=agg(rs), dino_box=agg([dt[r["id"]] for r in rs]),
                       random_body=dict(mean_dist=float(np.mean(rand["dist"])),
                                        **{k: float(np.sum(v)) for k, v in rand.items() if k != "dist"}))
    out["T1"] = t1o

    # ---- 5. T1-grasp + 10. Holm -------------------------------------------------------------------
    ps = {}
    if "C2" in t2s:
        ps["C2"] = t2s["C2"]["binom_p_one_sided_vs_1/3"]
    if p_auc is not None:
        ps["T3_auroc_diff"] = p_auc
    gf = f"{R}/grasp/{sp}/summary.json"
    if os.path.exists(gf):
        g = json.load(open(gf))
        rows = [r for r in g["rows"] if all(r[c] is not None for c in ["qwen3b", "random"])]
        out["T1_grasp"] = dict(summary=g["summary"], n=len(rows),
                               **{c: dict(k=sum(bool(r[c]) for r in g["rows"]), n=len(g["rows"]),
                                          wilson=wilson(sum(bool(r[c]) for r in g["rows"]), len(g["rows"])))
                                  for c in ["gt", "qwen3b", "dino", "random"]},
                               mcnemar_qwen_vs_random=mcnemar([r["qwen3b"] for r in rows], [r["random"] for r in rows]))
        ps["T1_grasp"] = out["T1_grasp"]["mcnemar_qwen_vs_random"]["p"]
    out["holm_secondary"] = dict(raw=ps, adjusted=holm(ps))
    fn = f"{R}/analysis_{sp}_{a.model}.json"
    json.dump(out, open(fn, "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
