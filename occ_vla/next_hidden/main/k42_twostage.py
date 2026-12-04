#!/usr/bin/env python
"""PREREG (42) addendum 8 item 1: T2 in two steps (no VLM reasoning step).

For every opened frame: p(yes) from the T3 primary prompt (v2, Qwen-3B) -> answer = the opened microwave if
p(yes) >= the addendum-7 dev threshold, else the other one. Truth = the microwave with the mug (= T2-OPEN truth).
Primary: C1 (opened the empty one) + REF (opened the mug's one) of the same hidden state are paired; one-sided exact
sign test of #both-correct vs #both-wrong (p=0.5, p<0.05). Balanced accuracy with a state bootstrap 95% CI (10,000).
Secondary (descriptive here): per-frame McNemar against the one-question T2-OPEN answer (v5) on the same frames.
Usage: python main/k42_twostage.py --split fresh   (primary; scored once)   /  --split test  (descriptive)
"""
import argparse, collections, json
import numpy as np
from scipy.stats import binomtest

THR = 0.04742587654349034      # addendum 7 (dev), fixed in PREREG_main.md
OTHER = {"upper": "lower", "lower": "upper"}
B, SEED = 10000, 4242


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/k42")
    ap.add_argument("--split", default="fresh", choices=["dev", "test", "fresh"])
    a = ap.parse_args()
    R = a.root
    t3 = [r for r in json.load(open(f"{R}/vlm/{a.split}/3b_v2.json"))["rows"] if r["test"] == "T3"]
    t2 = {(r["mug_in"], r["state"], r["cue"]): r for r in json.load(open(f"{R}/vlm/{a.split}/3b_v5.json"))["rows"]
          if r["test"] == "T2" and r["cue"] in ("C1", "REF")}
    pair = collections.defaultdict(dict)
    frames = []
    for r in t3:
        opened = r["opened"]
        pred = opened if r["p_yes"] >= THR else OTHER[opened]
        cue = "REF" if r["truth"] else "C1"
        ok = pred == r["mug_in"]
        pair[(r["mug_in"], r["state"])][cue] = ok
        one = t2.get((r["mug_in"], r["state"], cue))
        frames.append((ok, one["correct"] if one else None))
    keys = sorted(k for k, p in pair.items() if len(p) == 2)
    c1 = np.array([pair[k]["C1"] for k in keys]); rf = np.array([pair[k]["REF"] for k in keys])
    both, neither = int((c1 & rf).sum()), int((~c1 & ~rf).sum())
    rng = np.random.default_rng(SEED)
    ba = lambda i: (c1[i].mean() + rf[i].mean()) / 2
    boots = [ba(rng.integers(len(keys), size=len(keys))) for _ in range(B)]
    fr = [(x, y) for x, y in frames if y is not None]
    n10 = sum(x and not y for x, y in fr); n01 = sum(y and not x for x, y in fr)
    out = dict(split=a.split, threshold=THR, states=len(keys), unpaired=len(pair) - len(keys),
               both_correct=both, both_wrong=neither, one_correct=len(keys) - both - neither,
               sign_p_one_sided=binomtest(both, both + neither, 0.5, alternative="greater").pvalue if both + neither else 1.0,
               C1_acc=float(c1.mean()), REF_acc=float(rf.mean()), bal_acc=float(ba(np.arange(len(keys)))),
               bal_acc_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
               by_truth={lab: float((c1[[k[0] == lab for k in keys]].mean() + rf[[k[0] == lab for k in keys]].mean()) / 2)
                         for lab in ["lower", "upper"] if any(k[0] == lab for k in keys)},
               vs_one_question_v5=dict(frames=len(fr), twostep_only=n10, onequestion_only=n01,
                                       mcnemar_p=binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0))
    json.dump(out, open(f"{R}/twostage_{a.split}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
