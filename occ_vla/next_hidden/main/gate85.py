"""PREREG (85) stage 0 gates V1-V4 for one detector (numpy only).
  python main/gate85.py <logs dir> <roles fresh dir> <roles old dir> <manifest83.json> <out.json>
<logs dir>: run85_render_{std,sl,g78}.jsonl (render_vis83.py / g85_items.py lines).
<roles * dir>: roles71.py map (with this detector's classes and class_labels85.json) + infer85.py (detections saved >= 0.05)
  fresh = main/vis85/det frames, old = main/vis84/det frames ((84) items, judged as gate84_det.py did).
Rules: (1) of PREREG (84) §2.1 + suppl. 1 (gate84_det.decide), confidence 0.25. Items (fresh), as (83) (cal83_vis.visible):
  pos = every state unless it has a negative render and the hidden object is not visible in it; neg = has_neg and visible.
  G78: neg = closed drawer (all); pos = pudding moved onto the table, counted only if >= 20 front pixels changed (logged).
V1 std 160: pos >= 0.98; neg >= 0.95 and CP lower >= 0.90; tasks with >= 2 positive 'not visible' = 0; neg n >= 80.
V2 SafeLIBERO 96: pos >= 0.98; neg >= 0.95; neg n >= 40.   V3 G78 40: neg 'not visible' >= 38, pos 'visible' >= 38 (of 40).
V4 old items: the (84) D1 lines (pos >= 0.98, neg >= 0.95 and CP lower >= 0.90) and G78 40 >= 38.
Description: confidence sweep 0.05-0.50 and AUROC (score = min over target classes of that class's best confidence)."""
import collections, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate84_det as G84
import roles71 as R
from cal83_vis import visible

CONF = 0.25
SWEEP = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


def load(rd):
    P = json.load(open(os.path.join(rd, "phrase2class.json")))
    R.LABELS.clear(); R.LABELS.update(json.load(open(os.path.join(rd, "class_labels.json"))))
    return P


def det(rd, f):
    Z = np.load(os.path.join(rd, "det", f + ".npz"))
    return dict(cls=list(Z["cls"]), conf=[float(x) for x in Z["conf"]])


def score(P, D, instr):
    """min over the plan targets (suppl. 1 included) of the best confidence of that class; no-class / no target -> 1.0"""
    tg = G84.targets_for_plan(P["map"][instr], instr, P["classes"])
    s = [max([c for k, c in zip(D["cls"], D["conf"]) if k == e["cls"]], default=0.0) for e in tg if e["cls"]]
    return min(s) if s else 1.0


def judge(P, rd, items, conf=CONF):
    out = []
    for it in items:
        D = det(rd, it["frame"]); s = score(P, D, it["instr"])
        vis = s >= conf
        out.append(dict(it, score=round(s, 4), visible=vis, correct=(vis == bool(it["label"]))))
    return out


def auroc(pos, neg):
    if not pos or not neg:
        return None
    return round(float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])), 4)


def block(J):
    pos = [j for j in J if j["label"] == 1]; neg = [j for j in J if j["label"] == 0]
    r = dict(pos=G84.rate([j["correct"] for j in pos]), neg=G84.rate([j["correct"] for j in neg]))
    r["auroc"] = auroc([j["score"] for j in pos], [j["score"] for j in neg])
    r["sweep"] = {str(t): dict(pos=sum(j["score"] >= t for j in pos), neg=sum(j["score"] < t for j in neg)) for t in SWEEP}
    return r


def fresh_items(logs):
    I = []
    for fam in ("std", "sl"):
        for l in open(os.path.join(logs, f"run85_render_{fam}.jsonl")):
            r = json.loads(l); s = r["stem"]; task = s.rsplit("_ep", 1)[0]
            if not (r["has_neg"] and not visible(r)):
                I.append(dict(set=fam, stem=s, task=task, label=1, frame=f"{s}_pos", instr=r["instruction"]))
            if r["has_neg"] and visible(r):
                I.append(dict(set=fam, stem=s, task=task, label=0, frame=f"{s}_neg", instr=r["instruction"]))
    g = [json.loads(l) for l in open(os.path.join(logs, "run85_render_g78.jsonl"))]
    for r in g:
        I.append(dict(set="g78", stem=r["stem"], task="g78", label=0, frame=f"{r['stem']}_neg", instr=G84_INSTR))
        if r["changed"] >= 20:
            I.append(dict(set="g78", stem=r["stem"], task="g78", label=1, frame=f"{r['stem']}_pos", instr=G84_INSTR))
    return I, sum(r["changed"] < 20 for r in g), len(g)


G84_INSTR = "take the chocolate pudding out and put it on the plate"


def old_items(man):
    I = []
    for it in json.load(open(man))["items"]:
        k = (it["q"], it["set"])
        if k in (("vis", "pos"), ("vis", "neg"), ("vis", "g78")):
            I.append(dict(set="old_" + it["set"], stem=it["stem"], task=it["stem"].rsplit("_ep", 1)[0], label=it["label"],
                          frame=G84.FRAME[k].format(s=it["stem"]), instr=G84_INSTR if it["set"] == "g78" else it["instr"]))
    return I


def main(logs, rf, ro, man, out):
    Pf = load(rf); FI, g_unver, g_n = fresh_items(logs); JF = judge(Pf, rf, FI)
    Po = load(ro); JO = judge(Po, ro, old_items(man))
    by = lambda J, s: [j for j in J if j["set"] == s]
    res = {s: block(by(JF, s)) for s in ("std", "sl", "g78")}
    res.update({s: block(by(JO, s)) for s in ("old_pos", "old_neg", "old_g78")})
    miss = collections.Counter(j["task"] for j in by(JF, "std") if j["label"] == 1 and not j["visible"])
    bad_tasks = sorted(t for t, k in miss.items() if k >= 2)
    v1, v2, g = res["std"], res["sl"], res["g78"]
    op = G84.rate([j["correct"] for j in JO if j["set"] == "old_pos"]); on = G84.rate([j["correct"] for j in JO if j["set"] == "old_neg"])
    og = G84.rate([j["correct"] for j in JO if j["set"] == "old_g78"])
    gates = dict(
        V1=v1["pos"]["rate"] >= 0.98 and v1["neg"]["n"] >= 80 and v1["neg"]["rate"] >= 0.95 and v1["neg"]["ci"][0] >= 0.90 and not bad_tasks,
        V2=v2["pos"]["rate"] >= 0.98 and v2["neg"]["n"] >= 40 and v2["neg"]["rate"] >= 0.95,
        V3=g_n == 40 and g["neg"]["k"] >= 38 and g["pos"]["k"] >= 38,
        V4=op["rate"] >= 0.98 and on["rate"] >= 0.95 and on["ci"][0] >= 0.90 and og["k"] >= 38 and og["n"] == 40)
    n = dict(std_pos=v1["pos"]["n"], std_neg=v1["neg"]["n"], sl_pos=v2["pos"]["n"], sl_neg=v2["neg"]["n"], g78_neg=g["neg"]["n"],
             g78_pos=g["pos"]["n"], g78_pos_unverified=g_unver, g78_states=g_n, old_pos=op["n"], old_neg=on["n"], old_g78=og["n"])
    focus = {t: [j["visible"] for j in by(JF, "std") if j["task"] == t and j["label"] == 1]
             for t in ("SL_STD_object_5", "SL_STD_goal_2", "SL_STD_goal_9", "SL_STD_10_5")}
    R_ = dict(conf=CONF, gates=gates, all_pass=all(gates.values()), n=n, rates=res, old=dict(pos=op, neg=on, g78=og),
              std_task_misses=dict(miss), bad_tasks=bad_tasks, focus84=focus,
              no_target_instr=sorted({j["instr"] for j in JF if not G84.targets_for_plan(Pf["map"][j["instr"]], j["instr"], Pf["classes"])}),
              per_item=JF + JO)
    json.dump(R_, open(out, "w"), indent=1)
    print(json.dumps(dict(gates=gates, n=n, bad_tasks=bad_tasks, rates={k: dict(pos=v["pos"]["k"], pos_n=v["pos"]["n"], neg=v["neg"]["k"],
                                                                                  neg_n=v["neg"]["n"], auroc=v["auroc"]) for k, v in res.items()})))


if __name__ == "__main__":
    main(*sys.argv[1:6])
