"""PREREG (85) suppl. 1: V1 only, on NEW std states, with the suppl. 1 target rule (main/targets85s1.py), detector M.
  python main/gate85_v1b.py <std jsonl (new)> <roles new> <std jsonl (stage 0)> <roles stage 0 fresh> <roles old> <manifest83.json> <out.json>
Gate: new 160 only. Description (not a gate): stage 0's 160 and the (84) old items re-scored with the same rule."""
import collections, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate84_det as G84
import gate85 as G
import targets85s1 as T
from cal83_vis import visible


def score(P, D, instr):
    tg = T.targets_s1(P["map"][instr], instr, P["classes"])
    s = [max([c for k, c in zip(D["cls"], D["conf"]) if k in e["alts"]], default=0.0) for e in tg if e["alts"]]
    return min(s) if s else 1.0


G.score = score   # judge() calls G.score


def std_items(jsonl):
    I = []
    for l in open(jsonl):
        r = json.loads(l); s = r["stem"]; task = s.rsplit("_ep", 1)[0]
        if not (r["has_neg"] and not visible(r)):
            I.append(dict(set="std", stem=s, task=task, label=1, frame=f"{s}_pos", instr=r["instruction"]))
        if r["has_neg"] and visible(r):
            I.append(dict(set="std", stem=s, task=task, label=0, frame=f"{s}_neg", instr=r["instruction"]))
    return I, sum(1 for _ in open(jsonl))


def v1(J):
    b = G.block(J)
    miss = collections.Counter(j["task"] for j in J if j["label"] == 1 and not j["visible"])
    bad = sorted(t for t, k in miss.items() if k >= 2)
    ok = b["pos"]["rate"] >= 0.98 and b["neg"]["n"] >= 80 and b["neg"]["rate"] >= 0.95 and b["neg"]["ci"][0] >= 0.90 and not bad
    return ok, b, dict(miss), bad


def main(jn, rn, j0, r0, ro, man, out):
    Pn = G.load(rn); In, nn = std_items(jn); Jn = G.judge(Pn, rn, In)
    ok, b, miss, bad = v1(Jn)
    P0 = G.load(r0); I0, _ = std_items(j0); J0 = G.judge(P0, r0, I0); _, b0, m0, bad0 = v1(J0)
    Po = G.load(ro); Jo = G.judge(Po, ro, [i for i in G.old_items(man) if i["set"] in ("old_pos", "old_neg")])
    old = {s: G84.rate([j["correct"] for j in Jo if j["set"] == s]) for s in ("old_pos", "old_neg")}
    tg = {i: T.targets_s1(Pn["map"][i], i, Pn["classes"]) for i in sorted({j["instr"] for j in Jn})}
    R_ = dict(conf=G.CONF, V1=ok, n_states=nn, v1=b, task_misses=miss, bad_tasks=bad,
              errors=[j for j in Jn if not j["correct"]],
              suppl1_targets={i: t for i, t in tg.items() if not Pn["map"][i]["targets"]},
              description=dict(stage0_160=dict(rates=b0, task_misses=m0, bad_tasks=bad0,
                                                errors=[j for j in J0 if not j["correct"]]),
                               old=old, old_errors=[j for j in Jo if not j["correct"]]),
              per_item=Jn)
    json.dump(R_, open(out, "w"), indent=1)
    print(json.dumps(dict(V1=ok, n_states=nn, pos=(b["pos"]["k"], b["pos"]["n"]), neg=(b["neg"]["k"], b["neg"]["n"]),
                          neg_ci=b["neg"]["ci"], bad_tasks=bad, n_errors=len(R_["errors"]),
                          stage0=dict(pos=(b0["pos"]["k"], b0["pos"]["n"]), neg=(b0["neg"]["k"], b0["neg"]["n"])),
                          old={k: (v["k"], v["n"]) for k, v in old.items()})))


if __name__ == "__main__":
    main(*sys.argv[1:8])
