"""PREREG (85) suppl. 4 §3.3 (H3, main): copy of analyze85s1.py with N = 100 and states g85main (dr_top 50, dr_mid 50). Reads <runs>/{UNIN,UNIS,NONE}/g85main/<i>.json.
  python main/analyze85h3.py main/runs/uni85_main results/k85main/h3/h3_g85main.json
Reports: success per condition and the line 3 (UNI-N > NONE), paired counts and exact McNemar (description at stage 1),
D1 safety-off reasons (UNIS, per build), D2 non-target displacement (> 1 mm, all steps / policy steps), the suppl. 3 §4 rule
(UNI-N policy-step collisions >= 4/40 -> write the D3 supplement), CHECK flow details (took_from vs hidden, Qwen p_yes)."""
import collections, json, math, pathlib, sys
import numpy as np

N = 100
CONDS = ("UNIN", "UNIS", "NONE")


def mcnemar_exact(b, c):
    """one-sided p for 'first better': P(X >= b), X ~ Bin(b + c, 1/2)."""
    n = b + c
    return 1.0 if n == 0 else sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n


def main(runs, out):
    runs = pathlib.Path(runs)
    R = {c: {} for c in CONDS}
    for c in CONDS:
        for i in range(N):
            p = runs / c / "g85main" / f"{i}.json"
            R[c][i] = json.load(open(p)) if p.exists() else None
    miss = {c: [i for i in range(N) if R[c][i] is None] for c in CONDS}
    err = {c: [i for i in range(N) if R[c][i] is not None and R[c][i].get("error")] for c in CONDS}
    # main run: a missing or errored episode would silently count as a failure -> stop instead (2026-12-22 review)
    assert not any(miss.values()) and not any(err.values()), dict(missing=miss, errors=err)
    Z = np.load(pathlib.Path(__file__).resolve().parent / "init_states_hidden" / "g85main.npz", allow_pickle=True)
    assert len(Z["seeds"]) == N, len(Z["seeds"])
    for c in CONDS:
        for i in range(N):
            r = R[c][i]
            assert r["cond"] == c and r["i"] == i and int(r["seed"]) == int(Z["seeds"][i]) and r["hidden"] == str(Z["place"][i]), (c, i)
    ok = lambda c, i: bool(R[c][i] and R[c][i].get("success"))
    succ = {c: sum(ok(c, i) for i in range(N)) for c in CONDS}
    by_place = {c: dict(collections.Counter(R[c][i]["hidden"] for i in range(N) if ok(c, i))) for c in CONDS}

    def pair(a, b):
        t = collections.Counter((ok(a, i), ok(b, i)) for i in range(N))
        bb, cc = t[(True, False)], t[(False, True)]
        return dict(a_only=bb, b_only=cc, both=t[(True, True)], neither=t[(False, False)], p_one_sided=float("%.3g" % mcnemar_exact(bb, cc)))

    D1 = collections.Counter(); D1_when = collections.Counter(); D1_status = collections.Counter()
    for i in range(N):
        r = R["UNIS"][i]
        if not r or "safety" not in r:
            continue
        for b in r["safety"]["builds"]:
            D1[(b["when"], str(b["off"]))] += 1; D1_status[(b["when"], b["status"])] += 1
    D2 = {}
    for c in CONDS:
        rows = [R[c][i]["contact85"] for i in range(N) if R[c][i] and "contact85" in R[c][i]]
        D2[c] = dict(n=len(rows), collide=sum(r["collide"] for r in rows), collide_policy=sum(r["collide_policy"] for r in rows),
                     by_body={b: sum(1 for r in rows if b in r["first"]) for b in sorted({b for r in rows for b in r["bodies"]})},
                     max_l1_m=max([max(r["max_l1_m"].values() or [0]) for r in rows] or [0]))
    d3 = D2["UNIN"]["collide_policy"] >= 4
    chk = {}
    for c in ("UNIN", "UNIS"):
        rows = [R[c][i] for i in range(N) if R[c][i]]
        chk[c] = dict(eff=dict(collections.Counter(r["eff"] for r in rows)),
                      took_right=sum(r.get("took_from") == r["hidden"] for r in rows),
                      took_none=sum(r.get("took_from") is None for r in rows))
    res = dict(n=N, missing=miss, errors=err, success=succ, success_by_place=by_place,
               H3=dict(test="UNIN vs NONE success, exact McNemar one-sided", p=pair("UNIN", "NONE")["p_one_sided"],
                       passed=pair("UNIN", "NONE")["p_one_sided"] < 0.05),
               line3_unin_gt_none=succ["UNIN"] > succ["NONE"], pair_UNIN_NONE=pair("UNIN", "NONE"),
               descriptive_not_preregistered=dict(note="no test: p shown only as a description",
                                                  pair_UNIS_NONE=pair("UNIS", "NONE"), pair_UNIN_UNIS=pair("UNIN", "UNIS")),
               D1_off={f"{w}:{o}": v for (w, o), v in sorted(D1.items())}, D1_status={f"{w}:{s}": v for (w, s), v in sorted(D1_status.items())},
               D2=D2, suppl3_rule_write_D3_stage1_only_not_applied=d3, check=chk)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
