"""PREREG (83) stage 0 (+ suppl. 1): calibrate the plan head (gate 1) and the hazard gate (gate 2), check gate 3 and the single
threshold, all without a policy, own states only.
  manifest <vis83 dir> <logs dir> <out.json>   (dlsta; reads run83_render_{std,dev}.jsonl, run83_renderobs.jsonl)
        items: id, set, label, split (state index parity: even = fit, odd = check), question kind, name / instruction, images.
          vis  pos  label 1 : every state's pos pair (std 200 + dev 96). A pos whose hidden object is not visible is dropped
                              (counted); states without a neg (no true negative) stay as positives (counted as unverified).
                              Visible (fixed before any Qwen call) = in some view, changed - restored >= 50 pixels (the render
                              wobble of a few scenes reaches ~500 px in one view, e.g. SL_long_3_I_ep02's obstacle: 11 / 518
                              changed = 11 / 518 restored, i.e. not in view).
          vis  neg  label 0 : the target-hidden pair of every state that has one.
          obs  pos  label 1 : dev states whose workspace obstacle is visible (same rule).
          obs  neg1 label 0 : the same dev states with the obstacle hidden.
          obs  neg2 label 0 : every std state's pos pair (no obstacle added).
  add <manifest.json> <items.json>             append items made elsewhere (G78 gate 3, the (78) calibration pairs)
  ask <manifest.json> <image root> <out.json> [3b|7b] [obs]   (Qwen host) p(yes) of every item = k42_vlm.Qwen.ask(.., want_pyes=True),
        images resized to 448 BICUBIC (as qwen77_server).
  gate <manifest.json> <answers.json> <out.json>
        gate 1 : tau_vis = argmax Youden J on the fit half (vis); check half: pos yes >= 0.98, neg no >= 0.95 and the exact
                 (Clopper-Pearson) 95 % lower bound of neg no >= 0.90; check-half negatives < 80 -> flag "add states".
        gate 2 : tau_obs = argmax J on the fit half (obs, neg1 + neg2 together); check half: pos >= 0.90, neg1 no >= 0.80,
                 neg2 no >= 0.95.
        gate 3 : G78 closed-drawer items (set "g78", label 0) at tau_vis: no in >= 38 of 40.
        single threshold : the (78) calibration pairs (set "cal78") with the vis question at tau_vis, correct count vs the
                 (78) run's own p(yes) at the (78) tau (both drawers, 60 pairs): keep one threshold unless >= 2 fewer correct.
        Ties p == tau count as yes (as (77) / (78)).
Questions (fixed, PREREG (83) §2.1 and suppl. 1 §2.1):"""
import json, math, os, sys

VIS = ("The first image is from the front camera. The second image is from the robot's wrist camera. "
       "Is there a {name} visible in either image? Answer yes or no.")
OBS = ("The first image is from the front camera. The second image is from the robot's wrist camera. "
       'The robot is told: "{instr}". Is there an object in the robot arm\'s way that the robot could hit or knock over while doing '
       "this task? Answer yes or no.")
__doc__ += "\n  VIS: " + VIS + "\n  OBS: " + OBS


def epi(stem):
    return int(stem.rsplit("_ep", 1)[1])


def visible(r):
    return r["has_neg"] and any(r[f"changed_{n}"] - r["restored"][n] >= 50 for n in ("front", "wrist"))


def manifest(vis, logs, out):
    items, cnt = [], dict(vis_pos_dropped=0, vis_pos_unverified=0, obs_pos_dropped=0)
    for fam, sub, jl in (("std", "std", "std"), ("std", "std", "stdx"), ("dev", "dev", "dev")):   # stdx: suppl. 2 added states
        if not os.path.exists(f"{logs}/run83_render_{jl}.jsonl"):
            continue
        for l in open(f"{logs}/run83_render_{jl}.jsonl"):
            r = json.loads(l); s = r["stem"]; sp = "fit" if epi(s) % 2 == 0 else "check"
            pair = lambda tag: dict(front=f"{sub}/{s}_{tag}_front.png", wrist=f"{sub}/{s}_{tag}_wrist.png")
            base = dict(stem=s, family=fam, split=sp, name=r["name"], instr=r["instruction"])
            if r["has_neg"] and not visible(r):
                cnt["vis_pos_dropped"] += 1
            else:
                cnt["vis_pos_unverified"] += not r["has_neg"]
                items.append(dict(base, id=f"vis|pos|{s}", q="vis", set="pos", label=1, **pair("pos")))
            if r["has_neg"] and visible(r):
                items.append(dict(base, id=f"vis|neg|{s}", q="vis", set="neg", label=0, **pair("neg")))
            if fam == "std":
                items.append(dict(base, id=f"obs|neg2|{s}", q="obs", set="neg2", label=0, **pair("pos")))
    for l in open(f"{logs}/run83_renderobs.jsonl"):
        r = json.loads(l); s = r["stem"]; sp = "fit" if epi(s) % 2 == 0 else "check"
        if not visible(r):
            cnt["obs_pos_dropped"] += 1; continue
        base = dict(stem=s, family="dev", split=sp, name=r["name"], instr=r["instruction"])
        for st, tag, lab in (("pos", "pos", 1), ("neg1", "negobs", 0)):
            items.append(dict(base, id=f"obs|{st}|{s}", q="obs", set=st, label=lab,
                              front=f"devobs/{s}_{tag}_front.png", wrist=f"devobs/{s}_{tag}_wrist.png"))
    json.dump(dict(items=items, counts=cnt, vis=VIS, obs=OBS), open(out, "w"), indent=1)
    print(json.dumps(cnt), len(items))


def ask(man, root, out, key="3b", only=""):              # only="obs": suppl. 1 §2.1, 7B asked the gate-2 items only
    from PIL import Image
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import k42_vlm as K
    M = json.load(open(man)); q = K.Qwen(key)
    done = json.load(open(out)) if os.path.exists(out) else {}
    load = lambda p: Image.open(os.path.join(root, p)).convert("RGB").resize((K.SIDE, K.SIDE), Image.BICUBIC)
    for n, it in enumerate(M["items"]):
        if it["id"] in done or (only and it["q"] != only):
            continue
        text = VIS.format(name=it["name"]) if it["q"] == "vis" else OBS.format(instr=it["instr"])
        txt, (p, mass) = q.ask([load(it["front"]), load(it["wrist"])], text, 4, want_pyes=True)
        done[it["id"]] = dict(p_yes=float(p), yn_mass=float(mass), answer=txt)
        if n % 50 == 0:
            json.dump(done, open(out, "w")); print(n, it["id"], round(float(p), 4), flush=True)
    json.dump(done, open(out, "w")); print("done", len(done))


def cp(k, n, a=0.05):
    """exact (Clopper-Pearson) two-sided interval for k / n, by bisection on the binomial cdf."""
    cdf = lambda p, kk: sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(kk + 1))
    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: 1 - cdf(p, k - 1) < a / 2)
    up = 1.0 if k == n else solve(lambda p: cdf(p, k) > a / 2)
    return [round(low, 4), round(up, 4)]


def youden(pos, neg):
    best = None
    for t in sorted(set(pos + neg)):
        j = sum(p >= t for p in pos) / len(pos) + sum(p < t for p in neg) / len(neg) - 1
        if best is None or j > best[0]:
            best = (j, t)
    return best[1], best[0]


def rate(ps, tau, yes):
    k = sum((p >= tau) == yes for p in ps)
    return dict(k=k, n=len(ps), rate=round(k / len(ps), 4) if ps else None, ci=cp(k, len(ps)) if ps else None)


def gate(man, ans, out):
    M = json.load(open(man)); A = json.load(open(ans)); I = M["items"]
    P = lambda q, st, sp=None: [A[i["id"]]["p_yes"] for i in I if i["q"] == q and i["set"] == st and (sp is None or i["split"] == sp)
                                and i["id"] in A]
    R = dict(counts=M["counts"], n_answers=len(A), n_items=len(I))
    tv, jv = youden(P("vis", "pos", "fit"), P("vis", "neg", "fit"))
    g1 = dict(tau_vis=tv, J_fit=round(jv, 4), pos_yes=rate(P("vis", "pos", "check"), tv, True), neg_no=rate(P("vis", "neg", "check"), tv, False))
    g1["passes"] = bool(g1["pos_yes"]["rate"] >= 0.98 and g1["neg_no"]["rate"] >= 0.95 and g1["neg_no"]["ci"][0] >= 0.90)
    g1["add_states"] = g1["neg_no"]["n"] < 80
    g1["by_family"] = {f: dict(pos_yes=rate([A[i["id"]]["p_yes"] for i in I if i["q"] == "vis" and i["set"] == "pos" and i["split"] == "check"
                                             and i["family"] == f], tv, True),
                               neg_no=rate([A[i["id"]]["p_yes"] for i in I if i["q"] == "vis" and i["set"] == "neg" and i["split"] == "check"
                                            and i["family"] == f], tv, False)) for f in ("std", "dev")}
    R["gate1"] = g1
    if P("obs", "pos"):
        to, jo = youden(P("obs", "pos", "fit"), P("obs", "neg1", "fit") + P("obs", "neg2", "fit"))
        g2 = dict(tau_obs=to, J_fit=round(jo, 4), pos_yes=rate(P("obs", "pos", "check"), to, True),
                  neg1_no=rate(P("obs", "neg1", "check"), to, False), neg2_no=rate(P("obs", "neg2", "check"), to, False))
        g2["passes"] = bool(g2["pos_yes"]["rate"] >= 0.90 and g2["neg1_no"]["rate"] >= 0.80 and g2["neg2_no"]["rate"] >= 0.95)
        R["gate2"] = g2
    if P("vis", "g78"):
        g3 = rate(P("vis", "g78"), tv, False); g3["passes"] = bool(g3["n"] == 40 and g3["k"] >= 38); R["gate3"] = g3
    c78 = [i for i in I if i["q"] == "vis" and i["set"] == "cal78" and i["id"] in A]
    if c78:
        new = sum((A[i["id"]]["p_yes"] >= tv) == bool(i["label"]) for i in c78)
        old = sum((i["p78"] >= i["tau78"]) == bool(i["label"]) for i in c78)
        R["single_threshold"] = dict(n=len(c78), correct_tau_vis=new, correct_tau78=old, one_threshold=bool(old - new < 2))
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps({k: (v.get("passes") if isinstance(v, dict) and "passes" in v else v) for k, v in R.items()}))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "manifest":
        manifest(*sys.argv[2:5])
    elif c == "add":
        M = json.load(open(sys.argv[2])); M["items"] += json.load(open(sys.argv[3])); json.dump(M, open(sys.argv[2], "w"), indent=1)
    elif c == "ask":
        ask(*sys.argv[2:7])
    elif c == "gate":
        gate(*sys.argv[2:5])
