"""PREREG (59) D2 (offline): replay the C0LOG logs of the 96 dev states through CQBG-R (cqbgr.CQBGR.query / observe, no
fence, no policy) and pick rho, then (delta, sphere set).
Inputs per stem: --runs <dir>/<stem>_c0log.npz (C0LOG), --step20 <dir>/<stem>.npz and <stem>_seg.npz, --roles <dir>/<stem>.npz,
--gt gt59.json.
Order (prereg): rho first by the held rule (cue results not looked at), then the 12 cue candidates with the chosen rho only.
Held (truth): both fingers touch a ground-truth TARGET (touch is logged after env.step, so R's latch at step i is compared with
touch[i - 1]; step 0 skipped). R: held_box is not None. Pick: precision >= 0.80, max recall; else max F1; tie -> smaller rho. Episodes where R is off are left out (追記 3 b).
Stop if the chosen recall < 0.80.
Cue (truth): CQBG's per-step predict without cf (C0LOG true_cue, body names -> object = root name minus '_main'). R: the
per-step cue of observe() ([u] + plan), no 20-step hold. Box -> object: >= half the box mask's pixels on that object (dev
segmentation). Recall over true (step, object) pairs (an object with no box = miss). Precision over cued (step, box) pairs,
excluding furniture (no free joint) / target / destination / robot / table / unmatched boxes; denominator 0 -> precision 0.
All-box precision: excluded boxes count as misses. Pick: precision >= 0.50 and all-box precision >= 0.30, max recall; else max
F1 of (all-box precision, recall); tie -> smaller delta, fewer spheres. Stop if the chosen recall < 0.50.
Usage: python main/d2_59.py --runs main/runs/C0LOG_main59dev_C0 --step20 main/step20_59/dev16_rule7 \
           --roles main/roles59/dev16_rule7 --gt results/k59/gt59.json --out results/k59/d2.json [--rho 0.7 (skip rho stage)]"""
import argparse, glob, json, os, sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe")   # as run_closed_loop
import cqbgr as CR
import r59_runtime as R59
from d1_59 import majority_owner
from rgt59 import classify, type_key

RHOS = (0.6, 0.7, 0.8)
DELTAS = (0.0, 0.01, 0.02, 0.03)
SETS = CR.SPHERE_SETS                    # hand, hand_held, hand_held_arm (fewer spheres first)
obj_of = lambda n: str(n).rsplit("_main", 1)[0]


def load(stem, a):
    L = np.load(os.path.join(a.runs, stem + "_c0log.npz"))
    S20 = np.load(os.path.join(a.step20, stem + ".npz"))
    Sg = np.load(os.path.join(a.step20, stem + "_seg.npz"))
    rec = R59.load_record(os.path.join(a.roles, stem + ".npz"))
    return L, S20, Sg, rec


def box_kinds(r, Sg, gt):
    """Box index -> ('valid', object) | ('furniture' | 'target' | 'robot' | 'table' | 'none', object or None)."""
    names, groot, bfree, broot, seg = Sg["body_name"], Sg["geom_root_id"], Sg["body_free"], Sg["body_root"], Sg["seg"]
    pix_root = np.where(seg >= 0, groot[np.clip(seg, 0, len(groot) - 1)], -1)
    out = {}
    for i, b in enumerate(r.boxes):
        if b.kind != "obs":
            continue
        w = majority_owner(r.obs_masks[int(b.name[3:])], pix_root)
        if w is None or w < 0:
            out[i] = ("none", None); continue
        o, c = obj_of(names[w]), classify(str(names[w]), w)
        if c:
            out[i] = (c, o)
        elif o in gt["targets"] or o in gt["destinations"]:
            out[i] = ("target", o)
        elif not any(bfree[x] for x in range(len(names)) if broot[x] == w):
            out[i] = ("furniture", o)
        else:
            out[i] = ("valid", o)
    return out


def replay(stem, a, gt, rho, cands):
    """Returns per-step dicts: t, held (R), touch_target (truth, aligned), true (set of objects), cues {cand: set(box idx)},
    and the box kinds."""
    L, S20, Sg, rec = load(stem, a)
    r, m, d, _ = R59.offline_cqbgr(S20, rec, "R", dict(rho=rho, delta_m=0.0, spheres="hand", lam=0.1))
    mk = lambda depth, ro: CR.PerceptView(rgb=None, depth_m=depth, K=S20["K"], T=S20["T"], robot_obs=ro, robot_model=m, robot_data=d)
    tgt = set(gt["targets"])
    touch = [{obj_of(x) for x in s.split("|") if x} for s in L["touch"]]
    true = [{obj_of(x) for x in s.split("|") if x} for s in L["true_cue"]]
    qidx = {int(t): k for k, t in enumerate(L["depth_t"])}
    cidx = {int(t): k for k, t in enumerate(L["chunk_t"])}
    steps = []
    kinds = box_kinds(r, Sg, gt) if not r.off else {}
    for i, t in enumerate(L["t"]):
        t = int(t)
        ro = dict(robot0_joint_pos=L["q"][i], robot0_gripper_qpos=L["gq"][i], robot0_eef_pos=L["eef"][i])
        st = dict(t=t, true=true[i], touch_target=bool(touch[i - 1] & tgt) if i else None, held=False, cues={})
        if not r.off:
            if t in qidx:
                dd = L["depth"][qidx[t]].astype(np.float64)
                r.query(mk(dd, ro), t, L["chunk"][cidx[t]])
            plan = [x for x in L["plan"][i][:int(L["plan_n"][i])]]
            u = L["u"][i]
            r.observe(mk(None, ro), t, u, plan)
            st["held"] = r.held_box is not None
            for c in cands:
                r.sset, r.delta = c
                st["cues"][c] = r.cue([u] + plan)
        steps.append(st)
    return dict(stem=stem, off=r.off, kinds=kinds, steps=steps, held_log=r.log["held"], track=r.log["track"])


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0)


def held_metrics(eps):
    tp = fp = fn = 0
    for e in eps:
        for s in e["steps"][1:]:
            tp += s["held"] and s["touch_target"]; fp += s["held"] and not s["touch_target"]
            fn += (not s["held"]) and s["touch_target"]
    p, rc, f = prf(tp, fp, fn)
    return dict(precision=p, recall=rc, f1=f, tp=tp, fp=fp, fn=fn)


def cue_metrics(eps, c):
    tp_r = fn_r = 0; hit = n_valid = n_all = 0
    cat = Counter(); any_true = any_cue = both = 0
    for e in eps:
        K = e["kinds"]
        for s in e["steps"]:
            cued = s["cues"].get(c, set())
            owned = {K[i][1] for i in cued if K[i][0] == "valid"}
            for o in s["true"]:
                if o in owned:
                    tp_r += 1
                else:
                    fn_r += 1
            for i in cued:
                k, o = K[i]
                cat[k] += 1; n_all += 1
                if k == "valid":
                    n_valid += 1; hit += o in s["true"]
            any_true += bool(s["true"]); any_cue += bool(cued); both += bool(s["true"]) and bool(cued)
    rec = tp_r / (tp_r + fn_r) if tp_r + fn_r else 0.0
    prec = hit / n_valid if n_valid else 0.0
    prec_all = hit / n_all if n_all else 0.0
    f1_all = 2 * prec_all * rec / (prec_all + rec) if prec_all + rec else 0.0
    return dict(delta=c[1], spheres=c[0], recall=rec, precision=prec, precision_all=prec_all, f1_all=f1_all,
                true_pairs=tp_r + fn_r, cued_pairs=n_all, cued_by_kind={k: v / n_all for k, v in cat.items()} if n_all else {},
                agnostic_recall=both / any_true if any_true else 0.0, agnostic_precision=both / any_cue if any_cue else 0.0)


def main():
    ap = argparse.ArgumentParser()
    for k in ("runs", "step20", "roles", "gt", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--rho", type=float, default=None)
    a = ap.parse_args()
    G = json.load(open(a.gt))["table"]
    stems = sorted(os.path.basename(p)[:-len("_c0log.npz")] for p in glob.glob(os.path.join(a.runs, "*_c0log.npz")))
    if not stems:
        sys.exit(f"no *_c0log.npz in {a.runs}")
    out = dict(n_states=len(stems), rho_stage={})
    # ---- stage 1: rho (cues not computed)
    if a.rho is None:
        for rho in RHOS:
            eps = [replay(s, a, G[type_key(s)], rho, []) for s in stems]
            # 追記 3 (b): rho is picked on the episodes where R is not off; all episodes are reported only
            out["rho_stage"][rho] = dict(held_metrics([e for e in eps if not e["off"]]), n_off=sum(bool(e["off"]) for e in eps),
                                         all_episodes_reported_only=held_metrics(eps))
            print("rho", rho, out["rho_stage"][rho], flush=True)
        ok = [rho for rho in RHOS if out["rho_stage"][rho]["precision"] >= 0.80]
        rho = (max(ok, key=lambda x: (out["rho_stage"][x]["recall"], -x)) if ok
               else max(RHOS, key=lambda x: (out["rho_stage"][x]["f1"], -x)))
    else:
        rho = a.rho
    out["rho"] = rho
    out["stop_rho"] = bool(a.rho is None and out["rho_stage"][rho]["recall"] < 0.80)
    # ---- stage 2: 12 cue candidates with the chosen rho
    cands = [(sp, dl) for dl in DELTAS for sp in SETS]
    eps = [replay(s, a, G[type_key(s)], rho, cands) for s in stems]
    C = [cue_metrics(eps, c) for c in cands]
    for c in C:
        print(json.dumps(c), flush=True)
    order = lambda c: (DELTAS.index(c["delta"]), SETS.index(c["spheres"]))
    ok = [c for c in C if c["precision"] >= 0.50 and c["precision_all"] >= 0.30]
    pick = (min(ok, key=lambda c: (-c["recall"],) + order(c)) if ok else min(C, key=lambda c: (-c["f1_all"],) + order(c)))
    out.update(candidates=C, pick=pick, pick_rule="both thresholds" if ok else "max F1 (all-box)",
               stop_cue=pick["recall"] < 0.50, n_off=sum(bool(e["off"]) for e in eps),
               off=dict(Counter(str(e["off"]) for e in eps if e["off"])),
               held_events=sum(len(e["held_log"]) for e in eps))
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("rho", "stop_rho", "pick", "pick_rule", "stop_cue", "n_off")}, indent=1, default=str))


if __name__ == "__main__":
    main()
