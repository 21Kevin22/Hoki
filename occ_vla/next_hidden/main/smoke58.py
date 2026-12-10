"""PREREG (58) pre-run checks without the policy (not counted): builds one SafeLIBERO dev state, then
(1) A: boxes from the agent camera vs the true bounding boxes; (2) the twin box collides (contacts with the table after a
1 cm drop); (3) B: twin masses / friction changed, the real env unchanged; (4) E: perceived box centres vs true positions;
(5) short closed-loop runs (dummy policy: random small chunks) of CQBG / A / B / E without errors.
Usage (dlsta, CPU + EGL): python main/smoke58.py --task safelibero_spatial:0 --split I --idx 0 --steps 40"""
import os, sys, json, argparse, pathlib
import numpy as np
import run_safelibero as RS
rcl = RS.rcl
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import percept58 as P58


class Dummy:
    def __init__(self, still=False):
        self.r = np.random.RandomState(0); self.n = 0; self.still = still

    def infer(self, el):
        self.n += 1
        a = self.r.uniform(-0.3, 0.3, (10, 7)); a[:, 3:6] = 0.0; a[:, 6] = -1.0
        if self.still:                     # arm held still: every predicted harm is a false alarm
            a[:, :6] = 0.0
        return {"actions": a}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="safelibero_spatial:0"); ap.add_argument("--split", default="I")
    ap.add_argument("--idx", type=int, default=0); ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--states", default="main/sl_states/dev16_rule7")
    ap.add_argument("--conds", default="CQBG,F,A,B,E")   # empty -> static checks only
    a = ap.parse_args()
    suite, tid = a.task.split(":"); tid = int(tid)
    level = a.split
    bm = benchmark.get_benchmark_dict()[suite](safety_level=level)
    task = bm.get_task(tid)
    states = np.load(pathlib.Path(a.states) / f"{suite.replace('safelibero_', '')}_{tid}_{level}.npz")["states"]
    bddl = str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
    key = f"SL_{suite.replace('safelibero_', '')}_{tid}_{level}"
    rcl.TASKS[key] = (suite, None, task.language); rcl.MAX_STEPS[suite] = a.steps
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256, camera_depths=True,
                             camera_segmentations="element", camera_names=["agentview", "robot0_eye_in_hand"], horizon=10 ** 6)
    env.seed(7); env.reset()
    RS.install(key, list(env.env.obj_of_interest)); rcl.CollisionRecorder = RS.SLRecorder
    twin = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=8, camera_widths=8, horizon=10 ** 7)
    twin.seed(7); twin.reset()
    out = {}
    # ---- static checks on the settled state ----
    env.reset(); obs = env.set_init_state(states[a.idx])
    for _ in range(rcl.NUM_WAIT):
        obs, _, _, _ = env.step(rcl.DUMMY)
    m, d = env.sim.model._model, env.sim.data._data
    rec = RS.SLRecorder(RS.SLParts(list(env.env.obj_of_interest)), m, d)
    roots = sorted(int(b) for b in rec.bystanders)
    seen = P58.Seen(env, roots, ["agentview"]); P = seen.points(obs)
    te = P58.TwinEdit(twin, roots); tm, td = twin.sim.model._model, twin.sim.data._data
    twin.sim.set_state_from_flattened(env.sim.get_state().flatten()); twin.sim.forward()
    boxes = {}
    for r in roots:
        S = [rcl.body_surface_points(m, b, include_visual=False, spacing=0.01) for b in te.sub[r]]
        Tw = np.concatenate([s @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for s, b in zip(S, te.sub[r]) if len(s)] or [np.zeros((1, 3))])
        inws = bool(np.all(np.abs(d.xpos[r][:2]) < 0.5) and d.xpos[r][2] > 0)
        row = dict(name=m.body(r).name, in_workspace=inws, n=int(len(P[r])), true_lo=np.round(Tw.min(0), 3).tolist(),
                   true_hi=np.round(Tw.max(0), 3).tolist(), n_coll_geoms=len(te.geoms[r]))
        if len(P[r]) >= P58.MIN_PTS:
            lo, hi = seen.box(P[r]); boxes[r] = (lo, hi)
            row.update(lo=np.round(lo, 3).tolist(), hi=np.round(hi, 3).tolist(),
                       max_err_cm=round(100 * float(max(np.abs(lo - Tw.min(0)).max(), np.abs(hi - Tw.max(0)).max())), 1))
        out.setdefault("A_boxes", []).append(row)
    out["table_z"] = seen.table_z
    # (2) twin box collides: drop each boxed object 1 cm into the table and count its contacts
    coll = {}
    for r, (lo, hi) in boxes.items():
        te.restore(); twin.sim.set_state_from_flattened(env.sim.get_state().flatten()); twin.sim.forward()
        g = te.set_box(r, lo, hi, lambda b: (td.xpos[b].copy(), td.xmat[b].copy()))
        adr = int(tm.jnt_qposadr[[j for j in range(tm.njnt) if tm.jnt_bodyid[j] == r][0]])
        twin.sim.data.qpos[adr + 2] -= 0.01; twin.sim.forward()
        n_box = sum(1 for k in range(td.ncon) if g in (td.contact[k].geom1, td.contact[k].geom2))
        n_old = sum(1 for k in range(td.ncon) if tm.geom_bodyid[td.contact[k].geom1] in te.sub[r] and td.contact[k].geom1 != g
                    or tm.geom_bodyid[td.contact[k].geom2] in te.sub[r] and td.contact[k].geom2 != g)
        coll[m.body(r).name] = dict(box_contacts=n_box, other_geom_contacts=n_old)
    out["A_twin_contacts"] = coll
    te.restore()
    out["true_twin_null_worst_m"] = round(P58.null_rollout(twin, env, env.sim.get_state().flatten(), roots, -1.0, 8)[1], 6)
    # (3) B
    m_real = float(m.body_mass[roots[0]]); te.set_default_physics()
    out["B"] = dict(twin_mass={tm.body(r).name: round(float(sum(tm.body_mass[b] for b in te.sub[r])), 4) for r in roots},
                    real_mass_unchanged=bool(m.body_mass[roots[0]] == m_real),
                    twin_friction=[tm.geom_friction[g].tolist() for g in te.geoms[roots[0]][:1]],
                    real_friction=[m.geom_friction[g].tolist() for g in te.geoms[roots[0]][:1]])
    te.restore()
    # (4) E
    seenE = P58.Seen(env, roots, ["agentview", "robot0_eye_in_hand"]); PE = seenE.points(obs)
    out["E"] = {m.body(r).name: (dict(n=int(len(PE[r])), centre_err_cm=round(100 * float(np.linalg.norm(
        0.5 * sum(seenE.box(PE[r])) - d.xpos[r])), 1)) if len(PE[r]) >= P58.MIN_PTS else dict(n=int(len(PE[r])))) for r in roots}
    print(json.dumps(out, indent=1), flush=True)
    # ---- (5) closed-loop runs with a dummy policy ----
    base = {"margin_m": 0.005, "gamma": 0.5, "lam": 0.1}
    variants = dict(CQBG={}, F={"cf": True}, A={"shape": "depth_box", "cf": True}, B={"physics": "default", "cf": True},
                    E={"percept": "depth_seg", "cf": True})
    for still in (True, False):
        for name in [c for c in a.conds.split(",") if c]:
            pathlib.Path("runs/smoke58").mkdir(parents=True, exist_ok=True); stem = f"runs/smoke58/{key}_{name}_{int(still)}"
            r_ = rcl.run_episode(env, Dummy(still), key, states[a.idx], "CQBG", stem, params=dict(base, **variants[name]), twin=twin)
            p = r_.get("p58") or {}
            print(json.dumps(dict(still=still, variant=name, steps=r_["steps"], harm_pred=r_["cq"]["harm_predicted"],
                                  checks=r_["cq"]["checks"], fenced_steps=r_["cq"]["fenced_steps"],
                                  guided=(r_.get("guided") or {}).get("n"), null=p.get("null_worst_m"), floated=p.get("floated"),
                                  E_last=p.get("seen_last"), collide=r_["collision"]["safelibero"]["collide"],
                                  max_l1=r_["collision"]["safelibero"]["max_l1_m"]), default=str), flush=True)


if __name__ == "__main__":
    main()
