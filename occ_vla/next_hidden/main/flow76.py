"""PREREG (76) draft, stage 0 gates 4 and 5 (scripted, privileged, no policy, no Qwen; dev states main/init_states_hidden/gen76_dev):
the LONGEST path. Order adopted by Kevin 2026-12-16 (drawers first, then microwaves):
  drawers in --drawers order: open (script) -> back_off -> return_arm (object check pose);
     wrong drawer -> push it shut -> return_arm;  right drawer -> grasp -> set on the table -> push shut -> return_arm
  microwaves in --mws order: open -> return_arm -> look pose (l3) -> return_arm;
     occupied -> (--close-occ 1: push the door shut -> return_arm);  empty -> grasp from table -> pitch -> insert -> return_arm
--path worst: wrong drawer first and the occupied microwave first;  --path oracle: right ones only.
Skills from place76.py / probe76.py / look76.py / gen69_g3_check.py unchanged; one ep object is re-bound to the microwave in use.
  python main/flow76.py --npz gen76_dev --tag w0 --path worst --close-occ 0 --idx 0-4
"""
import argparse, json, pathlib, sys, time
import numpy as np, cv2
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import probe76 as P, states76 as S, look76 as LK, place76 as PL
import run_abl70 as R
import gen69_g3_check as g3

LOOK = {"upper": (0.35, 0.12), "lower": (0.30, 0.0)}       # (dist, dz), stage-0 look sweep l3


def bind_mw(ep, which):
    """point the G3Ep microwave fields (and gen69_g3_check globals) at microwave `which` (as G3Ep.__init__ does)"""
    mw = P.MWS[which]; P.set_mw(mw); m, d = ep.m, ep.d
    j = m.joint(f"{mw}_microjoint"); ep.dq_adr, ep.djid = j.qposadr[0], j.id
    ep.R_mw = d.body(f"{mw}_main").xmat.reshape(3, 3).copy(); ep.c_mw = d.body(f"{mw}_main").xpos.copy()
    ep.R_fwd = ep.R_mw @ g3.rot("y", np.pi / 2) @ g3.rot("x", np.pi / 2) @ ep.R_down
    return mw


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--npz", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--idx", default="0-19"); ap.add_argument("--path", default="worst", choices=["worst", "oracle"])
    ap.add_argument("--close-occ", type=int, default=0); ap.add_argument("--widen-upper", type=float, default=115.0)
    a = ap.parse_args()
    Z = np.load(HERE / "main" / "init_states_hidden" / f"{a.npz}.npz")
    out = HERE / "main" / "runs" / f"flow76_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    env = P.make_env(256); env.seed(7)
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, hi + 1):
        if (out / f"{i}.json").exists():
            continue
        t0 = time.time()
        env.reset(); obs = env.set_init_state(Z["states"][i])
        for _ in range(R.WAIT):
            obs, *_ = env.step(R.DUMMY)
        empty, lvl = str(Z["empty"][i]), str(Z["drawer"][i])
        occ = "upper" if empty == "lower" else "lower"; wrong = "middle" if lvl == "top" else "top"
        drawers = [wrong, lvl] if a.path == "worst" else [lvl]
        mws = [occ, empty] if a.path == "worst" else [empty]
        vw = cv2.VideoWriter(str(out / f"{i}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (448, 224))
        ep = P.make_ep(env, obs, vw, P.MWS[empty]); d, m = ep.d, ep.m
        mug0 = d.body(f"{S.MUG}_main").xpos.copy()
        jadr = {w: m.joint(f"{w}_microjoint").qposadr[0] for w in P.MWS.values()}
        trace, door_hits, ev = [], {}, []
        _step = ep.step

        def step_log(act, phase, **kw):
            r_ = _step(act, phase, **kw)
            for ci in range(d.ncon):
                c_ = d.contact[ci]
                for g_a, g_b in ((c_.geom1, c_.geom2), (c_.geom2, c_.geom1)):
                    if m.geom_bodyid[g_a] in ep.robot_b and "microdoor" in m.body(m.geom_bodyid[g_b]).name:
                        door_hits.setdefault(f"{phase}|{m.geom(g_a).name}|{m.body(m.geom_bodyid[g_b]).name}", ep.k)
            ep.done = False     # success is our own in_cavity check (G76.bddl's goal is a placeholder)
            dd = {w: round(float(np.degrees(-d.qpos[a_])), 1) for w, a_ in jadr.items()}
            if not trace or trace[-1][0] != phase:
                trace.append([phase, ep.k, dd, dd])
            else:
                trace[-1][3] = dd
            return r_
        ep.step = step_log
        mark = lambda: (ep.k, ep.k_ret)
        cost = lambda k0: (ep.k - k0[0]) - (ep.k_ret - k0[1])        # budgeted steps since mark
        got, placed = False, False
        try:
            for dl in drawers:
                k0 = mark(); ep._open_script(dl, f"open_{dl}"); q_ = ep.q(dl); ep.back_off(dl); ep.return_arm()
                e = dict(ev="open_drawer", lvl=dl, q=round(q_, 4), right=dl == lvl, pud_in=ep.cheese_in(dl))
                if dl != lvl:
                    c_ = PL.close_drawer(ep, dl); ep.return_arm(); e.update(close_q=c_["q_after"])
                    e["budget_steps"] = cost(k0); ev.append(e); continue
                Rg, ok = PL.grasp_from_drawer(ep, dl); e.update(grasp_ok=ok)
                if not ok:
                    e["budget_steps"] = cost(k0); ev.append(e); break
                PL.stage_on_table(ep, Rg, (0.10, 0.05)); ep.return_arm()
                c_ = PL.close_drawer(ep, dl); ep.return_arm(); e.update(close_q=c_["q_after"]); got = True
                e["budget_steps"] = cost(k0); ev.append(e); break
            if got:
                for w in mws:
                    mw = bind_mw(ep, w); k0 = mark()
                    ep.open_mw(bar_dy=P.BAR_DY[w], clear_back=(w == "upper"), widen_deg=(a.widen_upper if w == "upper" else 90.0))
                    ep.return_arm()
                    e = dict(ev="open_mw", mw=w, door_deg=ep.door_deg(), occupied=w == occ)
                    ok_look, err = LK.look(ep, mw, *LOOK[w]); o = ep.obs
                    e.update(look_ok=bool(ok_look), look_err_mm=round(err * 1000, 1),
                             mug_px=[S.pix(o, m, c, S.MUG) for c in P.CAMS], pud_px=[S.pix(o, m, c, P.OBJ) for c in P.CAMS])
                    for c in P.CAMS:
                        cv2.imwrite(str(out / f"{i}_look_{w}_{c}.png"), cv2.cvtColor(o[f"{c}_image"][::-1, ::-1], cv2.COLOR_RGB2BGR))
                    ep.return_arm()
                    if w == occ:
                        if a.close_occ:
                            ep.close_mw_push(); ep.return_arm()
                            e.update(close_door_rad=round(float(ep.door()), 4), close_door_deg=ep.door_deg())
                        e["budget_steps"] = cost(k0); ev.append(e); continue
                    Rg, ok = PL.grasp_from_table(ep); e.update(tgrasp_ok=bool(ok))
                    if ok:
                        e["insert_ok"] = PL.place_pitched(ep, Rg); ep.return_arm(); placed = True
                    e["budget_steps"] = cost(k0); ev.append(e); break
        except R.Budget:
            ev.append(dict(ev="budget"))
        vw.release()
        inn, pl = PL.in_cavity(ep, P.MWS[empty]); inn_occ, _ = PL.in_cavity(ep, P.MWS[occ])
        bind_mw(ep, occ); occ_door = ep.door_deg()
        res = dict(i=i, path=a.path, close_occ=a.close_occ, empty=empty, drawer=lvl, success=inn, in_occupied=inn_occ, pud=pl,
                   steps=ep.k, steps_return=ep.k_ret, steps_budgeted=ep.k - ep.k_ret, occ_door_deg_end=occ_door,
                   mug_moved_mm=round(float(np.linalg.norm(d.body(f"{S.MUG}_main").xpos - mug0)) * 1000, 1),
                   mug_in_occ=bool(PL.eval_predicate_fn("in", ep.env.env.object_states_dict[S.MUG],
                                                         ep.env.env.object_states_dict[f"{P.MWS[occ]}_heating_region"])),
                   drawer_q_end={k: round(ep.q(k), 4) for k in ("top", "middle")},
                   events=ev, phases=ep.ph, door_trace=trace, door_hits=door_hits, wall_s=round(time.time() - t0, 1))
        for c in P.CAMS:
            cv2.imwrite(str(out / f"{i}_end_{c}.png"), cv2.cvtColor(ep.obs[f"{c}_image"][::-1, ::-1], cv2.COLOR_RGB2BGR))
        json.dump(res, open(out / f"{i}.json", "w"), indent=1, default=str)
        print(json.dumps({k: v for k, v in res.items() if k not in ("door_trace", "phases", "door_hits")}, default=str), flush=True)


if __name__ == "__main__":
    main()
