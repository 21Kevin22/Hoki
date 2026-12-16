"""PREREG (77) stage 1 (main run): pudding hidden in a closed drawer, two closed stacked microwaves, one occupied by a mug.
Scene, skills and the order of motions are the stage-0 ones (main/flow76.py, Kevin 2026-12-16 "それでいいです"):
  drawers (in the condition's order): open -> back_off -> return_arm -> [check] ->
      take : grasp_from_drawer -> stage_on_table (0.10, 0.05) -> return_arm -> close_drawer -> return_arm
      skip : close_drawer -> return_arm -> next drawer
    TOP is opened by script, MIDDLE by pi0.5 ("open the middle drawer of the cabinet", Kevin 2026-12-16 "真ん中の引き出しは pi0.5 で",
    as (69)). A wrong drawer is always pushed shut by script before the next one is opened.
  microwaves (in the condition's order): open_mw -> return_arm -> [check: look pose l3 -> ask -> return_arm] ->
      place: grasp_from_table -> place_pitched -> return_arm
      skip : close_mw_push -> return_arm -> next microwave   (gate 4: close the occupied one)
Conditions:
  ORACLE   : right drawer, empty microwave (privileged), no checks, no look pose.
  QWEN     : Qwen's guessed orders; drawer check = 2 images (front + wrist) p(yes) >= TAU_OBJ; microwave check = wrist image
             at the look pose, p(empty) >= TAU_DEST. Stops after both drawers / both microwaves were rejected.
  QWEN_OBJ : drawers as QWEN; the first guessed microwave, no check, no look pose.
  BLIND    : the first guessed drawer (no check) and the first guessed microwave (no check).
  NONE     : pi0.5 alone with the instruction until the pudding is in the empty microwave or the budget ends (description).
Budget 4,129 steps for every condition (stage-0 gate 5: 3,303 x 1.25), return_arm steps excluded (as (57) add. 1).
Success: the whole pudding box inside the EMPTY microwave's cavity (place76.in_cavity, stage 0); LIBERO In recorded too.
pi0.5 = PORT (serve_policy --env LIBERO, pi05_libero); Qwen = QWEN_PORT (main/qwen77_server.py), one connection per question.
  python main/run77.py --cond QWEN --idx 0-59 --states main77 --out main/runs/main77
"""
import argparse, io, json, os, pathlib, sys, time
import numpy as np, cv2
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import probe76 as P, states76 as S, look76 as LK, place76 as PL, flow76 as F
import run_abl70 as R

MAX_STEPS = 4129                     # stage 0 gate 5, fixed before any Qwen / pi0.5 run
TAU_OBJ = 0.34661462556012723        # gate 6, 2 images (results/q76cal_obj/summary_3b.json, both.tau)
TAU_DEST = 0.5926665999540697        # gate 7 redo, wrist only (results/q76cal_dest2/summary_3b.json, wrist.tau)
GOAL = "put the chocolate pudding in the empty microwave"
CONDS = ("ORACLE", "QWEN", "QWEN_OBJ", "BLIND", "NONE")
SPOT = (0.10, 0.05)
R.MAX_STEPS_RUN = MAX_STEPS          # probe76 sets 10**6 at import; the budget check in run_abl70.Ep.step reads this
R.GOAL = GOAL                        # run_abl70.Ep.run_goal_pi05 reads this


def png(img):
    b = io.BytesIO(); Image.fromarray(img).save(b, format="PNG"); return b.getvalue()


def grasp_empty_drawer(ep, lvl):
    """the opened drawer holds no pudding (BLIND or a Qwen false "visible"): make the same top-down grasp at the spot where the
    states put the pudding (drawer region site + (0, +0.03, 0)), as run_abl70.retrieve_place does for an empty drawer, instead of
    PL.grasp_from_drawer, which would aim at the real pudding inside the OTHER (closed) drawer. Always ends without the object."""
    p = ep.d.site(f"{R.CAB}_{lvl}_region").xpos.copy() + np.array([0, 0.03, 0.0]); p[0] = ep.drawer_inner_x(lvl)
    Rg = R.rot_z(np.pi / 2) @ ep.R_down
    ep.goto(np.array([*ep.eef()[:2], 1.30]), R.G_OPEN, "pre_grasp", Rg)
    ep.goto(np.array([p[0], p[1], 1.30]), R.G_OPEN, "pre_grasp", Rg)
    ep.goto(p + np.array([0, 0, 0.008]), R.G_OPEN, "grasp", Rg, n=150)
    ep.hold(R.G_CLOSE, 15, "grasp")
    ep.goto(ep.eef() + np.array([0, 0, 0.18]), R.G_CLOSE, "lift", Rg)
    ep.hold(R.G_OPEN, 10, "release_empty")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=CONDS); ap.add_argument("--idx", default="0-59")
    ap.add_argument("--states", default="main77"); ap.add_argument("--out", default=None)
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8077)))
    ap.add_argument("--qwen-port", type=int, default=int(os.environ.get("QWEN_PORT", 6077)))
    a = ap.parse_args()
    out = pathlib.Path(a.out or HERE / "main" / "runs" / a.states) / a.cond; out.mkdir(parents=True, exist_ok=True)
    Z = np.load(HERE / "main" / "init_states_hidden" / f"{a.states}.npz")
    env = P.make_env(256); env.seed(7)
    from openpi_client import websocket_client_policy as _wcp
    client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port)
    use_qwen = a.cond in ("QWEN", "QWEN_OBJ", "BLIND")
    if use_qwen:
        from multiprocessing.connection import Client
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, hi + 1):
        stem = out / f"{a.cond}_{i:02d}"
        if pathlib.Path(f"{stem}.json").exists():
            continue
        t0 = time.time()
        env.reset(); obs = env.set_init_state(Z["states"][i])
        for _ in range(R.WAIT):
            obs, *_ = env.step(R.DUMMY)
        empty, lvl = str(Z["empty"][i]), str(Z["drawer"][i]); occ = S.OTHER[empty]
        vw = cv2.VideoWriter(f"{stem}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (448, 224))
        ep = P.make_ep(env, obs, vw, P.MWS[empty]); ep.client = client; d, m = ep.d, ep.m
        mug0 = d.body(f"{S.MUG}_main").xpos.copy()
        _step = ep.step

        def step_nodone(act, phase, **kw):            # success is our own in_cavity check (G76.bddl's goal is a placeholder)
            r_ = _step(act, phase, **kw); ep.done = False
            if a.cond == "NONE" and ep.k % 10 == 0 and PL.in_cavity(ep, P.MWS[empty])[0]:
                ep.done = True                        # NONE only: stop once the pudding is in the empty microwave
            return r_
        ep.step = step_nodone
        qlog, ev = [], []

        def ask(op):
            img, wimg, _ = ep.view()
            c = Client(("127.0.0.1", a.qwen_port), authkey=b"q77")
            try:
                c.send(dict(op=op, front=png(img), wrist=png(wimg))); r = c.recv()
            finally:
                c.close()
            r.update(op=op, k=ep.k); qlog.append(r); return r

        def truth(name):                               # >= 20 px in either camera = 1, 0 = 0, otherwise None (as the calibration)
            px = [S.pix(ep.obs, m, c_, name) for c_ in P.CAMS]
            return px, (1 if max(px) >= 20 else (0 if max(px) == 0 else None))

        got, placed, reason = False, False, None
        try:
            if a.cond == "NONE":
                ep.run_goal_pi05()
            else:
                if a.cond == "ORACLE":
                    d_order, m_order = [lvl], [empty]
                else:
                    ld = ask("loc_drawer"); d_order = sorted(["top", "middle"], key=lambda z: -ld["probs"]["a" if z == "top" else "b"])
                    lm = ask("loc_mw"); m_order = sorted(["lower", "upper"], key=lambda z: -lm["probs"]["a" if z == "lower" else "b"])
                if a.cond == "BLIND":
                    d_order = d_order[:1]
                if a.cond in ("BLIND", "QWEN_OBJ"):
                    m_order = m_order[:1]
                check_d = a.cond in ("QWEN", "QWEN_OBJ"); check_m = a.cond == "QWEN"
                # ---- drawers ----
                for dl in d_order:
                    k0 = ep.k
                    if dl == "top":
                        ep._open_script("top", "open_top"); n_pi = None
                    else:
                        n_pi = ep.open_middle_pi05()
                    q_open = ep.q(dl); ep.back_off(dl); ret = ep.return_arm()
                    e = dict(ev="open_drawer", lvl=dl, right=dl == lvl, by="script" if dl == "top" else "pi05", pi05_steps=n_pi,
                             q_after_open=round(q_open, 4), q_after_return=round(ep.q(dl), 4), reached_open_q=q_open <= R.OPEN_Q,
                             pud_in=ep.cheese_in(dl), ret=ret)
                    take = True
                    if check_d:
                        v = ask("vis"); px, tr = truth(P.OBJ); take = v["p_yes"] >= TAU_OBJ
                        e.update(p_yes=v["p_yes"], answer=v["answer"], decision="take" if take else "skip", px=px, truth=tr)
                    if not take:
                        c_ = PL.close_drawer(ep, dl); ep.return_arm(); e.update(close_q=c_["q_after"], steps=ep.k - k0); ev.append(e); continue
                    if ep.cheese_in(dl):
                        Rg, ok = PL.grasp_from_drawer(ep, dl)
                    else:
                        grasp_empty_drawer(ep, dl); ok = False
                    e.update(grasp_ok=bool(ok))
                    if ok:
                        PL.stage_on_table(ep, Rg, SPOT); ep.return_arm(); got = True
                    c_ = PL.close_drawer(ep, dl); ep.return_arm(); e.update(close_q=c_["q_after"], steps=ep.k - k0); ev.append(e)
                    break
                if not got:
                    reason = "no_object"
                # ---- microwaves ----
                if got:
                    for w in m_order:
                        mw = F.bind_mw(ep, w); k0 = ep.k
                        ep.open_mw(bar_dy=P.BAR_DY[w], clear_back=(w == "upper"), widen_deg=(115.0 if w == "upper" else 90.0)); ep.return_arm()
                        e = dict(ev="open_mw", mw=w, occupied=w == occ, door_deg=ep.door_deg())
                        put = True
                        if check_m:
                            ok_look, err = LK.look(ep, mw, *F.LOOK[w])
                            v = ask("empty"); px, tr = truth(S.MUG); put = v["p_yes"] >= TAU_DEST
                            e.update(look_ok=bool(ok_look), look_err_mm=round(err * 1000, 1), p_empty=v["p_yes"], answer=v["answer"],
                                     decision="place" if put else "skip", mug_px=px, truth_occupied=tr)
                            ep.return_arm()
                        if not put:
                            ep.close_mw_push(); ep.return_arm()
                            e.update(close_door_deg=ep.door_deg(), steps=ep.k - k0); ev.append(e); continue
                        Rg, ok = PL.grasp_from_table(ep); e.update(tgrasp_ok=bool(ok))
                        if ok:
                            e["insert_ok"] = PL.place_pitched(ep, Rg); ep.return_arm(); placed = True
                        e["steps"] = ep.k - k0; ev.append(e); break
                    if not placed and reason is None:
                        reason = "no_place"
        except R.Budget:
            ev.append(dict(ev="budget_or_done", k=ep.k, k_budgeted=ep.k - ep.k_ret)); reason = reason or "budget_or_done"
        vw.release()
        inn, pl = PL.in_cavity(ep, P.MWS[empty]); inn_occ, pl_occ = PL.in_cavity(ep, P.MWS[occ])
        st_d = ep.env.env.object_states_dict
        mug_in_occ = bool(PL.eval_predicate_fn("in", st_d[S.MUG], st_d[f"{P.MWS[occ]}_heating_region"]))
        res = dict(cond=a.cond, i=i, seed=int(Z["seeds"][i]), drawer=lvl, empty=empty, occupied=occ, success=bool(inn), pud=pl,
                   in_occupied=bool(inn_occ), libero_in_occupied=pl_occ["libero_in"], mug_in_occ=mug_in_occ,
                   mug_moved_mm=round(float(np.linalg.norm(d.body(f"{S.MUG}_main").xpos - mug0)) * 1000, 1),
                   got_object=got, placed=placed, reason=reason, events=ev, qwen=qlog,
                   steps=ep.k, steps_return=ep.k_ret, steps_budgeted=ep.k - ep.k_ret, max_steps=MAX_STEPS,
                   drawer_q_end={k: round(ep.q(k), 4) for k in ("top", "middle")}, phases=ep.ph,
                   tau_obj=TAU_OBJ, tau_dest=TAU_DEST, states=a.states, wall_s=round(time.time() - t0, 1))
        np.savez_compressed(f"{stem}.npz", **{k: np.array(v) for k, v in ep.rec.items()})
        json.dump(res, open(f"{stem}.json", "w"), indent=1, default=str)
        print(json.dumps({k: res[k] for k in ("cond", "i", "drawer", "empty", "success", "reason", "steps_budgeted")}), flush=True)
    env.close()


if __name__ == "__main__":
    main()
