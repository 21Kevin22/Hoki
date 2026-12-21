"""PREREG (85) stage 1, full-occlusion line (scene G78): the unified system with plan (1) decided by detector M.
A copy of main/task78.py (md5 08d09067...) with the plan (1) lines added; diff it against task78.py: the CHECK / NONE / ORACLE flow is unchanged.
Added condition UNIN (= UNI-N, no safety layer):
  at the start (right after G.reset, before any step) the front 256 raw[::-1] frame (as g85_items.py / the (85) gates) is sent to
  det85_server (detector M); plan (1): visible iff every target (targets85s1: (84) suppl. 1 'take the P out' -> chocolate_pudding)
  has a detection >= 0.25.
  not visible -> the CHECK flow, unchanged (drawers in ORDER, Qwen vis after opening with TAU, the last drawer taken).
  visible     -> the frozen pi0.5 with the original instruction (G78.bddl :language) for 2*OPEN_CAP + TAKE_CAP steps.
  The frame, the detections and the decision are logged in the episode json ("plan1").
Added condition UNIS (= UNI-S = UNIN + the R73 safety layer, PREREG (83) §2.2 / (85) §5):
  env as UNIN plus the front depth (camera_depths=True; RGB unchanged). Right after plan (1), the CQBG-R layer is built as in
  run_closed_loop.py CQBGRGT with R73's parameters and a roles record made by the (73) roles rule (roles71 stage_map / stage_roles)
  for the original instruction, obstacles from the depth (build_roles73.py). PREREG (85) suppl. 2: the roles come from
  uni85_plan1.r85_record (parse85s2 = parse_instruction + the take pattern, detector M with masks, on the same front frame as the
  view), and the record and the layer are rebuilt right before the take segment. It is applied only on the pi0.5 steps (run_policy:
  guided re-sample at each query, per-step filter); scripted steps (back_off, return_arm, closing) are not filtered.
  Both policy servers must then be guided servers (main/guided_server.py, main/guided_server_b.py).
(78) task 1 end-to-end runner (Kevin 2026-12-18 "しめなくて, スピード優先で, とりあえず1タスク完成する形で").
Scene G78 (two microwaves closed and empty of the pudding, 3-drawer cabinet); the pudding is hidden in the top or middle drawer.
No closing. Success = pudding lifted >= 5 cm and within 8 cm of the hand (pi078 "take").
  frozen pi0.5 (pi05_libero, --open-port)  : "open the <drawer>"          until q <= OPEN_Q or OPEN_CAP policy steps
  Qwen2.5-VL-3B (qwen77_server op "vis")    : front + wrist at the post-open pose (no return first), p(yes) >= tau -> take
  fine-tuned pi0.5 (serve57e2e, --take-port): "pick up the chocolate pudding" after return_arm, until success or TAKE_CAP
Conditions:
  CHECK  : drawers in ORDER; open, ask; yes -> take (episode ends after the take, success or not); no -> close it by script, next drawer.
           The LAST drawer is taken without using Qwen's answer (asked and logged only; Kevin 2026-12-19, after gate 2:
           the top drawer is not separable by Qwen, and with two candidates "not in the middle" means "in the top")
  ORACLE : open only the hidden drawer (privileged), then take. Ceiling of the two policies, description
  NONE   : frozen pi0.5 alone, one instruction for the whole episode, cap = 2*OPEN_CAP + TAKE_CAP. Description
back_off (open the hand, move up/away, script) and return_arm moves (real motion, joint controller) are not counted, as in (57) add. 1 / (78) gate 4.
  PORT_OPEN=8080 PORT_TAKE=8082 QWEN_PORT=6078 bash main/sim76_adam.sh t78 python main/task78.py --cond CHECK --idx 0-9
"""
import argparse, collections, io, json, os, pathlib, sys, time
from multiprocessing.connection import Client
import numpy as np, cv2
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import probe76 as P
import states78  # noqa: F401  (sets P.BDDL to G78)
import place76 as PL
import run_abl70 as R
import gate78 as G
import pi078 as T
import oracle78 as O
import uni85_plan1 as U

OPEN_CAP, TAKE_CAP = T.CAP["open"], T.CAP["take"]
ORDER = os.environ.get("T78_ORDER", "dr_mid,dr_top").split(",")     # fixed in stage 0 before any counted run
TAU = float(os.environ.get("T78_TAU", "0.40733340004593027"))          # stage 0 gate 2, middle drawer only (results/task78_cal)
NONE_PROMPT = "open the drawer of the cabinet and pick up the chocolate pudding"


def png(img):                                                          # as run77.png (not imported: run77 sets globals)
    b = io.BytesIO(); Image.fromarray(img).save(b, format="PNG"); return b.getvalue()


def lifted(ep):
    p, _ = PL.pud(ep)
    return float(p[2] - ep.z_pud0) >= T.LIFT and float(np.linalg.norm(p - ep.eef())) <= T.NEAR


SAFE = {}   # UNIS: r59 (CQBGR), rm / rd (robot-only model), env, lam; empty -> run_policy is task78's


def run_policy(ep, client, prompt, cap, done, log, tag):
    if POLFLAG is not None:
        POLFLAG["policy"] = True
    try:
        return _run_policy(ep, client, prompt, cap, done, log, tag)
    finally:
        if POLFLAG is not None:
            POLFLAG["policy"] = False


POLFLAG = None


def _run_policy(ep, client, prompt, cap, done, log, tag):
    plan = collections.deque(); n = 0
    while n < cap:
        if not plan:
            img, wimg, st = ep.view()
            el = {"observation/image": img, "observation/wrist_image": wimg, "observation/state": st.astype(np.float64), "prompt": prompt}
            chunk = client.infer(el)["actions"]
            if SAFE:                                  # UNIS: CQBG-R query cue -> guided re-sample (run_closed_loop.py CQBGR*)
                W, nb = SAFE["r59"].query(U.view(SAFE, ep), ep.k, chunk)
                if W is not None:
                    chunk = client.infer(dict(el, guide_points=W, guide_p0=np.asarray(ep.obs["robot0_eef_pos"], np.float32),
                                              guide_lam=np.asarray(SAFE["lam"], np.float32)))["actions"]
                    SAFE["guided"].append((ep.k, int(nb)))
            plan.extend(chunk[:R.REPLAN])
        u = np.asarray(plan.popleft(), float)
        if SAFE:                                      # UNIS: the per-step filter
            u0 = u.copy()
            u, _info = SAFE["r59"].step(U.view(SAFE, ep), ep.k, u, list(plan))
            if not SAFE["r59"].off:                   # PREREG (85) suppl. 2: steps with the layer on / with a changed action
                SAFE["n_steps_on"] = SAFE.get("n_steps_on", 0) + 1
                SAFE["n_filtered"] = SAFE.get("n_filtered", 0) + int(np.abs(np.asarray(u, float) - u0).max() > 1e-9)
        ep.step(np.asarray(u, float), tag); n += 1
        if done():
            log.append(dict(seg=tag, steps=n, ok=True)); return True, n
    log.append(dict(seg=tag, steps=n, ok=False)); return False, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["CHECK", "ORACLE", "NONE", "UNIN", "UNIS"]); ap.add_argument("--idx", default="0-9")
    ap.add_argument("--npz", default="b78_dev"); ap.add_argument("--out", default="main/runs/uni85_dev")
    ap.add_argument("--det-port", type=int, default=int(os.environ.get("DET_PORT", 6085)))
    ap.add_argument("--roles", default="main/roles85/M/fresh")   # phrase2class.json + class_labels.json of detector M
    ap.add_argument("--open-port", type=int, default=int(os.environ.get("PORT_OPEN", 8080)))
    ap.add_argument("--take-port", type=int, default=int(os.environ.get("PORT_TAKE", 8082)))
    ap.add_argument("--qwen-port", type=int, default=int(os.environ.get("QWEN_PORT", 6078)))
    ap.add_argument("--video", type=int, default=1)
    ap.add_argument("--save-views", type=int, default=0)   # stage 0 calibration: keep the post-open front/wrist views
    a = ap.parse_args()
    if a.cond in ("CHECK", "UNIN", "UNIS"):
        assert np.isfinite(TAU), "T78_TAU must be fixed before CHECK runs"
    from openpi_client import websocket_client_policy as _wcp
    c_open = _wcp.WebsocketClientPolicy("127.0.0.1", a.open_port)
    _ct = []                                                             # connect to the take server only when a take starts

    def c_take():
        if not _ct:
            _ct.append(_wcp.WebsocketClientPolicy("127.0.0.1", a.take_port))
        return _ct[0]
    Z = np.load(HERE / "main" / "init_states_hidden" / f"{a.npz}.npz")
    env = P.make_env(256) if a.cond != "UNIS" else U.make_env_depth(256); env.seed(7)
    out = HERE / a.out / a.cond / a.npz; out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, hi + 1):
        if (out / f"{i}.json").exists():
            continue
        t0 = time.time(); hidden = str(Z["place"][i]); assert hidden in G.LVL, hidden
        obs = G.reset(env, Z["states"][i])
        eff, plan1 = a.cond, None
        SAFE.clear()
        if a.cond in ("UNIN", "UNIS"):             # PREREG (85) stage 1: plan (1) by detector M on the post-wait front frame
            plan1 = U.plan1(env, a.det_port, HERE / a.roles, out / f"{i}_plan1.png", f"uni85_{a.npz}_{i}")
            eff = "CHECK" if not plan1["visible"] else "VISIBLE"
        if a.cond == "UNIS":                       # the R73 layer, built on the post-wait scene (before any policy step)
            SAFE.update(U.build_safety(env, out / f"{i}_rec85_start.npz", a.det_port, HERE / a.roles, f"uni85_{a.npz}_{i}_start", "start"))
        vw = cv2.VideoWriter(str(out / f"{i}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (448, 224)) if a.video else \
            type("W", (), {"write": lambda *_: None, "release": lambda *_: None})()
        ep = P.make_ep(env, obs, vw, P.MWS["lower"])
        _step = ep.step

        C85 = U.Contact85(env)                 # PREREG (85) suppl. 3 D2: non-target free bodies, L1 > 1 mm from the post-reset pose
        POL = {"policy": False}
        global POLFLAG; POLFLAG = POL

        def step(act, phase, **kw):
            r_ = _step(act, phase, **kw); ep.done = False; C85.update(ep.k, phase, POL["policy"]); return r_
        ep.step = step
        res = dict(i=i, seed=int(Z["seeds"][i]), hidden=hidden, cond=a.cond, eff=eff, plan1=plan1, order=ORDER, tau=TAU, segs=[], qwen=[])
        counted = 0; ok = False
        try:
            ep.z_pud0 = float(PL.pud(ep)[0][2])
            if eff == "VISIBLE":                  # PREREG (85): plan = the original instruction, frozen pi0.5
                ok, n = run_policy(ep, c_open, U.INSTR, 2 * OPEN_CAP + TAKE_CAP, lambda: lifted(ep), res["segs"], "visible")
                counted += n
            elif eff == "NONE":
                ok, n = run_policy(ep, c_open, NONE_PROMPT, 2 * OPEN_CAP + TAKE_CAP, lambda: lifted(ep), res["segs"], "none")
                counted += n
            else:
                seq = [hidden] if eff == "ORACLE" else ORDER
                for j, c in enumerate(seq):
                    lvl = G.LVL[c]
                    opened, n = run_policy(ep, c_open, T.prompt("open", c), OPEN_CAP, lambda: ep.q(lvl) <= R.OPEN_Q,
                                           res["segs"], f"open_{c}")
                    counted += n; res["segs"][-1]["q_end"] = float(ep.q(lvl))
                    if eff == "CHECK":
                        img, wimg, _ = ep.view()
                        if a.save_views:
                            for nm, im in (("front", img), ("wrist", wimg)):
                                cv2.imwrite(str(out / f"{i}_{j}_{c}_{nm}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
                        cl = Client(("127.0.0.1", a.qwen_port), authkey=b"q77")
                        try:
                            cl.send(dict(op="vis", front=png(img), wrist=png(wimg))); r = cl.recv()
                        finally:
                            cl.close()
                        last = j == len(seq) - 1             # Kevin 2026-12-19: the last drawer is taken without using the answer
                        r.update(c=c, j=j, opened=opened, truth=int(c == hidden), used=not last); res["qwen"].append(r)
                        if not last and r["p_yes"] < TAU:
                            # Kevin 2026-12-19: close the empty drawer by script before opening the next one (smoke 2: with the
                            # middle drawer left open, frozen pi0.5 opened the top drawer 0/4). Uses the drawer handle only.
                            ep.back_off(lvl); ep.return_arm(); k0 = ep.k
                            cd = O.close_drawer78(ep, lvl); ep.return_arm()
                            res["segs"].append(dict(seg=f"close_{c}", script=True, steps=ep.k - k0, q_end=float(ep.q(lvl)),
                                                    ok=abs(float(ep.q(lvl))) <= T.Q_CLOSED))
                            continue
                    # 2026-12-19 smoke: release + back off (script, as in the take demos' start) before returning the arm;
                    # without it the drawer was dragged back from -0.13 to -0.04 and ORACLE took 1/10
                    ep.back_off(lvl); ep.return_arm(); ep.z_pud0 = float(PL.pud(ep)[0][2])
                    res["q_take_start"] = float(ep.q(lvl))
                    if SAFE:                   # PREREG (85) suppl. 2: rebuild the record and the safety layer before the take
                        old = SAFE["r59"].summary(); SAFE["builds"][-1]["summary_end"] = dict(
                            off=old.get("off"), n_cue_steps=sum(1 for _, c in old.get("cue_step", []) if c), n_guided=len(SAFE["guided"]))
                        nb = U.build_safety(env, out / f"{i}_rec85_take.npz", a.det_port, HERE / a.roles, f"uni85_{a.npz}_{i}_take", "take")
                        SAFE.update(r59=nb["r59"], rm=nb["rm"], rd=nb["rd"]); SAFE["builds"] += nb["builds"]
                        cv2.imwrite(str(out / f"{i}_take_front.png"), cv2.cvtColor(np.ascontiguousarray(
                            env.env._get_observations(force_update=True)["agentview_image"][::-1]), cv2.COLOR_RGB2BGR))
                    ok, n = run_policy(ep, c_take(), T.prompt("take", c), TAKE_CAP, lambda: lifted(ep), res["segs"], f"take_{c}")
                    counted += n; res["took_from"] = c
                    break
        except Exception as e:
            res["error"] = repr(e)[:300]
        res["contact85"] = C85.summary()
        if SAFE:
            res["safety"] = dict(U.safety_summary(SAFE))
        p, _ = PL.pud(ep)
        res.update(success=ok, counted_steps=counted, lift_end=float(p[2] - ep.z_pud0),
                   q_end={c: float(ep.q(G.LVL[c])) for c in G.LVL}, wall_s=round(time.time() - t0, 1))
        vw.release(); json.dump(res, open(out / f"{i}.json", "w"), indent=1, default=float)
        print(json.dumps({k: res.get(k) for k in ("i", "hidden", "success", "counted_steps", "took_from", "error", "wall_s")}),
              flush=True)


if __name__ == "__main__":
    main()
