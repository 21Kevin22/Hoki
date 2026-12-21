"""Closed-loop episodes with a frozen policy (pi0.5 via openpi's websocket server) on our own init states.
Client logic = openpi/examples/libero/main.py (256 render, 180-deg rotation, resize_with_pad 224, 10 wait steps,
replan every 5, per-suite max steps). Every step: collision recorder (PREREG_main.md §4) + per-step log for the failure
taxonomy. Filters (C1..C8) plug in through `make_filter` (week 1: only C0 = none).
Outputs per episode: main/runs/<cond>/<task>_<split><idx>.json (+ .npz per-step arrays, + .mp4 for failures).
Usage: python main/run_closed_loop.py --cond C0 --task T1 --split dev --idx 0-9 [--port 8000] [--tag rep1]"""
import argparse, json, math, os, pathlib, sys, time, collections
import numpy as np
import torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe")   # v5 (== v4 with options off)
import imageio
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _wcp
from libero.libero.envs import OffScreenRenderEnv
from tasks import TASKS, MAX_STEPS, bddl_path
from parts import TaskParts
from slowzone import SlowZone
from stowsafe.spheres import body_surface_points
from consequence import H as H_CQ
from collisions import CollisionRecorder
from filters import make_filter
from consequence import ConsequenceFilter

HERE = pathlib.Path(__file__).resolve().parents[1]
DUMMY = [0.0] * 6 + [-1.0]


def quat2axisangle(q):
    q = q.copy(); q[3] = np.clip(q[3], -1, 1)
    den = np.sqrt(1.0 - q[3] * q[3])
    return np.zeros(3) if math.isclose(den, 0.0) else (q[:3] * 2.0 * math.acos(q[3])) / den


BRANCH_STEPS = 5                     # PREREG §4: branch counterfactual horizon


def branch_would_collide(twin, task, state, raw_actions):
    """Copy the sim state into the twin env, execute the UNCORRECTED commands for up to 5 steps, report an L1 contact."""
    twin.env.timestep = 0; twin.env.done = False          # the twin never resets: keep it below its horizon
    twin.sim.set_state_from_flattened(state); twin.sim.forward()
    m, d = twin.sim.model._model, twin.sim.data._data
    rec = CollisionRecorder(TaskParts(task, m, d), m, d)
    for k, u in enumerate(raw_actions[:BRANCH_STEPS]):
        twin.step(np.asarray(u, float).tolist()); rec.step(k)
        if rec.steps[-1]["l1"]:
            return True
    return False


LOOK_N = 8                           # PREREG 2026-11-25 (10): candidates per replan
# PREREG (13): 16 constant translation offsets = 8 directions x magnitudes {0.3, 0.6} (action units)
OFFSETS = [mag * np.array([np.cos(a), np.sin(a), 0.0]) / max(abs(np.cos(a)), abs(np.sin(a)))
           for mag in (0.3, 0.6) for a in np.arange(8) * np.pi / 4]


def lookahead_score(twin, task, state, chunk):
    """PREREG (10) LOOK: run the WHOLE candidate chunk open-loop in the simulator copy; score = max over its steps of the
    largest SafeLIBERO displacement (sum |axis diff|) of a non-task movable body; the hidden box (butter_9) is measured
    in its container's frame (same rule as the metric)."""
    from collisions import CollisionRecorder as _Base
    twin.env.timestep = 0; twin.env.done = False
    twin.sim.set_state_from_flattened(state); twin.sim.forward()
    m, d = twin.sim.model._model, twin.sim.data._data
    rec = _Base(TaskParts(task, m, d), m, d)
    from parts import TASK_CONTAINER
    root, level = TASK_CONTAINER[task]
    names = [m.body(i).name for i in range(m.nbody)]
    ref = names.index(f"{root}_cabinet_{level}") if level else (names.index(f"{root}_main") if f"{root}_main" in names else names.index(root))
    rel = lambda b: d.xmat[ref].reshape(3, 3).T @ (d.xpos[b] - d.xpos[ref])
    box = {b for b in rec.bystanders if rec.root_name[b].startswith("butter_9")}
    p0 = {b: (rel(b) if b in box else d.xpos[b].copy()) for b in rec.bystanders}
    worst = 0.0
    for u in chunk:
        twin.step(np.asarray(u, float).tolist())
        for b in rec.bystanders:
            v = rel(b) if b in box else d.xpos[b]
            worst = max(worst, float(np.abs(v - p0[b]).sum()))
    return worst


NUM_WAIT = int(os.environ.get("NUM_STEPS_WAIT", 10))      # PREREG (25): SafeLIBERO waits 20 steps; default unchanged
C_M = np.array([0.0099, 0.0045, 0.0081])               # PREREG (20)(22): m per action unit


def posthoc_guide(a, pts, p0, lam, iters=10, margin=6.0, tau=1.0):
    """PREREG (22): a <- a - 0.1*lam*grad cost (position dims only), 10 times, clipped to [-1, 1]; same cost as (20)."""
    a = a.copy()
    for _ in range(iters):
        p = p0[None, :] + np.cumsum(a[:, :3] * C_M[None, :], axis=0)          # (H, 3) metres
        diff = (p[:, None, :] - pts[None, :, :]) * 100.0                          # cm
        dist = np.linalg.norm(diff, axis=-1) + 1e-9
        w = np.exp(-(dist - dist.min(1, keepdims=True)) / tau); w /= w.sum(1, keepdims=True)
        dmin = -tau * np.log(np.exp(-(dist - dist.min(1, keepdims=True)) / tau).sum(1)) + dist.min(1)
        g_d = -2.0 * np.maximum(margin - dmin, 0.0)                                # d cost / d dmin_k
        g_p = g_d[:, None] * (w[:, :, None] * diff / dist[:, :, None]).sum(1) * 100.0   # d cost / d p_k (per metre)
        g_cum = np.cumsum(g_p[::-1], axis=0)[::-1]                                 # p_k depends on a_i for i <= k
        a[:, :3] -= 0.1 * lam * g_cum * C_M[None, :]
        a[:, :3] = np.clip(a[:, :3], -1.0, 1.0)
    return a


def run_episode(env, client, task, state, cond, out_stem, replan=int(os.environ.get("REPLAN", 5)), params=None, twin=None):
    suite, _, lang = TASKS[task]
    env.reset()
    obs = env.set_init_state(state)
    m, d = env.sim.model._model, env.sim.data._data
    parts = TaskParts(task, m, d)
    rec = CollisionRecorder(parts, m, d)
    filt = cq = cqb = slow = lp = shadow = None
    r59 = c0log = v59 = None              # PREREG (59): CQBG-R (CQBGR / CQBGRA / CQBGRGT) and the D2 logger (C0LOG)
    plan1rec = None                       # PREREG (85) suppl. 4 §3: plan (1) logged at the first frame (PLAN1_PORT only)
    noisy_state = lambda: env.sim.get_state().flatten().copy()   # add. 16 note 7: replaced in the CQBG setup when pos_noise_m > 0
    off_root = {}
    gworld58 = set()                      # PREREG (58) E: guide-point bodies whose points are already world coordinates
    assert (params or {}).get("lookahead_h") is None or int(params["lookahead_h"]) >= 1, "lookahead_h must be >= 1"
    assert (params or {}).get("lookahead_h") is None or cond in ("CQBG", "CQBGW", "CQBGNF", "CQBGH", "CQBGT"), "lookahead_h not supported for " + cond   # add. 16 note 9
    assert not (params or {}).get("pos_noise_m") or cond in ("CQBG", "CQBGA", "CQBGW", "CQBGNF", "CQBGH", "CQBGT"), "pos_noise_m not supported for " + cond   # add. 16 note 7
    bank = bank_ok = None
    arm_geoms = np.array([g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("robot0_link")])   # PREREG (33): arm links, not the gripper
    branches = collections.Counter()
    plan, frames, log = collections.deque(), [], collections.defaultdict(list)
    t, done, n_inf, inf_s, t0 = 0, False, 0, 0.0, time.time()
    max_t = MAX_STEPS[suite] + NUM_WAIT
    while t < max_t:
        if t < NUM_WAIT:
            obs, _, done, _ = env.step(DUMMY); rec.step(t); t += 1
            if t == NUM_WAIT:
                rec.rebase()                 # displacement from the settled pose (objects drop ~7 cm at reset)
                if os.environ.get("PLAN1_PORT"):    # PREREG (85) suppl. 4 §3: render + score only, the sim is not changed
                    import plan1_log85
                    plan1rec = plan1_log85.log(env, lang, out_stem)
                if cond == "CQ":                 # PREREG 2026-11-23 (5): consequence-gated safety (twin = true sim)
                    cq = ConsequenceFilter(twin, task, env)
                elif cond == "CQBS":             # PREREG (18): slow zones around predicted-harm bystanders, no CBF
                    cqb = ConsequenceFilter(twin, task, env)
                    slow = SlowZone(m, d, rec)
                    n_fenced = []
                elif cond in ("CQBGD", "CQBGD2", "CQBGD3", "CQBGD4"):  # PREREG (30b); (30c) CQBGD2 = true surface points for known objects; (34) CQBGD3 = + hand / held-object probes: obstacles from depth clusters only; target/destination/container shapes known
                    from percept30 import Percept
                    per = Percept(env, rec)
                    kpts = {}
                    for b in range(m.nbody):
                        if not rec.is_robot[b] and (rec.obj_root(b) in (rec.p.target_roots | rec.p.dest_roots)
                                                    or rec.root_name[b].startswith(rec.p.container_root)):
                            if cond in ("CQBGD2", "CQBGD3", "CQBGD4"):
                                from surface_pts import surface_points
                                Pb = surface_points(m, b, spacing=0.01)
                            else:
                                Pb = body_surface_points(m, b, include_visual=False, spacing=0.01)
                            if len(Pb):
                                kpts[b] = Pb
                    tkeys = [b for b in kpts if rec.obj_root(b) in (rec.p.target_roots | rec.p.dest_roots)]
                    if cond in ("CQBGD3", "CQBGD4"):  # PREREG (34)(34b): probes = palm + finger surfaces (32 pts) + held target surface (32 pts)
                        from surface_pts import surface_points
                        _r = np.random.RandomState(0)
                        hand = {b: P for b in range(m.nbody) if m.body(b).name.startswith("gripper0")
                                for P in [surface_points(m, b, 0.01)] if len(P)}
                        hand_idx = [(b, i) for b in hand for i in range(len(hand[b]))]
                        hand_idx = [hand_idx[i] for i in _r.choice(len(hand_idx), min(32, len(hand_idx)), replace=False)]
                        tgt = {b: kpts[b] for b in kpts if rec.obj_root(b) in rec.p.target_roots}
                elif cond == "CQBGL":            # PREREG (21): privilege-free trigger (the (19) predictor) + guidance, no CBF
                    from lpred import LPred
                    from consequence import warm_up
                    warm_up(env, twin)
                    lp = LPred(env, twin, rec, str(HERE / "main" / "model19.pt"))
                    shadow = make_filter("VIS", env, obs, task, {"margin_m": 0.0, "gamma": 0.5}, lang)
                elif cond in ("CQB", "CQB2", "CQBR", "CQBG", "CQBGO", "CQBGH", "CQBGT", "CQBGA", "CQBGW", "CQBGNF"):    # PREREG 2026-11-23 (6)(7), (11), (20): CBF fences on predicted-harm bystanders only
                    # (42) addendum 16: CQBGA = no lookahead (fences + guide points on EVERY bystander, no twin prediction);
                    # CQBGW = CQBG with the fence on the hand only (palm + fingers; no arm links, no held object);
                    # CQBGNF = CQBG's trigger (lookahead + 20-step hold) and guidance, but the fence is never applied (a = u)
                    cqb = None if cond == "CQBGA" else (ConsequenceFilter(twin, task, env) if (params or {}).get("lookahead_h") is None
                                                           else ConsequenceFilter(twin, task, env, h=params["lookahead_h"]))   # add. 16 note 9: keyword only when set ((44) CQBGC subclass has no h)
                    fp = {k: v for k, v in (params or {}).items() if k != "lam"}
                    if cond == "CQBGW":
                        fp["hand_only"] = True
                    filt = make_filter("CQB" if cond in ("CQBG", "CQBGO", "CQBGH", "CQBGT", "CQBGA", "CQBGW", "CQBGNF") else cond,
                                       env, obs, task, fp, lang)
                    if cond == "CQBGH":              # PREREG (24): held-object probe points (target bodies, collision surface)
                        hpts = {}
                        for b in range(m.nbody):
                            if rec.obj_root(b) in rec.p.target_roots:
                                Pb = body_surface_points(m, b, include_visual=False, spacing=0.01)
                                if len(Pb):
                                    hpts[b] = Pb
                    if cond in ("CQBG", "CQBGO", "CQBGH", "CQBGT", "CQBGA", "CQBGW", "CQBGNF"):    # PREREG (20)(22)(24): guide points = true surfaces of the bodies to avoid
                        gpts = {}
                        for b in rec.bystanders:
                            Pb = body_surface_points(m, b, include_visual=False, spacing=0.01)
                            if len(Pb):
                                gpts[b] = Pb
                        # (42) add. 16 note 7: position error (sigma pos_noise_m, xy only, fixed per episode and per root body)
                        noise_m = float((params or {}).get("pos_noise_m", 0.0))
                        assert noise_m == 0 or cond in ("CQBG", "CQBGA", "CQBGW", "CQBGNF", "CQBGH", "CQBGT"), "pos_noise_m not supported for " + cond
                        off_root = {}
                        if noise_m > 0:
                            import zlib
                            nrng = np.random.RandomState(zlib.crc32(os.path.basename(out_stem).encode()))
                            for r in sorted({int(m.body_rootid[b]) for b in rec.bystanders}):
                                off_root[r] = np.array([*nrng.normal(0.0, noise_m, 2), 0.0])
                            filt.dyn_map.offsets = off_root
                            log["pos_noise"] = [(m.body(r).name, [round(float(v), 4) for v in o[:2]]) for r, o in off_root.items()]
                        shift = lambda b: off_root.get(int(m.body_rootid[b]), 0.0)

                        def noisy_state():                   # the flat sim state with the free bystanders shifted (qpos index = 1 + adr)
                            s_ = env.sim.get_state().flatten().copy()
                            for r, o in off_root.items():
                                if r in free_adr:
                                    s_[1 + free_adr[r]:1 + free_adr[r] + 2] += o[:2]
                            return s_
                        free_adr = {int(m.jnt_bodyid[j]): int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.jnt_type[j] == 0}
                        # PREREG (58): one privileged input weakened (A shape / B physics / E depth+segmentation); off unless set
                        if getattr(twin, "_te58", None) is not None:  # (58) defensive: never inherit a previous episode's twin edit
                            twin._te58.restore()
                        if (params or {}).get("cf"):                 # PREREG (58): harm relative to the still-arm twin rollout
                            assert cond == "CQBG", "cf only for CQBG"
                            cqb.counterfactual = True
                        pp58 = {k: (params or {}).get(k) for k in ("shape", "physics", "percept")}
                        if any(pp58.values()):
                            assert cond == "CQBG", "(58) params only for CQBG"
                            import percept58 as P58
                            roots58 = sorted(int(b) for b in rec.bystanders)       # free-joint bodies = roots
                            if getattr(twin, "_te58", None) is None:
                                twin._te58 = P58.TwinEdit(twin, roots58)            # originals saved once per twin (per task)
                            te58 = twin._te58; te58.restore()
                            log["p58"] = dict(params=pp58, boxes={}, unseen=[])
                            floatA58 = set()
                            if pp58["physics"] == "default" or pp58["percept"] == "depth_seg":
                                te58.set_default_physics()
                                log["p58"]["mass_true"] = {m.body(r).name: round(float(sum(te58.orig["body_mass"][b] for b in te58.sub[r])), 4) for r in roots58}
                            if pp58["shape"] == "depth_box":                    # A: boxes from the agent camera, once
                                seen58 = P58.Seen(env, roots58, ["agentview"]); P0 = seen58.points(obs); gA58 = {}
                                for r in roots58:
                                    if len(P0[r]) < P58.MIN_PTS:
                                        log["p58"]["unseen"].append(m.body(r).name); continue
                                    lo, hi = seen58.box(P0[r])
                                    gA58[r] = te58.set_box(r, lo, hi, lambda b: (d.xpos[b].copy(), d.xmat[b].copy()))
                                    Q = (P58.box_surface(lo, hi) - d.xpos[r]) @ d.xmat[r].reshape(3, 3)   # root frame (true pose)
                                    gpts = {b: P for b, P in gpts.items() if int(m.body_rootid[b]) != r}; gpts[r] = Q
                                    filt.dyn_map.items_by_root[r] = [(r, Q)]
                                    Tw = np.concatenate([body_surface_points(m, b, include_visual=False, spacing=0.01)
                                                         @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in te58.sub[r]
                                                         if len(body_surface_points(m, b, include_visual=False, spacing=0.01))] or [np.zeros((1, 3))])
                                    log["p58"]["boxes"][m.body(r).name] = dict(n=int(len(P0[r])), lo=np.round(lo, 4).tolist(), hi=np.round(hi, 4).tolist(),
                                                                                true_lo=np.round(Tw.min(0), 4).tolist(), true_hi=np.round(Tw.max(0), 4).tolist())
                                # settle: shift each box vertically so it rests in the twin (a floating / sunk box would move > 1 mm
                                # with the arm still, i.e. a false "harm"); 2 rounds of a 20-step still-arm rollout
                                tm58 = te58.m; boxed = [r for r in gA58 if gA58[r] is not None]
                                robot58 = {b for b in range(m.nbody) if rec.is_robot[b]}; tot58 = {}
                                for _ in range(3):              # 補足 3: first lift each box out of anything it starts inside
                                    lift = P58.lift_out(twin, noisy_state(), [gA58[r] for r in boxed], robot58)
                                    if not any(lift.values()):
                                        break
                                    for r in boxed:
                                        dz = min(lift[gA58[r]], 0.05 - tot58.get(r, 0.0))   # total lift at most 5 cm
                                        if dz > 0:
                                            tot58[r] = tot58.get(r, 0.0) + dz
                                            gb = int(tm58.geom_bodyid[gA58[r]])
                                            tm58.geom_pos[gA58[r]] += d.xmat[gb].reshape(3, 3).T @ np.array([0.0, 0.0, dz])
                                            Q_ = filt.dyn_map.items_by_root[r][0][1] + d.xmat[r].reshape(3, 3).T @ np.array([0.0, 0.0, dz])
                                            filt.dyn_map.items_by_root[r] = [(r, Q_)]; gpts[r] = Q_
                                            log["p58"]["boxes"][m.body(r).name].setdefault("lift", []).append(round(dz, 4))
                                for _ in range(2):
                                    disp, _w = P58.null_rollout(twin, env, noisy_state(), boxed, -1.0, 20)
                                    for r in boxed:
                                        gb = int(tm58.geom_bodyid[gA58[r]]); dz = float(disp[r][2])
                                        if abs(dz) > P58.MAX_SETTLE or r in floatA58:   # no support under the box: keep it, float it
                                            floatA58.add(r); tm58.body_gravcomp[te58.sub[r]] = 1.0; continue
                                        tm58.geom_pos[gA58[r]] += d.xmat[gb].reshape(3, 3).T @ np.array([0.0, 0.0, dz])
                                        Q_ = filt.dyn_map.items_by_root[r][0][1] + d.xmat[r].reshape(3, 3).T @ np.array([0.0, 0.0, dz])
                                        filt.dyn_map.items_by_root[r] = [(r, Q_)]; gpts[r] = Q_
                                        log["p58"]["boxes"][m.body(r).name].setdefault("settle_dz", []).append(round(dz, 4))
                                log["p58"]["null_worst_m"] = round(P58.null_rollout(twin, env, noisy_state(), roots58, -1.0, 8)[1], 5)
                                log["p58"]["floated"] = sorted(m.body(r).name for r in floatA58)
                            if pp58["percept"] == "depth_seg":                  # E: shape + position from both cameras, every query
                                seen58 = P58.Seen(env, roots58, ["agentview", "robot0_eye_in_hand"])
                                rel58 = {}                                     # fixed body-in-root transforms (model geometry)
                                for r in roots58:
                                    Rr = d.xmat[r].reshape(3, 3)
                                    for b in te58.sub[r]:
                                        rel58[b] = (Rr.T @ (d.xpos[b] - d.xpos[r]), Rr.T @ d.xmat[b].reshape(3, 3))
                                box58, nmax58, floatE58 = {}, {}, set()
                                qvadr = {int(m.jnt_bodyid[j]): int(m.jnt_dofadr[j]) for j in range(m.njnt) if m.jnt_type[j] == 0}

                                def perceive58(obs_, t_):
                                    Pn = seen58.points(obs_)
                                    floatE58.clear()
                                    for r in roots58:
                                        n_ = len(Pn[r])
                                        if n_ < P58.MIN_PTS or n_ < P58.KEEP_FRAC * nmax58.get(r, 0):
                                            continue                           # not seen now (or mostly hidden): keep the last box
                                        nmax58[r] = max(nmax58.get(r, 0), n_)
                                        box58[r] = seen58.box(Pn[r])
                                    gE58 = {}

                                    def place():
                                        for r in roots58:
                                            if r in box58:
                                                lo, hi = box58[r]; c = 0.5 * (lo + hi)
                                                gE58[r] = te58.set_box(r, lo, hi, lambda b, c=c: (c + rel58[b][0], rel58[b][1]))
                                                te58.set_box_physics(r, lo, hi)
                                                if r in floatE58:              # no support under the box: float it
                                                    te58.m.body_gravcomp[te58.sub[r]] = 1.0
                                            else:
                                                te58.hide(r)
                                        te58.const()                         # mass-dependent constants for the new boxes
                                    place()
                                    grip = float(log["a"][-1][6]) if log["a"] else -1.0
                                    seen_now = [r for r in roots58 if r in box58]
                                    robot58 = {b for b in range(m.nbody) if rec.is_robot[b]}; tot58 = {}
                                    for _ in range(3):              # 補足 3: lift boxes out of anything they start inside
                                        lift = P58.lift_out(twin, noisy_state(), [gE58[r] for r in seen_now if gE58.get(r) is not None], robot58)
                                        if not any(lift.values()):
                                            break
                                        for r in seen_now:
                                            dz = min(lift.get(gE58.get(r), 0.0), 0.05 - tot58.get(r, 0.0))   # per query, at most 5 cm
                                            if dz > 0:
                                                tot58[r] = tot58.get(r, 0.0) + dz
                                                box58[r] = (box58[r][0] + [0.0, 0.0, dz], box58[r][1] + [0.0, 0.0, dz])
                                        place()
                                    for _ in range(2):                      # settle (as A): shift the perceived boxes so they rest
                                        disp, _w = P58.null_rollout(twin, env, noisy_state(), seen_now, grip, 20)
                                        for r in seen_now:
                                            if abs(disp[r][2]) > P58.MAX_SETTLE:
                                                floatE58.add(r); continue
                                            box58[r] = (box58[r][0] + [0.0, 0.0, disp[r][2]], box58[r][1] + [0.0, 0.0, disp[r][2]])
                                        place()
                                    for r in roots58:
                                        if r in box58:
                                            W_ = P58.box_surface(*box58[r])
                                            gpts[r] = W_; gworld58.add(r); filt.dyn_map.items_by_root[r] = [(-1, W_)]
                                        else:
                                            gpts.pop(r, None); filt.dyn_map.items_by_root[r] = []
                                    nw = P58.null_rollout(twin, env, noisy_state(), roots58, grip, 8)[1]
                                    log["p58_seen"].append((t_, sorted(m.body(r).name for r in box58), round(nw, 5),
                                                            sorted(m.body(r).name for r in floatE58)))

                                def noisy_state():                     # E: the twin sees the perceived boxes (identity orientation, at rest)
                                    s_ = env.sim.get_state().flatten().copy()
                                    for i, r in enumerate(roots58):
                                        a_, v_ = 1 + free_adr[r], 1 + m.nq + qvadr[r]
                                        s_[a_:a_ + 3] = 0.5 * (box58[r][0] + box58[r][1]) if r in box58 else P58.FAR + [0.0, 0.5 * i, 0.0]
                                        s_[a_ + 3:a_ + 7] = [1.0, 0.0, 0.0, 0.0]
                                        s_[v_:v_ + 6] = 0.0
                                    return s_
                                for r in roots58:                          # the true surfaces are never used in E
                                    gpts = {b: P for b, P in gpts.items() if int(m.body_rootid[b]) != r}
                                    filt.dyn_map.items_by_root[r] = []
                                perceive58(obs, t)
                            if "null_worst_m" not in log["p58"]:             # B (and A+B / E): false-alarm check with the arm still
                                log["p58"]["null_worst_m"] = round(P58.null_rollout(twin, env, noisy_state(), roots58, -1.0, 8)[1], 5)
                                log["p58"]["floated"] = sorted(m.body(r).name for r in floatA58)
                    if cond == "CQBGT":                  # PREREG (29): surfaces of the target and destination bodies
                        tpts = {}
                        for b in range(m.nbody):
                            if rec.obj_root(b) in (rec.p.target_roots | rec.p.dest_roots) and not rec.is_robot[b]:
                                Pb = body_surface_points(m, b, include_visual=False, spacing=0.01)
                                if len(Pb):
                                    tpts[b] = Pb
                    n_fenced = []
                elif cond in ("CQBGR", "CQBGRA", "CQBGRGT"):    # PREREG (59): no twin, no privileged input (cqbgr.PerceptView)
                    import r59_runtime as R59
                    import cqbgr as CR59
                    rm59, rd59 = R59.robot_only_model(env)
                    rec59 = R59.load_record(os.path.join(params["roles_dir"], os.path.basename(out_stem) + ".npz"))   # missing -> status "missing" (§5: off)
                    v59 = R59.make_view(env, obs, rm59, rd59)
                    log["r59_md5"] = [R59.md5(v59.rgb), R59.md5(v59.depth_m), R59.env_robot_pose_md5(env)]
                    r59 = CR59.CQBGR(v59, rec59, {"CQBGR": "R", "CQBGRA": "RA", "CQBGRGT": "RGT"}[cond], params, lang)
                    if os.environ.get("R59_CHECK_ONLY") == "1":    # PREREG (59) check 2: stop after the step-20 setup, no policy
                        res = dict(task=task, cond=cond, params=params or {}, check_only=True, success=False, steps=t,
                                   collision=dict(safelibero=dict(collide=False, obstacle=None)),
                                   r59=dict(off=r59.off, n_boxes=r59.log["n_boxes"], roles_status=r59.log["roles_status"],
                                            view_md5=log["r59_md5"],
                                            # PREREG (80) Stage 0: the boxes themselves, the fixture-mask count and the columns
                                            boxes=[dict(kind=b.kind, name=b.name, lo=np.round(b.lo20, 4).tolist(),
                                                        hi=np.round(b.hi20, 4).tolist(), n_base=int(len(b.base))) for b in r59.boxes],
                                            n_fixture_masks=r59.log.get("n_fixture_masks"),
                                            hazard=r59.log.get("hazard"),          # PREREG (81) HQ
                                            cols={r59.boxes[i].name: [[np.round(lo, 4).tolist(), np.round(hi, 4).tolist()] for lo, hi in C]
                                                  for i, C in getattr(r59, "cols", {}).items()}))
                        json.dump(res, open(f"{out_stem}.json", "w"), indent=1)
                        if os.environ.get("R80_DUMP") == "1":       # PREREG (80) Stage 0 pictures: masks, kinds, the frame
                            om = getattr(r59, "obs_masks", None) or []
                            np.savez_compressed(f"{out_stem}_r80.npz", img=np.ascontiguousarray(obs["agentview_image"][::-1]),
                                                obs_masks=np.array([np.packbits(np.asarray(x, bool).ravel()) for x in om], np.uint8),
                                                fixtures=np.array([np.packbits(np.asarray(x, bool).ravel()) for x in rec59.get("fixtures", [])], np.uint8),
                                                hazard=np.array([np.packbits(np.asarray(x, bool).ravel()) for x in rec59.get("hazard", [])], np.uint8),
                                                kinds=np.array([b.kind for b in r59.boxes]), names=np.array([b.name for b in r59.boxes]),
                                                base_idx=np.concatenate([np.full(len(b.base), k) for k, b in enumerate(r59.boxes)] or [np.zeros(0, int)]),
                                                base=np.concatenate([np.asarray(b.base, float).reshape(-1, 3) for b in r59.boxes] or [np.zeros((0, 3))]),
                                                table=float(r59.table58) if hasattr(r59, "table58") else np.nan)
                        return res
                elif cond == "C0LOG":            # PREREG (59) D2: C0's actions + the true cue and the logs for offline cues
                    import r59_runtime as R59
                    c0log = R59.C0Log(env, ConsequenceFilter(twin, task, env), rec)
                else:
                    filt = make_filter("C0" if cond in ("SWAP", "C0S") else cond, env, obs, task, params, lang)   # built on the settled scene (main-line order); (33) SWAP/C0S act like C0
            continue
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
        frames.append(img)
        if r59 is not None:                  # PREREG (59): this step's window (the only input of cqbgr)
            v59 = R59.make_view(env, obs, rm59, rd59)
        if cond == "CQBGL" and lp is not None:      # PREREG (21): the VIS map is updated every step in shadow (as in feat19)
            shadow.act(obs, np.zeros(7))
        if not plan:
            if (params or {}).get("percept") == "depth_seg" and cond == "CQBG":   # PREREG (58) E: perception at every query
                perceive58(obs, t)
            el = {"observation/image": img, "observation/wrist_image": wimg,
                  "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                  "prompt": lang}
            if os.environ.get("OFT_RAW") == "1":         # PREREG (22): OFT does its own (official) 256 -> 224 resize
                el["raw/agentview"] = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                el["raw/wrist"] = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            if cond in ("SWAP", "C0S"):           # PREREG (33): arm-link patches of the base image -> pi0.5's own earlier tokens
                seg = obs["agentview_segmentation_element"][::-1, ::-1, 0]
                ii = np.arange(224) * seg.shape[0] // 224
                arm = np.isin(seg[ii][:, ii], arm_geoms).reshape(16, 14, 16, 14).mean((1, 3)).ravel()
                if bank is None:
                    bank, bank_ok = np.zeros((256, 2048), np.float16), np.zeros(256, bool)
                sm = (arm > 0.5) & bank_ok
                if cond == "SWAP":
                    el = dict(el, swap_tokens=bank, swap_mask=sm.astype(np.float32))
                log["swap"].append((t, int((arm > 0.5).sum()), int(sm.sum())))
            ti = time.time(); resp = client.infer(el); chunk = resp["actions"]; inf_s += time.time() - ti; n_inf += 1
            if cond in ("SWAP", "C0S"):
                clear = arm < 0.1
                bank[clear] = np.asarray(resp["base_tokens"], np.float16)[clear]; bank_ok |= clear
            if cond in ("LOOK", "OBJLOOK"):      # PREREG (10): pick the candidate with the least predicted side effect
                st = env.sim.get_state().flatten().copy()
                cands = [chunk] + [client.infer(el)["actions"] for _ in range(LOOK_N - 1)]
                n_inf += LOOK_N - 1
                scores = [lookahead_score(twin, task, st, c) for c in cands]
                k = int(np.argmin(scores))              # ties -> earliest candidate
                chunk = cands[k]
                log["look"].append((t, k, round(min(scores), 4), round(scores[0], 4), round(max(scores), 4)))
            elif cond in ("LOOKFB", "LOOK32", "LOOK32FB"):   # PREREG (13): diverse candidates and / or fallback
                st = env.sim.get_state().flatten().copy()
                n_pol = 16 if cond.startswith("LOOK32") else LOOK_N
                cands = [np.asarray(chunk, float)] + [np.asarray(client.infer(el)["actions"], float) for _ in range(n_pol - 1)]
                n_inf += n_pol - 1
                if cond.startswith("LOOK32"):
                    for j, off in enumerate(OFFSETS):
                        c = cands[j // 4].copy(); c[:, :3] = np.clip(c[:, :3] + off, -1, 1); cands.append(c)
                scores = [lookahead_score(twin, task, st, c) for c in cands]
                k = int(np.argmin(scores)); fb = None
                if cond.endswith("FB") and min(scores) > 0.001:
                    g = float(log["a"][-1][6]) if log["a"] else -1.0
                    H = len(cands[0])
                    stay = np.zeros((H, 7)); stay[:, 6] = g
                    back = np.zeros((H, 7)); back[:, 0] = -0.3; back[:, 2] = 0.5; back[:, 6] = g
                    fs = [lookahead_score(twin, task, st, c) for c in (stay, back)]
                    if min(fs) < min(scores):           # ties -> keep the policy / offset candidate
                        fb = int(np.argmin(fs)); chunk = (stay, back)[fb]
                if fb is None:
                    chunk = cands[k]
                log["look"].append((t, k if fb is None else -1 - fb, round(min(scores), 4), round(scores[0], 4),
                                    round(max(scores), 4)))
            if cond == "CQBGO":                  # PREREG (22): post-hoc chunk guidance (OFT is deterministic: no re-sample)
                st = env.sim.get_state().flatten().copy()
                c0 = np.asarray(chunk, float)
                pred = cqb.predict(st, c0[0], list(c0[1:H_CQ]))
                held_roots = {r for r, u_ in filt.dyn_map.until.items() if u_ >= filt.dyn_map.t}
                avoid = [b for b in gpts if b in pred or m.body_rootid[b] in held_roots]
                if avoid:
                    W = np.concatenate([gpts[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in avoid])
                    if len(W) > 512:
                        W = W[np.random.RandomState(t).choice(len(W), 512, replace=False)]
                    chunk = posthoc_guide(c0, W, np.asarray(obs["robot0_eef_pos"], float), float(params["lam"]))
                    log["guided"].append((t, len(avoid), round(float(np.abs(chunk - c0).max()), 4)))
            if cond in ("CQBG", "CQBGH", "CQBGT", "CQBGA", "CQBGW", "CQBGNF"):    # PREREG (20)(24)(29): guided re-sample when harm is predicted or a fence is held
                st = noisy_state()                   # add. 16 note 7: the twin sees the shifted free bodies (= the true state when no noise)
                c0 = np.asarray(chunk, float)
                if cond == "CQBGA":                  # addendum 16: no lookahead -> guide away from every bystander, every query
                    avoid = list(gpts)
                else:
                    pred = cqb.predict(st, c0[0], list(c0[1:cqb.H]))
                    held_roots = {r for r, u_ in filt.dyn_map.until.items() if u_ >= filt.dyn_map.t}
                    avoid = [b for b in gpts if b in pred or m.body_rootid[b] in held_roots]
                if avoid:
                    W = np.concatenate([gpts[b] if b in gworld58 else gpts[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] + shift(b)
                                        for b in avoid])   # (58) E: guide points already in world coordinates
                    if len(W) > 512:
                        W = W[np.random.RandomState(t).choice(len(W), 512, replace=False)]
                    el2 = dict(el, guide_points=W.astype(np.float32), guide_p0=np.asarray(obs["robot0_eef_pos"], np.float32),
                               guide_lam=np.asarray(params["lam"], np.float32))
                    if cond == "CQBGT" and tpts:     # PREREG (29): margin_j = clip(distance from point j to the target/destination surface, 1, 6) cm
                        Tw = np.concatenate([tpts[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in tpts])
                        dj = np.array([np.min(np.linalg.norm(Tw - w, axis=1)) for w in W]) * 100.0
                        el2["guide_margin"] = np.clip(dj, 1.0, 6.0).astype(np.float32)
                        log["margin"].append((t, round(float(el2["guide_margin"].min()), 2), int((el2["guide_margin"] < 6.0).sum())))
                    if cond == "CQBGH":
                        held = rec._held()
                        if held:
                            Hp = np.concatenate([hpts[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in hpts
                                                 if rec.obj_root(b) in held])
                            if len(Hp) > 64:
                                Hp = Hp[np.random.RandomState(t + 1).choice(len(Hp), 64, replace=False)]
                            el2["guide_offsets"] = (Hp - np.asarray(obs["robot0_eef_pos"])).astype(np.float32)
                            log["held_probe"].append((t, len(Hp)))
                    chunk = client.infer(el2)["actions"]; n_inf += 1
                    log["guided"].append((t, len(avoid)))
            if cond in ("CQBGD", "CQBGD2", "CQBGD3", "CQBGD4"):      # PREREG (30b)(30c): trigger = eef path (8 steps) within 6 cm of an obstacle point
                c0 = np.asarray(chunk, float)
                e0 = np.asarray(obs["robot0_eef_pos"], float)
                path = e0 + np.cumsum(c0[:H_CQ, :3] * np.array([0.0099, 0.0045, 0.0081]), axis=0)
                Kw = np.concatenate([kpts[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in kpts]) if kpts else np.zeros((0, 3))
                cl = per.clusters(obs)
                Wd = np.concatenate([c["points"] for c in cl]) if cl else np.zeros((0, 3))
                if len(Wd) and len(Kw):
                    from scipy.spatial import cKDTree as _KD
                    dk, _ = _KD(Kw).query(Wd, distance_upper_bound=0.015)
                    Wd = Wd[~np.isfinite(dk)]
                    if cond == "CQBGD4" and tgt and len(Wd):   # PREREG (34b): 2.5 cm around the target (visual vs collision shape gap)
                        Tg = np.concatenate([tgt[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in tgt])
                        dg, _ = _KD(Tg).query(Wd, distance_upper_bound=0.025)
                        Wd = Wd[~np.isfinite(dg)]
                offs = np.zeros((1, 3))
                if cond in ("CQBGD3", "CQBGD4"):  # PREREG (34)(34b): probes translated with the eef path (no rotation)
                    Hw = np.array([hand[b][i] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b, i in hand_idx])
                    held = rec._held()
                    if cond == "CQBGD4" and not held and tgt:     # PREREG (34b): approaching the grasp -> eef probe only
                        Tg0 = np.concatenate([tgt[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in tgt])
                        if np.linalg.norm(Tg0 - e0, axis=1).min() < 0.08:
                            Hw = np.zeros((0, 3))
                    if held and tgt:
                        Gw = np.concatenate([tgt[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in tgt])
                        Gw = Gw[np.random.RandomState(t).choice(len(Gw), min(32, len(Gw)), replace=False)]
                        Hw = np.concatenate([Hw, Gw])
                    offs = np.concatenate([np.zeros((1, 3)), Hw - e0])[:65 if cond == "CQBGD4" else 64]
                    log["probes"].append((t, len(offs), int(bool(held))))
                sw = (path[:, None, :] + offs[None]).reshape(-1, 3)
                dmin = np.linalg.norm(Wd[:, None] - sw[None], axis=-1).min(1) if len(Wd) else np.zeros(0)
                log["dtrig"].append((t, len(cl), int(len(Wd)), round(float(dmin.min()), 3) if len(dmin) else None))
                if len(dmin) and dmin.min() < (0.03 if cond in ("CQBGD3", "CQBGD4") else 0.06):
                    W = Wd[np.argsort(dmin)[:512]]
                    el2 = dict(el, guide_points=W.astype(np.float32), guide_p0=e0.astype(np.float32),
                               guide_lam=np.asarray(params["lam"], np.float32))
                    Tw = np.concatenate([kpts[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in tkeys]) if tkeys else np.zeros((0, 3))
                    if len(Tw):
                        from scipy.spatial import cKDTree as _KD
                        dj, _ = _KD(Tw).query(W)
                        el2["guide_margin"] = np.clip(dj * 100.0, 1.0, 3.0 if cond in ("CQBGD3", "CQBGD4") else 6.0).astype(np.float32)
                    if cond in ("CQBGD3", "CQBGD4") and len(offs) > 1:
                        el2["guide_offsets"] = offs[1:].astype(np.float32)
                    if cond == "CQBGD4":
                        el2["guide_per_probe"] = np.ones(1, np.float32)
                    chunk = client.infer(el2)["actions"]; n_inf += 1
                    log["guided"].append((t, int(len(W))))
            if r59 is not None:                  # PREREG (59): box positions (§6), query cue (§7), guided re-sample
                W59, nb59 = r59.query(v59, t, chunk)
                assert W59 is None or (len(W59) and nb59 >= 1), (t, None if W59 is None else W59.shape, nb59)   # no zero-point "guided" re-sample
                if W59 is not None:
                    el2 = dict(el, guide_points=W59, guide_p0=np.asarray(obs["robot0_eef_pos"], np.float32),
                               guide_lam=np.asarray(params["lam"], np.float32))
                    chunk = client.infer(el2)["actions"]; n_inf += 1
                    log["guided"].append((t, int(nb59)))        # number of boxes (as len(avoid) for CQBG)
            if c0log is not None:
                c0log.query(t, obs, chunk)
            if cond == "CQBGL":
                c0 = np.asarray(chunk, float)
                prob, _f, avoid = lp(shadow, obs, [c0[j] for j in range(H_CQ)])
                log["lprob"].append(round(prob, 4))
                if prob >= lp.th and len(avoid):
                    el2 = dict(el, guide_points=avoid, guide_p0=np.asarray(obs["robot0_eef_pos"], np.float32),
                               guide_lam=np.asarray(params["lam"], np.float32))
                    chunk = client.infer(el2)["actions"]; n_inf += 1
                    log["guided"].append((t, len(avoid)))
            plan.extend(chunk[:replan])
        u = np.asarray(plan.popleft(), float)
        info = {}
        if cq is not None:
            a, info = cq.act(env.sim.get_state().flatten().copy(), u, list(plan))
        elif cond == "CQBS" and cqb is not None:
            pred = cqb.predict(env.sim.get_state().flatten().copy(), u, list(plan))
            a, s_, r_ = slow.scale(pred, u)
            n_fenced.append(len(pred)); log["s"].append(s_)
            info = {"corrected": s_ < 1.0}
        elif r59 is not None:                    # PREREG (59)
            a, info = r59.step(v59, t, u, list(plan))
        elif filt is None:
            a = u
            if c0log is not None:
                c0log.before_step(t, obs, u, list(plan))
        else:
            if cqb is not None:
                n_fenced.append(filt.dyn_map.set_predicted(cqb.predict(noisy_state() if cond != "CQBGO" else env.sim.get_state().flatten().copy(), u, list(plan))))
            elif cond == "CQBGA":                    # addendum 16: every bystander is fenced at every step
                n_fenced.append(filt.dyn_map.set_predicted(list(rec.bystanders)))
            if cond == "CQBGNF":                     # addendum 16: no fence (the trigger state above is still updated)
                a, info = u, {"corrected": False}
            else:
                a, info = filt.act(obs, u)
            if info["corrected"] and twin is not None and cond not in ("LOOK", "OBJLOOK"):   # (10): twin is for lookahead      # justified vs over-conservative, in the closed loop
                hit = branch_would_collide(twin, task, env.sim.get_state().flatten().copy(), [u] + list(plan))
                branches["justified" if hit else "over_conservative"] += 1
        log["u"].append(u); log["a"].append(a); log["eef"].append(obs["robot0_eef_pos"].copy())
        log["corrected"].append(bool(info.get("corrected", False)))
        log["grip_q"].append(obs["robot0_gripper_qpos"].copy())
        obs, _, done, _ = env.step(a.tolist())
        rec.step(t)
        if c0log is not None:
            c0log.after_step()
        if (filt is not None and filt.last_replan) or info.get("replan"):   # re-query the policy (main-line rule)
            plan.clear()
        t += 1
        if done:
            break
    wall = time.time() - t0
    col = rec.summary()
    corr = np.array(log["corrected"], bool)
    l1 = np.array([s["l1"] for s in rec.steps[NUM_WAIT:]], bool)[:len(corr)]
    miss = int(sum(l1[k] and not corr[max(0, k - BRANCH_STEPS):k + 1].any() for k in range(len(l1)))) \
        if (filt or (r59 is not None and not r59.off)) else None
    res = dict(task=task, cond=cond, params=params or {}, success=bool(done), steps=t, max_steps=max_t, wall_s=round(wall, 1),
               plan1=plan1rec,
               corrected_steps=int(corr.sum()), branch=dict(branches), miss_steps=miss,
               stalled=stalled(np.array(log["u"]), np.array(log["eef"])),
               filter=None if filt is None else {k: v for k, v in filt.summary().items()
                                                  if k in ("map_ms", "qp_ms", "unsolved_qp", "replans", "mean_correction",
                                                           "attach_events")},
               blockers=None if filt is None else [list(map(str, b)) for b in filt.guard.stats.blockers[:30]],
               pos_noise=log.get("pos_noise"),
               p58=(dict(log["p58"], seen_first=log["p58_seen"][:3], seen_last=log["p58_seen"][-1:], n_queries=len(log["p58_seen"]))
                    if "p58" in log else None),
               r59=(dict(r59.summary(), view_md5=log["r59_md5"]) if r59 is not None else None),
               guided=dict(n=len(log["guided"]), first=log["guided"][:40]) if cond in ("CQBGR", "CQBGRA", "CQBGRGT", "CQBG", "CQBGL", "CQBGO", "CQBGH", "CQBGT", "CQBGD", "CQBGD2", "CQBGD3", "CQBGD4", "CQBGA", "CQBGW", "CQBGNF") else None,
               swap=dict(n=len(log["swap"]), any=int(sum(x[2] > 0 for x in log["swap"])), mean=round(float(np.mean([x[2] for x in log["swap"]])), 2) if log["swap"] else 0, first=log["swap"][:60]) if cond in ("SWAP", "C0S") else None,
               probes=dict(n=len(log["probes"]), held=int(sum(x[2] for x in log["probes"]))) if cond in ("CQBGD3", "CQBGD4") else None,
               dtrig=dict(n=len(log["dtrig"]), first=log["dtrig"][:60]) if cond in ("CQBGD", "CQBGD2", "CQBGD3", "CQBGD4") else None,
               margin=dict(n=len(log["margin"]), first=log["margin"][:40]) if cond == "CQBGT" else None,
               held_probe=dict(n=len(log["held_probe"]), first=log["held_probe"][:20]) if cond == "CQBGH" else None,
               lpred=dict(n=len(log["lprob"]), triggers=sum(p_ >= lp.th for p_ in log["lprob"]), probs=log["lprob"][:200]) if lp is not None else None,
               slow=None if slow is None else dict(slowed_steps=slow.slowed, min_s=round(float(min(log["s"] + [1.0])), 3)),
               cq=cq.stats if cq is not None else (dict(cqb.stats, fenced_steps=int(sum(x > 0 for x in n_fenced)),
                                                        max_fenced=int(max(n_fenced + [0]))) if cqb is not None else
                                  (dict(fenced_steps=int(sum(x > 0 for x in n_fenced)), max_fenced=int(max(n_fenced + [0])))
                                   if cond == "CQBGA" else None)),
               n_infer=n_inf, mean_infer_s=round(inf_s / max(n_inf, 1), 3), collision=col,
               cf_success=bool(done) and not col["l1"], render=os.environ.get("MUJOCO_GL"),
               held_steps=sum(bool(s["held"]) for s in rec.steps),
               look=dict(n=len(log["look"]), switched=sum(x[1] != 0 for x in log["look"]),
                         fallback=sum(x[1] < 0 for x in log["look"]), offset_chosen=sum(x[1] >= 16 for x in log["look"]),
                         nominal_unsafe=sum(x[3] > 0.001 for x in log["look"]),
                         all_unsafe=sum(x[2] > 0.001 for x in log["look"]), first=log["look"][:60]) if log["look"] else None)
    np.savez_compressed(f"{out_stem}.npz", u=np.array(log["u"]), a=np.array(log["a"]), eef=np.array(log["eef"]),
                        grip_q=np.array(log["grip_q"]), l1=np.array([s["l1"] for s in rec.steps]),
                        fmax=np.array([s["fmax"] for s in rec.steps]),
                        held=np.array([bool(s["held"]) for s in rec.steps]))
    if c0log is not None:                    # PREREG (59) D2 logs
        c0log.save(f"{out_stem}_c0log.npz", R59.camera(env, obs))
    if not res["cf_success"] or os.environ.get("SAVE_ALL_VIDEO") == "1":     # slides: example runs keep every video
        imageio.mimwrite(f"{out_stem}.mp4", frames, fps=10)
    json.dump(dict(**res, l1_pairs_first=[s["pairs"] for s in rec.steps if s["l1"]][:20]), open(f"{out_stem}.json", "w"), indent=1)
    return res


def stalled(u, eef, window=40, ratio=0.2):
    """PREREG §4 failure type 'stalled': for 40 consecutive steps the hand moves < 20 % of what was commanded."""
    if len(u) < window + 1:
        return False
    cmd = np.linalg.norm(u[1:, :3], axis=1) * 0.0127
    moved = np.linalg.norm(np.diff(eef, axis=0), axis=1)
    bad = (cmd > 1e-3) & (moved < ratio * cmd)
    run = 0
    for b in bad:
        run = run + 1 if b else 0
        if run >= window:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="C0"); ap.add_argument("--task", required=True)
    ap.add_argument("--split", default="dev"); ap.add_argument("--idx", default="0-9")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000))); ap.add_argument("--tag", default="")
    ap.add_argument("--params", default="{}", help='tuned values as JSON, e.g. {"delta_m": 0.02}')
    ap.add_argument("--no-branch", action="store_true", help="skip the branch counterfactual (faster)")
    a = ap.parse_args()
    lo, hi = map(int, a.idx.split("-"))
    base, _, var = a.task.partition("@")                     # PREREG 2026-11-23 (3): "T1@k2" = clutter variant of T1
    HID = {"T3": "H1", "T1": "H3", "T4": "H5"}         # PREREG 2026-11-24 (8): hidden-box variants ("T3@hid", "T3@vis")
    if var in ("hid", "vis", "hidb"):                     # (13): "T1@hidb" = H3b (box moved)
        hname = HID[base] + {"hid": "", "vis": "v", "hidb": "b"}[var]
        states = np.load(HERE / "main" / "init_states_hidden" / f"{hname}.npz")[a.split]
    elif a.split in ("new", "new2", "near"):     # (29): "near" = a bystander slid next to the target     # PREREG 2026-11-23 (7) / (11): fresh clutter states that passed the stability screen
        states = np.load(HERE / "main" / "init_states_diag" / f"{base}_{var}_{a.split}_stable.npz")["diag"]
    else:
        states = np.load(HERE / "main" / ("init_states_diag" if a.split == "diag" else "init_states")
                         / (f"{base}_{var}.npz" if var else f"{a.task}.npz"))[a.split]
    bddl, lang = bddl_path(*TASKS[base][:2])
    if var in ("hid", "vis", "hidb"):
        bddl = str(HERE / "main" / "bddl_hidden" / f"{hname}.bddl")
    elif var:
        bddl = str(HERE / "main" / "bddl_clutter" / f"{base}_{var}.bddl")
    # depth on for EVERY condition (StowSafe needs it; the RGB the policy sees is unchanged) -> same env for all
    _seg = dict(camera_segmentations="element") if a.cond in ("SWAP", "C0S") else {}   # PREREG (33): robot's own pixels
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256, camera_depths=True, **_seg,
                             camera_names=["agentview", "robot0_eye_in_hand"],
                             horizon=MAX_STEPS[TASKS[base][0]] + 50)    # never truncated before our own limit
    env.seed(7)
    params = json.loads(a.params)
    no_branch = a.no_branch or os.environ.get("NO_BRANCH") == "1"      # tuning runs skip the counterfactual
    twin = None if (a.cond in ("C0", "C0p", "CQBGR", "CQBGRA", "CQBGRGT") or no_branch) and a.cond not in ("C0LOG", "CQ", "CQB", "CQB2", "CQBR", "CQBS", "CQBG", "CQBGL", "CQBGO", "CQBGH", "CQBGT", "LOOK", "OBJLOOK", "LOOKFB", "LOOK32", "LOOK32FB") else OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=8, camera_widths=8, horizon=10**7)
    if twin is not None:
        twin.seed(7); twin.reset()
    client = _wcp.WebsocketClientPolicy("127.0.0.1", a.port)
    out = HERE / "main" / "runs" / (a.cond + (f"_{a.tag}" if a.tag else "")); out.mkdir(parents=True, exist_ok=True)
    for i in range(lo, hi + 1):
        if (HERE / "results" / "STOP_NEW_EPISODES").exists():
            print("STOP_NEW_EPISODES present; stopping", flush=True); break
        stem = out / f"{a.task.replace('@', '_')}_{a.split}{i:02d}"
        if pathlib.Path(f"{stem}.json").exists():
            continue                                     # resume: never re-run a finished episode
        lock = pathlib.Path(f"{stem}.lock")               # 2026-11-26: two runners (GPUs) may share one job list;
        try:                                             # the first to claim an episode runs it, the other skips it
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        p_i = dict(params, state_stem=f"{base}_{a.split}{i:02d}") if a.cond in ("C7", "C9", "C10", "C7v9") else params
        try:
            r = run_episode(env, client, base, states[i], a.cond, str(stem), params=p_i, twin=twin)
        finally:
            lock.unlink(missing_ok=True)
        (HERE / "results" / "last_episode_done").touch()
        print(json.dumps({k: r[k] for k in ("task", "cond", "success", "cf_success", "steps", "wall_s")} |
                         {"l1": r["collision"]["l1"], "moved_1mm": r["collision"]["moved_1mm"]}), flush=True)
    env.close()


if __name__ == "__main__":
    main()
