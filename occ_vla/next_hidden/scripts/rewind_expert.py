"""PREREG (42) addendum 12 rev 1 (2026-12-06, Kevin: "その案で進めて"): "rewind" expert -- task-agnostic recovery for DAgger.
From a state where the policy has drifted (door still closed), go back to the nearest point of a SUCCESSFUL reference demo that
started from the same initial state, then follow the rest of that demo. Nothing here knows about microwaves, handles or mugs:
the only task-specific input is the reference demo (any from-start demo works: scripted here, teleoperated on a real robot).

  reference = <ref>_traj.npz from scripts/scripted_expert12.py run from the same --init/--state (states after each step +
              executed actions); its eef pose (grip site) and gripper command are recomputed from the saved states.
  1 rewind:release  hold the gripper open 10 steps
  2 rewind:join     choose j* = the reference step (before the first gripper close) nearest to the current hand
                    (position + 0.05 m/rad x orientation), go there (position + orientation feedback), max 300 steps
  3 rewind:track    for i = j*+1 .. end: action = reference action i (feed-forward) + feedback toward reference pose i-1
                    (k_p * error, same units as the scripted expert), reference gripper command; phase label = the
                    reference's phase name (open:*, take:*, place:*), so subtask prompts can be derived as before
Writes <out>/state<k>.json (summary.env_done = done flag at the last step, as scripted_expert), _traj.npz, _demo.npz (--record).
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scripted_expert12 as se                                           # noqa: E402  (Runner, helpers, constants)
from build_init_states import make_env, DOOR_JOINT, MW                   # noqa: E402
from libero.libero.envs.predicates import eval_predicate_fn               # noqa: E402

KP_T, KP_R = 0.5, 0.5


def ref_poses(env, states):
    d = env.sim.data._data
    P, R = [], []
    for s in states:
        env.sim.set_state_from_flattened(s); env.sim.forward()
        P.append(d.site("gripper0_grip_site").xpos.copy()); R.append(d.site("gripper0_grip_site").xmat.reshape(3, 3).copy())
    return np.array(P), np.array(R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True); ap.add_argument("--state", type=int, required=True)
    ap.add_argument("--ref", required=True, help="reference <stem>_traj.npz (successful from-start demo, same init state)")
    ap.add_argument("--from-state", required=True); ap.add_argument("--from-idx", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--record", action="store_true"); ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--join", default="nearest", choices=["nearest", "joint", "jointstart", "auto"], help="nearest reference point, or the reference start")
    ap.add_argument("--backoff", type=float, default=0.0, help="jointstart only: back off this many m along -approach axis first")
    ap.add_argument("--posture", action="store_true", help="note 3 (P): OSC null-space target = reference arm posture")
    ap.add_argument("--retry", type=int, default=0, help="note 3 (S): state check at each reference release, up to N re-tries")
    ap.add_argument("--retry-tol", type=float, default=0.05)
    ap.add_argument("--reopen-deg", type=float, default=0.0, help="note 4 (R1): hinge/slide joints only, redo once if short of the reference by > this (deg; slide 0.05 m)")
    ap.add_argument("--place-align", action="store_true", help="note 6 (R2, USES TASK KNOWLEDGE: mug/plate): near the place, shift the hand target so mug-plate matches the reference")
    ap.add_argument("--held-dist", type=float, default=0.08, help="note 7 (R2/R5 (d)): mug counts as held if within this of the hand (note 6 used 0.08)")
    ap.add_argument("--seat", action="store_true", help="note 7 (R5, USES TASK KNOWLEDGE: mug/plate): before the last release, lower the held mug onto the plate")
    ap.add_argument("--unstick", type=int, default=0, help="note 7 (R6): gripper-open tracking error > 5 cm for 15 steps -> open, rejoin the start of that open segment (max N times)")
    ap.add_argument("--final-retreat", action="store_true", help="note 4 (R3): after the last reference release, back off 8 cm along the approach axis, 4 cm up, settle 20")
    ap.add_argument("--dart", type=float, default=0.0); ap.add_argument("--dart-seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); stem = f"state{a.state}"
    if a.dart > 0:   # same noise model as scripted_expert (executed translation/rotation, recorded action stays clean)
        se.DART_SIGMA, se.DART_RNG = a.dart, np.random.default_rng(1000 * a.state + a.dart_seed)
    se.LIM_T, se.LIM_R, se.SLOW = 0.9375, 0.375, 3.0                      # LIBERO action range and step budget (as --limit)
    ref = np.load(a.ref); RS, RA, RP = ref["states"], ref["actions"], [str(p) for p in ref["phases"]]
    env = make_env(res=a.res, horizon=4000); env.seed(0); env.reset()
    states = np.load(a.init)["states"]; env.set_init_state(states[a.state])
    P_ref, R_ref = ref_poses(env, RS)
    if a.place_align:   # (R2) reference mug / plate positions (task knowledge: the scripted expert's OBJ / PLATE)
        _d = env.sim.data._data; MUG_ref, PL_ref = [], []
        for s_ in RS:
            env.sim.set_state_from_flattened(s_); env.sim.forward()
            MUG_ref.append(_d.body(f"{se.OBJ}_main").xpos.copy()); PL_ref.append(_d.body(f"{se.PLATE}_main").xpos.copy())
        MUG_ref, PL_ref = np.array(MUG_ref), np.array(PL_ref)
    r = se.Runner(env, a.save_every); r.record = a.record; r.rec = dict(image=[], wrist_image=[], state=[], actions=[])
    r.hold(se.OPEN, 10, "settle")
    fs = np.load(a.from_state); r.obs = env.set_init_state(fs["states"][a.from_idx])
    r.log, r.traj_states, r.traj_actions, r.frames, r.k = [], [], [], [], 0
    r.rec = dict(image=[], wrist_image=[], state=[], actions=[])
    ph = dict(ref=os.path.basename(a.ref), from_state=os.path.basename(a.from_state), from_idx=a.from_idx,
              door_deg_at_start=round(float(np.degrees(-r.door())), 1),
              door_open_at_start=bool(eval_predicate_fn("open", env.env.object_states_dict[MW])))
    ref_ok = json.load(open(a.ref.replace("_traj.npz", ".json")))["summary"].get("env_done")
    ph["ref_env_done"] = ref_ok
    if ph["door_open_at_start"] or not ref_ok:
        summary = dict(state=a.state, steps=0, success=False, env_done=False, phases=ph,
                       skipped="door_open_at_start" if ph["door_open_at_start"] else "reference_not_done")
        json.dump(dict(summary=summary, log=[]), open(os.path.join(a.out, f"{stem}.json"), "w"), indent=1)
        print(json.dumps(summary)); env.close(); return
    import mujoco
    m, d = env.sim.model._model, env.sim.data._data
    aq = [m.jnt_qposadr[m.joint(f"robot0_joint{i}").id] for i in range(1, 8)]
    ctrl = env.robots[0].controller

    def set_post(q):
        if a.posture:
            ctrl.update_initial_joints(np.array(q, dtype=float))
    set_post(d.qpos[aq].copy())                                         # (P): hold the current posture while releasing
    r.hold(se.OPEN, 10, "rewind:release")
    first_close = next(i for i, x in enumerate(RA[:, 6]) if x > 0)
    p, Rm = r.eef(), r.grip_R()
    cost = [np.linalg.norm(P_ref[i] - p) + 0.05 * np.linalg.norm(se.rotvec(R_ref[i] @ Rm.T)) for i in range(first_close)]
    ph["join_mode"] = a.join; ph["posture"] = a.posture; ph["retry"] = a.retry
    Q_ref = np.array([sv[1:1 + m.nq][aq] for sv in RS])                # flattened state = [time, qpos, qvel, ...]

    def join_nearest(max_steps):
        j_ = int(np.argmin(cost)); ph["join_cost"] = round(float(cost[j_]), 4)
        return j_, r.goto(P_ref[j_], se.OPEN, "rewind:join", R_ref[j_], tol=0.005, max_steps=max_steps, rot_tol=0.05)

    def join_joint(to_start=False, target=None):   # joint-space path to a reference posture (nearest, start, or given); robot kinematics only
        q0 = d.qpos[aq].copy()
        j_ = target if target is not None else (0 if to_start else int(np.argmin([np.linalg.norm(Q_ref[i] - q0) for i in range(first_close)])))
        set_post(Q_ref[j_])
        ph["join_qdist"] = round(float(np.linalg.norm(Q_ref[j_] - q0)), 3)
        dd = mujoco.MjData(m); dd.qpos[:] = d.qpos
        n = int(np.clip(np.ceil(np.abs(Q_ref[j_] - q0).max() / 0.05), 5, 80))
        for s_ in np.linspace(0, 1, n + 1)[1:]:
            dd.qpos[aq] = q0 + s_ * (Q_ref[j_] - q0); mujoco.mj_kinematics(m, dd)
            r.goto(dd.site("gripper0_grip_site").xpos.copy(), se.OPEN, "rewind:join", dd.site("gripper0_grip_site").xmat.reshape(3, 3).copy(),
                   tol=0.01, max_steps=8, rot_tol=0.1)
        ok_ = r.goto(P_ref[j_], se.OPEN, "rewind:join", R_ref[j_], tol=0.005, max_steps=150, rot_tol=0.05)
        ph["join_qdist_after"] = round(float(np.linalg.norm(d.qpos[aq] - Q_ref[j_])), 3)
        return j_, ok_

    if a.join == "nearest":
        j, ph["join_reached"] = join_nearest(300)
    elif a.join == "joint":
        j, ph["join_reached"] = join_joint()
    elif a.join == "jointstart":
        if a.backoff > 0:     # back off against the gripper's approach axis first (gripper frame only, no task info)
            Rg = r.grip_R()
            r.goto(r.eef() - a.backoff * Rg[:, 2], se.OPEN, "rewind:backoff", Rg, tol=0.01, max_steps=60, rot_tol=0.2)
        j, ph["join_reached"] = join_joint(to_start=True)
        r.hold(se.OPEN, 10, "rewind:join")
    else:   # "auto": nearest first; if it is not reached, the joint-space path from where the arm is
        j, ok = join_nearest(150); ph["join_nearest_reached"] = ok
        if not ok:
            j, ok = join_joint()
        ph["join_reached"] = ok
    ph["join_idx"] = j; ph["first_close"] = first_close
    # non-robot joint state (hinge/slide: value, free: position) for the state check (S); no object names used
    oj = [k_ for k_ in range(m.njnt) if not m.joint(k_).name.startswith(("robot0_", "gripper0_"))]
    def objvec(qp):
        v = []
        for k_ in oj:
            ad = m.jnt_qposadr[k_]
            v.extend(qp[ad:ad + 3] if m.jnt_type[k_] == 0 else [qp[ad]])
        return np.array(v)
    OV_ref = np.array([objvec(sv[1:1 + m.nq]) for sv in RS])
    ov_names = [m.joint(k_).name + (f"[{c}]" if m.jnt_type[k_] == 0 else "") for k_ in oj for c in (range(3) if m.jnt_type[k_] == 0 else [0])]
    rel = [e for e in range(1, len(RA)) if RA[e - 1, 6] > 0 and RA[e, 6] <= 0]   # reference releases (closed -> open)
    tries = {e: 0 for e in rel}; ph["retries"] = []
    # (R1) dims of objvec that belong to hinge (3) / slide (2) joints, with their tolerance
    art = np.array([m.jnt_type[k_] in (2, 3) for k_ in oj for _ in (range(3) if m.jnt_type[k_] == 0 else [0])])
    art_tol = np.array([(np.radians(a.reopen_deg) if m.jnt_type[k_] == 3 else 0.05) for k_ in oj for _ in (range(3) if m.jnt_type[k_] == 0 else [0])])
    reopen = {e: 0 for e in rel}; ph["reopens"] = []; ph["reopen_deg"] = a.reopen_deg; ph["final_retreat"] = a.final_retreat
    last_rel = rel[-1] if rel else None
    last_close = max([k_ for k_ in range(1, last_rel) if RA[k_ - 1, 6] <= 0 and RA[k_, 6] > 0]) if rel else None
    ph["place_align"] = a.place_align; n_align = 0; corr_max = 0.0
    corr = np.zeros(3); held_ok = None; frozen = False                  # (R2) note 6 correction 2
    errs = []; i = j + 1
    ph["seat"] = a.seat; ph["unstick"] = a.unstick; ph["unsticks"] = []; n_far = 0; seated = False
    while i < len(RA):
        if a.seat and not seated and i == last_rel:                       # (R5) seat the held mug before letting go
            seated = True
            mug_now, pl_now = d.body(f"{se.OBJ}_main").xpos.copy(), d.body(f"{se.PLATE}_main").xpos.copy()
            dz0 = float(mug_now[2] - pl_now[2]); held = bool(np.linalg.norm(mug_now - r.eef()) < a.held_dist)
            info = dict(at=i, held=held, dz_before=round(dz0, 4), xy_before=round(float(np.linalg.norm(mug_now[:2] - pl_now[:2])), 4))
            if held and dz0 > 0.011:
                st_ = env.env.object_states_dict; c_ = pl_now[:2] - mug_now[:2]; nc = np.linalg.norm(c_)
                c_ = c_ * 0.02 / nc if nc > 0.02 else c_
                tgt_s = r.eef() + np.r_[c_, -(dz0 - 0.007)]; Rk = r.grip_R(); n_s = 0; why = "steps"
                set_post(d.qpos[aq].copy())
                for _ in range(60):
                    mz_ = d.body(f"{se.OBJ}_main").xpos[2] - d.body(f"{se.PLATE}_main").xpos[2]
                    if st_[se.PLATE].check_contact(st_[se.OBJ]): why = "contact"; break
                    if mz_ <= 0.009: why = "height"; break
                    e_s = tgt_s - r.eef(); u_s = np.zeros(7)
                    u_s[:3] = np.clip(e_s / se.M_PER_UNIT, -0.3, 0.3)
                    u_s[3:6] = np.clip(0.5 * se.rotvec(Rk @ r.grip_R().T) / se.RAD_PER_UNIT, -se.LIM_R, se.LIM_R)
                    u_s[6] = RA[i - 1, 6]; r.step(u_s, "rewind:seat"); n_s += 1
                r.hold(se.OPEN, 15, "rewind:seat_release")
                mug_now, pl_now = d.body(f"{se.OBJ}_main").xpos.copy(), d.body(f"{se.PLATE}_main").xpos.copy()
                info.update(steps=n_s, stop=why, dz_after=round(float(mug_now[2] - pl_now[2]), 4),
                            xy_after=round(float(np.linalg.norm(mug_now[:2] - pl_now[:2])), 4))
            ph["seat_info"] = info
        if a.final_retreat and i == last_rel:                              # (R3) gripper frame only
            set_post(d.qpos[aq].copy()); r.hold(se.OPEN, 15, "rewind:final_release")
            Rg = r.grip_R(); a_h = Rg[:, 2] * [1, 1, 0]; a_h = a_h / np.linalg.norm(a_h)
            r.goto(r.eef() - 0.08 * a_h + [0, 0, 0.04], se.OPEN, "rewind:final_retreat", Rg, max_steps=80)
            r.hold(se.OPEN, 20, "rewind:final_settle"); ph["final_retreat_at"] = i
            break
        if a.reopen_deg > 0 and i in reopen and reopen[i] < 1:          # (R1) hinge/slide joints only, once
            s0 = max(k_ for k_ in range(1, i) if RA[k_ - 1, 6] <= 0 and RA[k_, 6] > 0)
            dref = OV_ref[i - 1] - OV_ref[s0 - 1]
            mv = (np.abs(dref) > 0.05) & art
            if mv.any():
                cur = objvec(d.qpos)
                short = (np.sign(dref) * (OV_ref[i - 1] - cur))[mv]          # > 0: not moved as far as the reference
                if (short > art_tol[mv]).any():
                    reopen[i] += 1
                    sj = int(np.argmin([np.abs(cur - OV_ref[k_])[mv].max() for k_ in range(s0, i)])) + s0
                    set_post(d.qpos[aq].copy()); r.hold(se.OPEN, 10, "rewind:reopen_release")
                    keep = (ph["join_qdist"], ph["join_qdist_after"])         # join_joint overwrites these; keep the first join's
                    _, okj = join_joint(target=sj)
                    rq_ = (ph["join_qdist"], ph["join_qdist_after"]); ph["join_qdist"], ph["join_qdist_after"] = keep
                    r.hold(RA[sj, 6], 15, "rewind:reopen_grasp")
                    w = int(np.flatnonzero(mv)[np.argmax(short)])
                    ph["reopens"].append(dict(at=i, short=round(float(short.max()), 3), what=ov_names[w], to=sj, join_ok=bool(okj),
                                              qdist=rq_[0], qdist_after=rq_[1]))
                    i = sj + 1; continue
        if a.retry > 0 and i in tries and tries[i] < a.retry:
            s0 = max(k_ for k_ in range(1, i) if RA[k_ - 1, 6] <= 0 and RA[k_, 6] > 0)
            mv = np.abs(OV_ref[i - 1] - OV_ref[s0 - 1]) > a.retry_tol          # dims the reference moved while grasping
            cur = objvec(d.qpos)
            dv = float(np.abs(cur - OV_ref[i - 1])[mv].max()) if mv.any() else 0.0
            if dv > a.retry_tol:
                tries[i] += 1
                sj = int(np.argmin([np.abs(cur - OV_ref[k_])[mv].max() for k_ in range(s0, i)])) + s0
                set_post(d.qpos[aq].copy()); r.hold(se.OPEN, 10, "rewind:retry_release")
                _, okj = join_joint(target=sj)
                r.hold(RA[sj, 6], 15, "rewind:retry_grasp")
                ph["retries"].append(dict(at=i, diff=round(dv, 3), what=ov_names[int(np.flatnonzero(mv)[np.argmax(np.abs(cur - OV_ref[i - 1])[mv])])], to=sj, join_ok=bool(okj)))
                i = sj + 1; continue
        set_post(Q_ref[i])
        tgt = P_ref[i - 1]
        if a.place_align and last_rel is not None and last_close <= i - 1 < last_rel \
                and np.linalg.norm(MUG_ref[i - 1, :2] - PL_ref[i - 1, :2]) < 0.10:     # (R2) window
            mug_now, pl_now = d.body(f"{se.OBJ}_main").xpos.copy(), d.body(f"{se.PLATE}_main").xpos.copy()
            if held_ok is None:                                           # (d) only if the mug is in the hand
                held_ok = bool(np.linalg.norm(mug_now - r.eef()) < a.held_dist); ph["place_align_held"] = held_ok
            if held_ok:
                if not frozen:   # plate shift minus grip-offset difference (mug relative to hand): independent of where the hand is now
                    c3 = (pl_now - PL_ref[i - 1]) - ((mug_now - r.eef()) - (MUG_ref[i - 1] - P_ref[i - 1]))
                    c_ = c3[:2]; nc = np.linalg.norm(c_)
                    corr = np.r_[c_ * 0.05 / nc if nc > 0.05 else c_, np.clip(c3[2], -0.03, 0.03)]   # (e) height too, max 3 cm
                    if mug_now[2] - pl_now[2] < 0.03:                     # (c) freeze near the plate
                        frozen = True; ph["place_align_frozen_at"] = i
                n_align += 1; corr_max = max(corr_max, float(np.linalg.norm(corr[:2]))); ph["place_align_corr_z_m"] = round(float(corr[2]), 4)
        if n_align > 0:                                                   # (a) keep it to the end, (b) ramp in over 10 steps
            tgt = tgt + min(1.0, n_align / 10.0) * corr
        e_t = tgt - r.eef(); e_r = se.rotvec(R_ref[i - 1] @ r.grip_R().T); errs.append(float(np.linalg.norm(e_t)))
        if a.unstick > 0 and RA[i, 6] <= 0 and (last_rel is None or i < last_rel):    # (R6) robot kinematics + reference only
            n_far = n_far + 1 if errs[-1] > 0.05 else 0
            if n_far >= 15 and len(ph["unsticks"]) < a.unstick:
                s0 = max([k_ for k_ in range(1, i + 1) if RA[k_ - 1, 6] > 0 and RA[k_, 6] <= 0] or [j])   # start of this open segment
                set_post(d.qpos[aq].copy()); r.hold(se.OPEN, 10, "rewind:unstick_release")
                Rg = r.grip_R(); r.goto(r.eef() - 0.04 * Rg[:, 2] + [0, 0, 0.03], se.OPEN, "rewind:unstick_back", Rg, tol=0.01, max_steps=40, rot_tol=0.2)
                keep = (ph.get("join_qdist"), ph.get("join_qdist_after"))
                _, okj = join_joint(target=s0)
                ph["join_qdist"], ph["join_qdist_after"] = keep
                ph["unsticks"].append(dict(at=i, err=round(errs[-1], 3), to=s0, join_ok=bool(okj)))
                n_far = 0; i = s0 + 1; continue
        u = RA[i].astype(float).copy()
        u[:3] = np.clip(u[:3] + KP_T * e_t / se.M_PER_UNIT, -se.LIM_T, se.LIM_T)
        u[3:6] = np.clip(u[3:6] + KP_R * e_r / se.RAD_PER_UNIT, -se.LIM_R, se.LIM_R)
        if se.DART_SIGMA > 0 and u[6] < 0 and not RP[i].endswith(":insert"):
            ex = u.copy(); ex[:6] += se.DART_RNG.normal(0, se.DART_SIGMA, 6)
            ex[:3] = np.clip(ex[:3], -se.LIM_T, se.LIM_T); ex[3:6] = np.clip(ex[3:6], -se.LIM_R, se.LIM_R)
            r.step(u, RP[i], exec_a=ex)
        else:
            r.step(u, RP[i])
        i += 1
    ph["place_align_steps"] = n_align; ph["place_align_corr_max_m"] = round(corr_max, 4)
    ph["track_err_max_m"] = round(max(errs), 4) if errs else None; ph["track_err_mean_m"] = round(float(np.mean(errs)), 4) if errs else None
    L = r.log
    summary = dict(state=a.state, steps=len(L), success=bool(r.done), env_done=bool(r.done), phases=ph,
                   door_deg_max=max(e["door_deg"] for e in L), robot_other_object_contact_steps=sum(e["robot_other_contacts"] > 0 for e in L))
    json.dump(dict(summary=summary, log=L), open(os.path.join(a.out, f"{stem}.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, f"{stem}_traj.npz"), states=np.array(r.traj_states), actions=np.array(r.traj_actions),
                        phases=np.array([e["phase"] for e in L]), door_deg=np.array([e["door_deg"] for e in L]))
    if a.record:
        np.savez_compressed(os.path.join(a.out, f"{stem}_demo.npz"), **{k: np.array(v) for k, v in r.rec.items()}, success=bool(r.done))
    print(json.dumps(summary), flush=True)
    env.close()


if __name__ == "__main__":
    main()
