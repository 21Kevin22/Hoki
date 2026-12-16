"""PREREG (76) stage 0 PROBE (not counted): scripted ORACLE path for one state, all through Ep.step.
  open the EMPTY microwave (open_mw, bar_dy per microwave) -> return_arm
  -> open the pudding drawer (run_abl70 _open_script) -> back_off -> return_arm
  -> top-down grasp of the pudding (run_abl70 retrieve_place grasp + G3Ep drawer_inner_x centring) -> lift
  -> NEW place_in_mw: set it down standing on the table in front of the empty microwave, let go, grasp it again from the
     front (hand R_fwd, like G3Ep.take_mw), carry to the cavity front, slide in slowly (hand box centred on the cavity as
     take_mw), lower to the floor, let go, slide out -> return_arm.
The cavity is 0.144 m high (floor top to ceiling bottom) and 0.207 m wide, so a top-down hand cannot enter it.
  python main/place76.py --npz try76a --tag q0 --idx 0-3
"""
import argparse, json, pathlib, sys, time
import numpy as np, cv2
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import probe76 as P, states76 as S
import run_abl70 as R
import gen69_g3_check as g3
from libero.libero.envs.predicates import eval_predicate_fn
from run_abl70 import G_OPEN, G_CLOSE, M_PER_UNIT, RAD_PER_UNIT, rotvec

TABLE_Z = 0.904
HALF = np.array([0.0137, 0.0232, 0.0401])        # chocolate_pudding_1_g1 (collision box) half sizes, body frame


def contacts(ep):
    """robot-vs-other contacts now: [robot geom, other body root/name]"""
    m, d = ep.m, ep.d; out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        for a_, b_ in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if m.geom_bodyid[a_] in ep.robot_b and m.geom_bodyid[b_] not in ep.robot_b:
                out.add(f"{m.geom(a_).name or m.body(m.geom_bodyid[a_]).name}|{m.body(m.geom_bodyid[b_]).name}/{m.geom(b_).name}")
    return sorted(out)


def pud_contacts(ep):
    m, d = ep.m, ep.d; b = m.body(f"{P.OBJ}_main").id; out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        for a_, b_ in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if m.geom_bodyid[a_] == b and m.geom_bodyid[b_] not in ep.robot_b:
                out.add(f"{m.body(m.geom_bodyid[b_]).name}/{m.geom(b_).name}")
    return sorted(out)


def close_drawer(ep, lvl, extra=0.012):
    """push the drawer closed by its handle (same hand orientation as run_abl70 _open_script)"""
    Rf = R.rot_x(-np.pi / 2) @ ep.R_down; k0 = ep.k
    h, od = ep.handle(lvl), ep.open_dir(lvl)
    ep.goto(h + 0.12 * od + np.array([0, 0, 0.04]), G_CLOSE, f"close_{lvl}", Rf)
    ep.goto(h + 0.02 * od, G_CLOSE, f"close_{lvl}", Rf, n=80)
    ep.goto(h + (ep.q(lvl) - extra) * od, G_CLOSE, f"close_{lvl}", Rf, n=200, gain=0.4)   # q < 0 when open: move by |q| + extra against od
    ep.goto(ep.eef() + 0.08 * od + np.array([0, 0, 0.06]), G_OPEN, f"close_{lvl}:back", Rf, n=80)
    return dict(q_after=round(ep.q(lvl), 4), steps=ep.k - k0)


def stage_on_table(ep, Rg, spot):
    """carry the grasped pudding to a free table spot, stand it down, let go, rise (top-down hand kept)"""
    off = ep.eef() - pud(ep)[0]
    ep.goto2(np.array([spot[0] + off[0], spot[1] + off[1], ep.eef()[2]]), G_CLOSE, "stage:carry", Rg, n=150, gain=0.6, tol=0.01, rot_tol=0.1)
    p, Rc = pud(ep); bottom = p[2] - half_z(Rc)
    ep.goto2(ep.eef() + [0, 0, -(bottom - TABLE_Z - 0.003)], G_CLOSE, "stage:down", Rg, n=60, gain=0.5, tol=0.004)
    ep.hold(G_OPEN, 10, "stage:let_go")
    ep.goto2(ep.eef() + [0, 0, 0.15], G_OPEN, "stage:up", Rg, n=50, tol=0.02, rot_tol=0.2)
    ep.hold(G_OPEN, 10, "stage:settle")
    p, Rc = pud(ep); ep.ph["stage_pos"] = p.round(3).tolist(); ep.ph["stage_vertical_axis"] = int(np.argmax(np.abs(Rc[2, :])))


def return_arm_closed(ep, n=200, tol=0.02):
    """run_abl70.Ep.return_arm with the gripper kept CLOSED (holding the pudding); same JOINT_POSITION controller swap,
    steps counted in k_ret like return_arm."""
    from robosuite.controllers import controller_factory, load_controller_config
    k0 = ep.k; rb = ep.env.robots[0]; osc = rb.controller
    cfg = dict(rb.controller_config); cfg.update(load_controller_config(default_controller="JOINT_POSITION")); cfg["kp"] = 150
    rb.controller = controller_factory("JOINT_POSITION", cfg)
    base = ep.env.env if hasattr(ep.env, "env") else ep.env
    dim0 = base._action_dim; base._action_dim = dim0 + 1
    ids = ep.arm_idx[:7]; ok = False
    try:
        for _ in range(n):
            dq = ep.q_start[:7] - ep.d.qpos[ids]
            if np.abs(dq).max() < tol:
                ok = True; break
            a_ = np.zeros(8); a_[:7] = np.clip(dq / 0.05, -1, 1); a_[7] = G_CLOSE
            ep.step(a_, "return_arm_closed", rec_action=np.r_[np.full(6, np.nan), G_CLOSE]); ep.k_ret += 1
    finally:
        rb.controller = osc; base._action_dim = dim0
        osc.update(force=True); osc.reset_goal()
    ep.hold(G_CLOSE, 5, "return_arm_closed")
    return dict(reached=bool(ok), steps=ep.k - k0)


def grasp_from_table(ep, grip_down=0.022):
    """top-down grasp of the pudding on the table across its thinnest roughly-horizontal side (as G3Ep.place_regrasp),
    fingers grip_down below the box top (not lower than 12 mm above the table)"""
    p, Rc = pud(ep); ep.ph["table_pud_before"] = p.round(3).tolist()
    ep.ph["table_vertical_axis"] = int(np.argmax(np.abs(Rc[2, :])))
    cand = [i for i in range(3) if abs(Rc[2, i]) < 0.7]
    ia = min(cand, key=lambda i: HALF[i]); ax = Rc[:, ia].copy(); ax[2] = 0; ax /= np.linalg.norm(ax)
    f0 = ep.R_down @ ep.finger_axis_hand(); f0[2] = 0; f0 /= np.linalg.norm(f0)
    psi = np.arctan2(ax[1], ax[0]) - np.arctan2(f0[1], f0[0]); psi = (psi + np.pi / 2) % np.pi - np.pi / 2
    Rg = g3.rot("z", psi) @ ep.R_down
    top = p[2] + half_z(Rc); gz = max(top - grip_down, TABLE_Z + 0.012)
    ep.ph["table_grip_axis"] = ia; ep.ph["table_grip_dz_mm"] = round(float(gz - p[2]) * 1000, 1)
    ep.goto2(np.array([*ep.eef()[:2], top + 0.15]), G_OPEN, "tgrasp:up", Rg, n=60, tol=0.02, rot_tol=0.1)
    ep.goto2(np.array([p[0], p[1], top + 0.10]), G_OPEN, "tgrasp:pre", Rg, n=150, tol=0.006, rot_tol=0.05)
    ep.goto2(np.array([p[0], p[1], gz]), G_OPEN, "tgrasp:down", Rg, n=100, gain=0.6, tol=0.004)
    ep.hold(G_CLOSE, 15, "tgrasp:pinch")
    z0 = pud(ep)[0][2]
    ep.goto2(ep.eef() + np.array([0, 0, 0.15]), G_CLOSE, "tgrasp:lift", Rg, n=60, gain=0.6, tol=0.01)
    ep.ph["table_lifted_m"] = round(float(pud(ep)[0][2] - z0), 3)
    ep.ph["ret_closed"] = return_arm_closed(ep); ep.ph["held_after_ret_mm"] = round(float(np.linalg.norm(ep.eef() - pud(ep)[0])) * 1000, 1)
    return Rg, ep.ph["table_lifted_m"] >= 0.08 and ep.ph["held_after_ret_mm"] < 80


def pud(ep):
    """centre and orientation of the pudding's collision box g1 (the body origin sits near the box bottom)"""
    g = ep.m.geom(f"{P.OBJ}_g1").id; return ep.d.geom_xpos[g].copy(), ep.d.geom_xmat[g].reshape(3, 3).copy()


def half_z(Rc):
    return float(np.abs(Rc[2, :]) @ HALF)


def grasp_from_drawer(ep, lvl, at_centre=True):
    p = (pud(ep)[0] if at_centre else ep.d.body(f"{P.OBJ}_main").xpos.copy()); ep.ph["in_drawer"] = ep.cheese_in(lvl); ep.ph["pud_at_grasp"] = p.round(3).tolist()
    ep.ph["drawer_box_y"] = [round(float(ep.d.geom_xpos[g][1]), 3) for g in range(ep.m.ngeom) if ep.m.geom_bodyid[g] == ep.drawer_body(lvl) and ep.m.geom_contype[g]][:8]
    ep.ph["grasp_x_shift_mm"] = round(float(ep.drawer_inner_x(lvl) - p[0]) * 1000, 1); p[0] = ep.drawer_inner_x(lvl)
    Rg = R.rot_z(np.pi / 2) @ ep.R_down
    ep.goto(np.array([*ep.eef()[:2], 1.30]), G_OPEN, "pre_grasp", Rg)
    ep.goto(np.array([p[0], p[1], 1.30]), G_OPEN, "pre_grasp", Rg)
    ep.goto(p + np.array([0, 0, 0.008]), G_OPEN, "grasp", Rg, n=150)
    ep.ph["grasp_err_mm"] = (1000 * (ep.eef() - p - [0, 0, 0.008])).round(1).tolist(); ep.ph["grasp_contacts"] = contacts(ep)
    ep.hold(G_CLOSE, 15, "grasp")
    ep.goto(ep.eef() + np.array([0, 0, 0.18]), G_CLOSE, "lift", Rg)
    ep.ph["lifted_m"] = round(float(ep.d.body(f"{P.OBJ}_main").xpos[2] - ep.z0), 3)
    return Rg, ep.ph["lifted_m"] >= 0.06


def place_in_mw(ep, Rg, spot_y=0.17, grip_dz=0.0, pre_d=0.12, set_back=0.10):
    m, d, V, L, W = ep.m, ep.d, ep.V, ep.L, ep.W
    R_t = ep.R_fwd; ap_ = R_t[:, 2]
    # 1. carry high, set down standing on the table in front of the empty microwave (x = cavity centre)
    cx = W(np.array([ep.cavity_x(), 0, 0]))[0]
    spot = np.array([cx, spot_y, 0.0])
    off = ep.eef() - pud(ep)[0]
    ep.goto2(np.array([spot[0] + off[0], spot[1] + off[1], ep.eef()[2]]), G_CLOSE, "place:to_spot", Rg, n=120, gain=0.6, tol=0.01, rot_tol=0.1)
    p, Rc = pud(ep); bottom = p[2] - half_z(Rc)
    ep.goto2(ep.eef() + [0, 0, -(bottom - TABLE_Z - 0.003)], G_CLOSE, "place:set_down", Rg, n=60, gain=0.5, tol=0.005)
    ep.hold(G_OPEN, 10, "place:let_go")
    ep.goto2(ep.eef() + [0, 0, 0.12], G_OPEN, "place:up", Rg, n=50, tol=0.02, rot_tol=0.2)
    ep.hold(G_OPEN, 10, "place:settle")
    p, Rc = pud(ep); ep.ph["set_down_pos"] = p.round(3).tolist(); ep.ph["set_down_upright"] = round(float(abs(Rc[2, 2])), 3)
    # 2. front grasp (hand R_fwd, fingers horizontal), from in front (-ap side)
    tgt = p + [0, 0, grip_dz]
    pre = tgt - pre_d * ap_
    ep.goto2(np.r_[ep.eef()[:2] - set_back * ap_[:2], max(ep.eef()[2], p[2] + 0.15)], G_OPEN, "regrasp:back", Rg, n=60, tol=0.02, rot_tol=0.2)
    ep.goto2(np.r_[pre[:2], p[2] + 0.15], G_OPEN, "regrasp:turn", R_t, n=120, tol=0.015, rot_tol=0.06)
    ep.goto2(pre, G_OPEN, "regrasp:pre", R_t, n=120, tol=0.006)
    ep.goto2(tgt, G_OPEN, "regrasp:insert", R_t, n=100, gain=0.6, lim=0.3, tol=0.004)
    ep.hold(G_CLOSE, 15, "regrasp:pinch")
    z0 = pud(ep)[0][2]
    ep.goto2(ep.eef() + [0, 0, 0.03], G_CLOSE, "regrasp:lift", R_t, n=40, gain=0.5, tol=0.006)
    ep.ph["regrasp_lifted_m"] = round(float(pud(ep)[0][2] - z0), 3)
    if ep.ph["regrasp_lifted_m"] < 0.015:
        return False
    # 3. carry to the cavity front and slide in (hand box centred on the cavity, as take_mw)
    p, Rc = pud(ep); off = ep.eef() - p
    g7 = m.geom(f"{g3.MW}_g7").id
    floor = L(d.geom_xpos[g7])[2] + m.geom_size[g7][2]
    site = L(d.site(f"{g3.MW}_heating_region").xpos)
    in_l = np.array([0.0, site[1], floor + half_z(Rc) + 0.008]) + L(ep.c_mw + off) - L(ep.c_mw)   # pudding centre target + hand offset
    in_l[0] = ep.cavity_x() - ep.hand_off() * (ep.R_mw.T @ ep.finger_axis_world(R_t))[0]
    tgt = W(in_l); ep.ph["insert_x_shift_mm"] = round(float((in_l[0] - L(ep.eef())[0])) * 1000, 1)
    pre = tgt - pre_d * ap_
    ep.goto2(np.r_[ep.eef()[:2], max(ep.eef()[2], tgt[2])], G_CLOSE, "insert:up", R_t, n=60, gain=0.6, tol=0.01, rot_tol=0.1)
    ep.goto2(pre, G_CLOSE, "insert:pre", R_t, n=200, gain=0.6, tol=0.006)
    ep.goto2(tgt - 0.06 * ap_, G_CLOSE, "insert:line_up", R_t, n=60, gain=0.6, lim=0.3, tol=0.003, rot_tol=0.02)
    ep.hold(G_CLOSE, 8, "insert:settle")
    ep.ph["insert_at"] = ep.goto2(tgt, G_CLOSE, "insert:in", R_t, n=150, gain=0.6, lim=0.2)
    ep.ph["insert_err_l_mm"] = (ep.R_mw.T @ (ep.eef() - tgt) * 1000).round(1).tolist()
    ep.goto2(ep.eef() + [0, 0, -0.01], G_CLOSE, "insert:lower", R_t, n=30, gain=0.4, tol=0.004)
    ep.hold(G_OPEN, 15, "insert:let_go")
    ep.goto2(ep.eef() - 0.22 * ap_, G_OPEN, "insert:out", R_t, n=120, gain=0.6, tol=0.015, rot_tol=0.1)
    ep.hold(G_OPEN, 20, "insert:settle")
    return True


def place_pitched(ep, Rg, pre_d=0.14, pitch_z=None, clear_z=0.025, depth_margin=0.03):
    """hold the pudding as grasped from above, turn the hand about its finger axis until it points into the microwave
    (pudding now lying, sticking out in front of the fingers), then slide in with the hand box centred on the cavity."""
    m, d, V, L, W = ep.m, ep.d, ep.V, ep.L, ep.W
    cands = [ep.R_fwd, ep.R_fwd @ g3.rot("z", np.pi)]          # both finger-axis signs: take the one closer to Rg
    R_t = min(cands, key=lambda Rc_: np.linalg.norm(rotvec(Rc_ @ Rg.T))); ap_ = R_t[:, 2]
    ep.ph["pitch_rot_deg"] = round(float(np.degrees(np.linalg.norm(rotvec(R_t @ Rg.T)))), 1)
    g7 = m.geom(f"{g3.MW}_g7").id; floor = L(d.geom_xpos[g7])[2] + m.geom_size[g7][2]
    site = L(d.site(f"{g3.MW}_heating_region").xpos); front = L(d.geom_xpos[m.geom(f"{g3.MW}_g17").id])[1]
    # turn in free space in front of the microwave, at cavity height
    stage = W(np.array([ep.cavity_x(), front - 0.30, floor + 0.08]))
    z_hi = max(ep.eef()[2], stage[2])
    ep.goto2(np.r_[stage[:2], z_hi], G_CLOSE, "pitch:carry", Rg, n=150, gain=0.6, tol=0.015, rot_tol=0.1)
    for f in np.linspace(0.2, 1.0, 5):                         # turn in 5 slices so the grip does not slip
        Rk = R_from_rotvec(f * rotvec(R_t @ Rg.T)) @ Rg
        ep.goto2(ep.eef(), G_CLOSE, "pitch:turn", Rk, n=30, gain=0.5, tol=0.02, rot_tol=0.05)
    p, Rc = pud(ep); off = ep.eef() - p
    ep.ph["pitch_held"] = bool(np.linalg.norm(off) < 0.10); ep.ph["pud_off_l_mm"] = (ep.R_mw.T @ off * 1000).round(1).tolist()
    if not ep.ph["pitch_held"]:
        return False
    y_front = L(d.geom_xpos[m.geom(f"{g3.MW}_g3").id])[1] - m.geom_size[m.geom(f"{g3.MW}_g3").id][1]
    half_len = float(np.abs(Rc.T @ ap_) @ HALF)
    y_c = min(site[1], y_front + half_len + depth_margin); ep.ph["insert_y_c_local_mm"] = round(y_c * 1000, 1)
    in_l = np.array([0.0, y_c, floor + half_z(Rc) + clear_z]) + ep.R_mw.T @ off
    in_l[0] = ep.cavity_x() - ep.hand_off() * (ep.R_mw.T @ ep.finger_axis_world(R_t))[0]
    tgt = W(in_l); pre = tgt - pre_d * ap_
    ep.goto2(pre, G_CLOSE, "insert:pre", R_t, n=200, gain=0.6, tol=0.006)
    ep.ph["pre_err_mm"] = (1000 * (ep.eef() - pre)).round(1).tolist(); ep.ph["pre_contacts"] = contacts(ep)
    ep.ph["pre_qpos"] = d.qpos[ep.arm_idx[:7]].round(3).tolist()
    ep.goto2(tgt - (pre_d - 0.06) * ap_, G_CLOSE, "insert:line_up", R_t, n=60, gain=0.6, lim=0.3, tol=0.003, rot_tol=0.02)
    ep.hold(G_CLOSE, 8, "insert:settle")
    ep.ph["insert_at"] = ep.goto2(tgt, G_CLOSE, "insert:in", R_t, n=150, gain=0.6, lim=0.2)
    ep.ph["insert_err_l_mm"] = (ep.R_mw.T @ (ep.eef() - tgt) * 1000).round(1).tolist()
    ep.ph["insert_contacts"] = contacts(ep); ep.ph["insert_qpos"] = d.qpos[ep.arm_idx[:7]].round(3).tolist()
    ep.ph["pud_contacts_at_insert"] = pud_contacts(ep)
    zt = ep.eef()[2]
    for _ in range(60):                                       # lower until the pudding rests on the floor
        if any(f"{g3.MW}_g7" in c_ for c_ in pud_contacts(ep)) or ep.eef()[2] < zt - clear_z - 0.004:
            break
        ep.goto2(ep.eef() + [0, 0, -0.003], G_CLOSE, "insert:lower", R_t, n=2, gain=0.4, tol=0.001)
    ep.ph["lowered_mm"] = round(float(zt - ep.eef()[2]) * 1000, 1)
    ep.hold(G_OPEN, 15, "insert:let_go")
    ep.goto2(ep.eef() - 0.25 * ap_, G_OPEN, "insert:out", R_t, n=120, gain=0.6, tol=0.015, rot_tol=0.1)
    ep.hold(G_OPEN, 20, "insert:settle")
    return True


def R_from_rotvec(r):
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def in_cavity(ep, mw):
    """whole pudding box (8 corners of g1) inside the cavity of microwave mw: between the side walls g3/g4, above the floor
    g7 top - 5 mm, below the ceiling g6, behind the front edge of the side walls; plus LIBERO In(pudding, mw heating region)"""
    m, d = ep.m, ep.d; Rm = d.body(f"{mw}_main").xmat.reshape(3, 3); c = d.body(f"{mw}_main").xpos
    Lf = lambda p: Rm.T @ (np.asarray(p) - c)
    g = lambda k: m.geom(f"{mw}_g{k}").id
    p, Rc = pud(ep)
    corners = np.array([Lf(p + Rc @ (HALF * np.array(sg))) for sg in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)])
    x0 = Lf(d.geom_xpos[g(3)])[0] + m.geom_size[g(3)][0]; x1 = Lf(d.geom_xpos[g(4)])[0] - m.geom_size[g(4)][0]
    z0 = Lf(d.geom_xpos[g(7)])[2] + m.geom_size[g(7)][2]; z1 = Lf(d.geom_xpos[g(6)])[2] - m.geom_size[g(6)][2]
    y0 = Lf(d.geom_xpos[g(3)])[1] - m.geom_size[g(3)][1]
    inside = bool((corners[:, 0] > x0).all() and (corners[:, 0] < x1).all() and (corners[:, 2] > z0 - 0.005).all()
                  and (corners[:, 2] < z1).all() and (corners[:, 1] > y0).all())
    st_d = ep.env.env.object_states_dict
    libero_in = bool(eval_predicate_fn("in", st_d[P.OBJ], st_d[f"{mw}_heating_region"]))
    return inside, dict(centre_local_mm=(Lf(p) * 1000).round(1).tolist(), min_y_margin_mm=round(float(corners[:, 1].min() - y0) * 1000, 1),
                        libero_in=libero_in)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--npz", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--idx", default="0-3"); ap.add_argument("--spot-y", type=float, default=0.17)
    ap.add_argument("--clear-back", type=int, default=1); ap.add_argument("--close-drawer", type=int, default=1); ap.add_argument("--widen-upper", type=float, default=115.0); ap.add_argument("--order", default="stage", choices=["drawer_first", "mw_first", "stage"]); ap.add_argument("--spot", type=float, nargs=2, default=[0.10, 0.05]); ap.add_argument("--place", default="pitch", choices=["pitch", "regrasp"])
    a = ap.parse_args()
    Z = np.load(HERE / "main" / "init_states_hidden" / f"{a.npz}.npz")
    out = HERE / "main" / "runs" / f"place76_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    env = P.make_env(256); env.seed(7)
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, hi + 1):
        t0 = time.time()
        env.reset(); obs = env.set_init_state(Z["states"][i])
        for _ in range(R.WAIT):
            obs, *_ = env.step(R.DUMMY)
        empty, lvl = str(Z["empty"][i]), str(Z["drawer"][i]); mw = P.MWS[empty]; other = P.MWS["upper" if empty == "lower" else "lower"]
        vw = cv2.VideoWriter(str(out / f"{i}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (448, 224))
        ep = P.make_ep(env, obs, vw, mw); d = ep.d
        mug0 = d.body(f"{S.MUG}_main").xpos.copy()
        jadr = {w: ep.m.joint(f"{w}_microjoint").qposadr[0] for w in P.MWS.values()}
        trace = []; _step = ep.step; door_hits = {}
        def step_log(act, phase, **kw):
            r_ = _step(act, phase, **kw)
            for ci in range(d.ncon):
                c_ = d.contact[ci]
                for g_a, g_b in ((c_.geom1, c_.geom2), (c_.geom2, c_.geom1)):
                    if ep.m.geom_bodyid[g_a] in ep.robot_b and "microdoor" in ep.m.body(ep.m.geom_bodyid[g_b]).name:
                        door_hits.setdefault(f"{phase}|{ep.m.geom(g_a).name}|{ep.m.body(ep.m.geom_bodyid[g_b]).name}", ep.k)
            ep.done = False     # (76) success is our own in_cavity check; G76.bddl's goal (In microwave_1) is only a placeholder
            dd = {w: round(float(np.degrees(-d.qpos[a_])), 1) for w, a_ in jadr.items()}
            if not trace or trace[-1][0] != phase:
                trace.append([phase, ep.k, dd, dd])
            else:
                trace[-1][3] = dd
            return r_
        ep.step = step_log
        ev = []
        try:
            def do_mw():
                k0 = ep.k; ep.open_mw(bar_dy=P.BAR_DY[empty], clear_back=a.clear_back and empty == "upper", widen_deg=(a.widen_upper if empty == "upper" else 90.0)); r = ep.return_arm()
                ev.append(dict(ev="open_mw", steps=ep.k - k0, door_deg=ep.door_deg(), ret=r["reached"]))
            def do_drawer():
                k0 = ep.k; ep._open_script(lvl, f"open_{lvl}"); q_ = ep.q(lvl); ep.back_off(lvl); r = ep.return_arm()
                ev.append(dict(ev="open_drawer", lvl=lvl, steps=ep.k - k0, q=round(q_, 4), ret=r["reached"], door_deg=ep.door_deg()))
            if a.order == "stage":
                do_drawer()
                k0 = ep.k; Rg, ok = grasp_from_drawer(ep, lvl); ev.append(dict(ev="grasp", ok=ok, steps=ep.k - k0))
                if not ok:
                    raise R.Budget()
                k0 = ep.k; stage_on_table(ep, Rg, a.spot); r = ep.return_arm()
                ev.append(dict(ev="stage", steps=ep.k - k0, ret=r["reached"], q=round(ep.q(lvl), 4)))
                if a.close_drawer:
                    c_ = close_drawer(ep, lvl); r = ep.return_arm(); c_.update(ev="close_drawer", ret=r["reached"],
                                                                                 pud_mm=(1000 * pud(ep)[0]).round(1).tolist()); ev.append(c_)
                do_mw()
                ev[-1]["pud_after_mw_mm"] = (1000 * pud(ep)[0]).round(1).tolist()
                k0 = ep.k; Rg, ok = grasp_from_table(ep); ev.append(dict(ev="tgrasp", ok=ok, steps=ep.k - k0, door_deg=ep.door_deg()))
            else:
                for f_ in ((do_drawer, do_mw) if a.order == "drawer_first" else (do_mw, do_drawer)):
                    f_()
                k0 = ep.k; Rg, ok = grasp_from_drawer(ep, lvl); ev.append(dict(ev="grasp", ok=ok, steps=ep.k - k0, door_deg=ep.door_deg()))
            if ok:
                k0 = ep.k; ok2 = (place_pitched(ep, Rg) if a.place == "pitch" else place_in_mw(ep, Rg, spot_y=a.spot_y)); r = ep.return_arm()
                ev.append(dict(ev="place", ok=ok2, steps=ep.k - k0, ret=r["reached"], door_deg=ep.door_deg()))
        except R.Budget:
            ev.append(dict(ev="budget"))
        vw.release()
        inn, pl = in_cavity(ep, mw); inn_other, _ = in_cavity(ep, other)
        res = dict(i=i, empty=empty, drawer=lvl, success=inn, in_other=inn_other, pud_local_mm=pl, steps=ep.k, steps_return=ep.k_ret,
                   steps_budgeted=ep.k - ep.k_ret, door_deg_end=ep.door_deg(),
                   mug_moved_mm=round(float(np.linalg.norm(d.body(f"{S.MUG}_main").xpos - mug0)) * 1000, 1),
                   events=ev, phases=ep.ph, door_trace=trace, door_hits=door_hits, wall_s=round(time.time() - t0, 1))
        for c in P.CAMS:
            cv2.imwrite(str(out / f"{i}_end_{c}.png"), cv2.cvtColor(ep.obs[f"{c}_image"][::-1, ::-1], cv2.COLOR_RGB2BGR))
        json.dump(res, open(out / f"{i}.json", "w"), indent=1, default=str)
        print(json.dumps(res, default=str), flush=True)


if __name__ == "__main__":
    main()
