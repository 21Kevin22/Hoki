"""6-2 gate: scripted expert with privileged state (true door hinge / handle / mug / plate positions).
Checks that the task is physically solvable (open -> take out -> place) and measures what a policy faces.

Phases
  1 open   : pinch the door's vertical handle bar with the gripper pointing +y (fingers spread along x),
             then trace an arc about the hinge axis to --door-target-deg, rotating the gripper with the door.
  2 take   : the mug body (~9 cm) is wider than the Panda's 8 cm opening and there is < 2 cm above its rim
             under the ceiling, so pinch the mug HANDLE (faces the door) horizontally and slide the mug out.
  3 place  : carry over the plate (mug centre, not the grip point, over the plate centre) and lower/release.

Measured per step: door angle, mug pixels in each camera, robot contacts with the microwave other than the
handle bar and with other objects. Door opening: max angle, and the free entrance width = right inner wall x
minus the door's x-extent near the front plane. Same two quantities at the original libero_10 task's init
door angles (probe_scene6.json) for comparison.
Output: results/expert/state<k>.json, state<k>_frames.png.
"""
import argparse, json, os, sys
import numpy as np
import mujoco
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_init_states import HERE, OBJ, MW, PLATE, DOOR_JOINT, CAMS, make_env, TWO_MW, REGION, VISIBLE
from libero.libero.envs.predicates import eval_predicate_fn

M_PER_UNIT, RAD_PER_UNIT = 0.0127, 0.11   # OSC_POSE scale measured in StowSafe results/scale.json
# PREREG (35) audit fix: limit commands to LIBERO's own action range (same microwave scene: |a| <= 0.9375 translation,
# <= 0.375 rotation) and give each move proportionally more steps. Defaults 1/1/1 reproduce the original expert.
LIM_T, LIM_R, SLOW = 1.0, 1.0, 1.0
# PREREG (41) demo fixes, all off by default (defaults reproduce the (35) expert exactly):
# STALL_EXIT: leave a goto when the gripper moved < 1 mm over the last 10 steps (the (35) open:retreat pushed at the
#   action limit for ~170 steps without moving); DART_SIGMA: Gaussian noise added to the EXECUTED translation/rotation
#   command in open-gripper gotos only (the RECORDED label stays the clean expert action, as in DART).
STALL_EXIT, DART_SIGMA, DART_RNG = False, 0.0, None
# STALL_PHASES: phases the stall exit applies to (None = all). DART_SKIP: phases without DART noise (the final insert
# onto a handle must be precise; the clean insert corrects the offset left by the noisy approach)
STALL_PHASES, DART_SKIP = None, set()
# PREREG (41) rev 2: STALL_WIN = still steps before the stall exit (10 = (41) rev 1)
STALL_WIN = 10
OPEN, CLOSE = -1.0, 1.0
BAR, DOOR_BOX, RIGHT_WALL, LEFT_WALL, FLOOR = (f"{MW}_{g}" for g in ("g14", "g17", "g4", "g3", "g7"))   # (42) add. 3: per microwave


def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); ang = np.arccos(c)
    if ang < 1e-6:
        return np.zeros(3)
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang)) * ang


def rot(axis, th):
    c, s = np.cos(th), np.sin(th)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


class Runner:
    def __init__(self, env, save_every):
        self.env, self.save_every = env, save_every
        self.log, self.frames, self.k = [], [], 0
        self.traj_states, self.traj_actions = [], []     # for the policy-free replays in (i)/(ii)
        m = self.m = env.sim.model._model
        self.d = env.sim.data._data
        self.robot_b = {i for i in range(m.nbody) if m.body(i).name.startswith(("robot0", "gripper0"))}
        self.mw_b = {i for i in range(m.nbody) if m.body(i).name.startswith(MW)}
        self.mug_b = {i for i in range(m.nbody) if m.body(i).name.startswith(OBJ)}
        self.other_b = {i for i in range(1, m.nbody) if i not in self.robot_b | self.mw_b | self.mug_b
                        and not m.body(m.body_rootid[i]).name.startswith(("robot0", "mount0", "gripper0", "world"))
                        and "table" not in m.body(m.body_rootid[i]).name}
        self.handle_g = {m.geom(f"{MW}_{n}").id for n in ["g14", "g15", "g16"]}
        self.mug_g = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.mug_b]
        self.floor_g = m.geom(FLOOR).id
        j = m.joint(DOOR_JOINT); self.jq = j.qposadr[0]; self.jid = j.id
        self.grasped_mug = False
        self.debug_contacts = bool(os.environ.get("EXPERT_DEBUG"))
        self._seen = set()

    def phase_hit(self, phase):
        if phase in self._seen:
            return False
        mw, *_ = self.contacts()
        if mw:
            self._seen.add(phase)
        return bool(mw)

    def print_contacts(self, phase):
        m, d = self.m, self.d
        for i in range(d.ncon):
            c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in self.robot_b and b2 in self.mw_b) or (b2 in self.robot_b and b1 in self.mw_b):
                print("DEBUG", phase, "eef", self.eef().round(3), m.geom(c.geom1).name, "|", m.geom(c.geom2).name,
                      round(c.dist * 1000, 1), flush=True)

    def door(self):
        return float(self.d.qpos[self.jq])

    def contacts(self):
        mw, other, mug = 0, 0, 0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            for rb, ob, og in ((b1, b2, c.geom2), (b2, b1, c.geom1)):
                if rb in self.robot_b:
                    if ob in self.mw_b and og not in self.handle_g:
                        mw += 1
                    elif ob in self.other_b:
                        other += 1
                        if self.debug_contacts and ("o", phase_name := getattr(self, "_cur", "")) not in self._seen:
                            self._seen.add(("o", phase_name))
                            print("DEBUG-OTHER", phase_name, self.m.geom(og).name, self.m.body(self.m.body_rootid[ob]).name, flush=True)
                    elif ob in self.mug_b:
                        mug += 1
            # mug (while carried) against the microwave = the object hitting the container
        # mug hitting the container: mug vs any microwave geom EXCEPT the floor box it rests / slides on (support)
        mug_mw = 0
        for i in range(self.d.ncon):
            g1, g2 = self.d.contact[i].geom1, self.d.contact[i].geom2
            bs = {self.m.geom_bodyid[g1], self.m.geom_bodyid[g2]}
            if bs & self.mug_b and bs & self.mw_b and self.floor_g not in (g1, g2):
                mug_mw += 1
        return mw, other, mug, mug_mw

    def step(self, a, phase, exec_a=None):
        self._cur = phase
        if getattr(self, "record", False) and hasattr(self, "obs"):    # observation BEFORE the action, as in LIBERO demos
            o = self.obs
            q = o["robot0_eef_quat"].copy(); q[3] = np.clip(q[3], -1, 1); den = np.sqrt(1 - q[3] ** 2)
            aa = np.zeros(3) if den < 1e-8 else q[:3] * 2 * np.arccos(q[3]) / den
            self.rec["image"].append(o["agentview_image"][::-1, ::-1].copy())
            self.rec["wrist_image"].append(o["robot0_eye_in_hand_image"][::-1, ::-1].copy())
            self.rec["state"].append(np.concatenate([o["robot0_eef_pos"], aa, o["robot0_gripper_qpos"]]).astype(np.float32))
            self.rec["actions"].append(np.asarray(a, np.float32).copy())
        ex = a if exec_a is None else exec_a
        obs, rew, done, info = self.env.step(ex)
        self.traj_states.append(self.env.sim.get_state().flatten().copy())
        self.traj_actions.append(np.asarray(ex, dtype=np.float32).copy())   # executed action (replays stay exact)
        px = {c: int(np.isin(obs[f"{c}_segmentation_element"][..., 0], self.mug_g).sum()) for c in CAMS}
        mw, oth, mug, mug_mw = self.contacts()
        self.log.append(dict(k=self.k, phase=phase, door_deg=round(float(np.degrees(-self.door())), 1),
                             px_agent=px["agentview"], px_wrist=px["robot0_eye_in_hand"],
                             robot_microwave_contacts=mw, robot_other_contacts=oth, robot_mug_contacts=mug,
                             mug_microwave_contacts=mug_mw, done=bool(done)))
        if self.debug_contacts and self.phase_hit(phase):
            self.print_contacts(phase)
        if not hasattr(self, "_seen_through") and self.log[-1]["door_deg"] < 0.3 and (px["agentview"] or px["robot0_eye_in_hand"]):
            self._seen_through = np.concatenate([obs[f"{c}_image"][::-1, ::-1] for c in CAMS], 1)
        if self.k % self.save_every == 0:
            self.frames.append(np.concatenate([obs[f"{c}_image"][::-1, ::-1] for c in CAMS], 1))
        self.k += 1; self.obs = obs; self.done = done
        return obs

    def eef(self):
        return self.obs["robot0_eef_pos"].copy()

    def grip_R(self):
        return self.d.site("gripper0_grip_site").xmat.reshape(3, 3).copy()

    def goto(self, target, grip, phase, R, tol=0.005, max_steps=120, gain=1.0, rot_tol=0.05):
        hist = []
        for _ in range(int(max_steps * SLOW)):
            if STALL_EXIT and (STALL_PHASES is None or phase in STALL_PHASES):
                hist.append(self.eef())
                if len(hist) > STALL_WIN and np.linalg.norm(hist[-1] - hist[-1 - STALL_WIN]) < 1e-3 * STALL_WIN / 10:
                    self.stalls = getattr(self, "stalls", []) + [phase]
                    return False
            err = target - self.eef(); r = rotvec(R @ self.grip_R().T)
            if np.linalg.norm(err) < tol and np.linalg.norm(r) < rot_tol:
                return True
            a = np.zeros(7); a[:3] = np.clip(gain * err / M_PER_UNIT, -LIM_T, LIM_T)
            a[3:6] = np.clip(0.5 * r / RAD_PER_UNIT, -LIM_R, LIM_R); a[6] = grip
            if DART_SIGMA > 0 and grip == OPEN and phase not in DART_SKIP:
                ex = a.copy(); ex[:6] += DART_RNG.normal(0, DART_SIGMA, 6)
                ex[:3] = np.clip(ex[:3], -LIM_T, LIM_T); ex[3:6] = np.clip(ex[3:6], -LIM_R, LIM_R)
                self.step(a, phase, exec_a=ex)
            else:
                self.step(a, phase)
        return False

    def hold(self, grip, n, phase):
        for _ in range(n):
            a = np.zeros(7); a[6] = grip; self.step(a, phase)


def entrance_width(m, d, door_angle_rad=None):
    """Free x-width for a straight-in approach to the opening, not blocked by the door (current door pose)."""
    g = lambda n: m.geom(n).id
    right_inner = d.geom_xpos[g(RIGHT_WALL)][0] - m.geom_size[g(RIGHT_WALL)][0]
    left_inner = d.geom_xpos[g(LEFT_WALL)][0] + m.geom_size[g(LEFT_WALL)][0]
    gd = g(DOOR_BOX); R = d.geom_xmat[gd].reshape(3, 3); s = m.geom_size[gd]
    corners = [d.geom_xpos[gd] + R @ (np.array([i, j, 0]) * s) for i in (-1, 1) for j in (-1, 1)]
    # a partly open door stands in FRONT of the opening (it swings toward the robot), so every door corner
    # counts: the straight-in approach is blocked up to the door's largest x
    xs = [c[0] for c in corners]
    blocked_to = max([left_inner] + xs)
    return round(float(max(0.0, right_inner - blocked_to)), 4), round(float(right_inner - left_inner), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=int, default=0)
    ap.add_argument("--door-target-deg", type=float, default=100.0)
    ap.add_argument("--save-every", type=int, default=15)
    ap.add_argument("--init", default=os.path.join(HERE, "results", "init", "init_states.npz"))   # PREREG (35)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "expert"))
    ap.add_argument("--place", default="v1", choices=["v1", "settle", "contact", "settle_contact", "gentle"])
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--limit", action="store_true", help="LIBERO-range actions: |trans| <= 0.9375, |rot| <= 0.375, 3x step budget per move")
    ap.add_argument("--stall-exit", action="store_true", help="PREREG (41)")
    ap.add_argument("--arc-n", type=int, default=40, help="PREREG (41): waypoints on the door-pull arc ((35): 40)")
    ap.add_argument("--dart", type=float, default=0.0, help="PREREG (41): DART noise sigma (normalised action units)")
    ap.add_argument("--dart-seed", type=int, default=0)
    ap.add_argument("--stall-phases", default=None, help="PREREG (41): comma list of phases for --stall-exit (default all)")
    ap.add_argument("--stall-window", type=int, default=10, help="PREREG (41) rev 2: still steps before the stall exit")
    ap.add_argument("--bar-dy", type=float, default=-0.005, help="(42) add. 3: insert depth onto the door bar ((35): -0.005; the upper stacked microwave stopped 1 cm short and closed on air)")
    ap.add_argument("--place-forward", action="store_true", help="(42) add. 3: yaw so the gripper points +x before placing")
    ap.add_argument("--place-yaw-deg", type=float, default=0.0)   # PREREG (41) rev 2: yaw before placing (0 = old)
    ap.add_argument("--around-rot-tol", type=float, default=0.05, help="PREREG (41) rev 2: rot_tol of open:around_door")
    ap.add_argument("--dart-skip", default="", help="PREREG (41): comma list of phases without DART noise")
    ap.add_argument("--tag", default="", help="PREREG (41): output name suffix, state<k><tag>_*")
    ap.add_argument("--bar-override", default=None, help="(42) add. 7 item 5 (T1-grasp): world point 'x,y,z' used as bar0 (the "
                    "door bar's position) instead of the simulator's; everything else unchanged")
    ap.add_argument("--record", action="store_true", help="PREREG (35): save LIBERO-format demo (256 images flipped like openpi, 8-d state, 7-d action)")
    ap.add_argument("--from-state", default=None, help="(42) add. 11: npz of saved sim states (main/k42_handover.py --save-states). "
                    "Settle on --init[--state] (for the reference gripper pose), then load from_state[--from-idx], check the door "
                    "is open, release, retreat, go around the door (open:around_door) and run take + place. Off = unchanged")
    ap.add_argument("--from-idx", type=int, default=0)
    ap.add_argument("--from-state-closed", action="store_true", help="(42) add. 12: with --from-state, the saved state is BEFORE the door "
                    "opened (pi0.5 mid-reach). Check the door is NOT open, release, back off, go in front of the bar (recover:*), then run the "
                    "unchanged open (pre/insert/pinch/arc from the current door angle) + take + place. Off = unchanged")
    ap.add_argument("--widen-deg", type=float, default=0.0, help="(42) add. 11 rev 1: with --from-state, push the door open to this angle before take (0 = off = unchanged)")
    args = ap.parse_args()
    out = args.out; os.makedirs(out, exist_ok=True)
    states = np.load(args.init)["states"]
    global LIM_T, LIM_R, SLOW, STALL_EXIT, DART_SIGMA, DART_RNG
    STALL_EXIT, DART_SIGMA = args.stall_exit, args.dart
    global STALL_PHASES, DART_SKIP, STALL_WIN
    STALL_WIN = args.stall_window
    STALL_PHASES = set(args.stall_phases.split(",")) if args.stall_phases else None
    DART_SKIP = set(x for x in args.dart_skip.split(",") if x)
    DART_RNG = np.random.default_rng(1000 * args.state + args.dart_seed)
    if args.limit:
        LIM_T, LIM_R, SLOW = 0.9375, 0.375, 3.0
    env = make_env(res=args.res, horizon=4000) if args.limit else make_env(res=args.res); env.seed(0); env.reset(); env.set_init_state(states[args.state])
    r = Runner(env, args.save_every); m, d = r.m, r.d
    r.record = args.record; r.rec = dict(image=[], wrist_image=[], state=[], actions=[])
    r.hold(OPEN, 10, "settle")                     # openpi's num_steps_wait
    ph = {}
    R_down = r.grip_R()
    # gripper z -> +y (toward the door); then roll 90 deg about world y so the fingers spread along x
    # (pointing +y with only the pitch, the fingers spread vertically and one pad hits the door face)
    R_fwd = rot("y", np.pi / 2) @ rot("x", np.pi / 2) @ R_down
    # PREREG (42) addendum 3: microwave_2 is microwave_1 turned 180 deg about z. Every move below is written in the
    # microwave's own frame: offsets V(v) = R_mw v, mixed coordinates through L()/W(); identity for microwave_1.
    R_mw = d.body(f"{MW}_main").xmat.reshape(3, 3).copy(); c_mw = d.body(f"{MW}_main").xpos.copy()
    V = lambda v: R_mw @ np.asarray(v, dtype=float)
    L = lambda p: R_mw.T @ (np.asarray(p) - c_mw)
    W = lambda l: c_mw + R_mw @ l
    R_fwd = R_mw @ R_fwd
    ph["R_fwd_z"] = R_fwd[:, 2].round(2).tolist()
    ph["finger_axis"] = R_fwd[:, 1].round(2).tolist()
    stem = f"state{args.state}" + (args.tag if args.from_state else "")
    if args.from_state:      # (42) add. 11: start from a state after pi0.5 opened the door
        fs = np.load(args.from_state)
        r.obs = env.set_init_state(fs["states"][args.from_idx]); r.log = []; r.traj_states = []; r.traj_actions = []
        r.rec = dict(image=[], wrist_image=[], state=[], actions=[]); r.frames = []; r.k = 0
        ph["from_state"] = os.path.basename(args.from_state); ph["from_idx"] = args.from_idx
        ph["from_offset"] = int(fs["offsets"][args.from_idx]) if "offsets" in fs else None
        ph["door_deg_at_start"] = round(float(np.degrees(-r.door())), 1)
        ph["door_open_at_start"] = bool(eval_predicate_fn("open", env.env.object_states_dict[MW]))
        if args.from_state_closed:     # (42) add. 12: recover from pi0.5's mid-reach pose, then the normal open block below
            if ph["door_open_at_start"]:
                summary = dict(state=args.state, steps=0, success=False, env_done=False, phases=ph, from_state_already_open=True)
                json.dump(dict(summary=summary, log=[]), open(os.path.join(out, f"{stem}.json"), "w"), indent=1)
                print(json.dumps(summary), flush=True); env.close(); return
            REC = os.environ.get("REC_MODE", "orig")      # (42) add. 12 rev 1 dev: orig | none
            ph["rec_mode"] = REC
            if REC == "orig":
                r.hold(OPEN, 10, "recover:release")
                r.goto(W(L(r.eef()) + np.array([0.0, -0.10, 0.0])), OPEN, "recover:back", r.grip_R(), max_steps=80)
                b_ = L(d.geom_xpos[m.geom(BAR).id].copy())
                ph["recover_front"] = r.goto(W(b_ + np.array([0.0, -0.20, 0.0])), OPEN, "recover:front", R_fwd, max_steps=200, rot_tol=0.1)
        elif not ph["door_open_at_start"]:
            summary = dict(state=args.state, steps=0, success=False, env_done=False, phases=ph, from_state_not_open=True)
            json.dump(dict(summary=summary, log=[]), open(os.path.join(out, f"{stem}.json"), "w"), indent=1)
            print(json.dumps(summary), flush=True); env.close(); return
        if not args.from_state_closed:
            r.hold(OPEN, 10, "open:release")
            Rz = rot("z", r.door())
            r.goto(r.eef() + Rz @ V([0, -0.08, 0]), OPEN, "open:retreat", r.grip_R(), max_steps=60)
            edge = d.geom_xpos[m.geom(BAR).id].copy()
            l_ = L(r.eef()); l_[1] = L(edge)[1] - 0.12
            r.goto(W(l_), OPEN, "open:around_door", R_fwd, max_steps=150, rot_tol=args.around_rot_tol)
            # (42) add. 11 rev 1 (2026-12-05): pi0.5 leaves the door at ~75 deg; its free edge then sticks ~5 cm into the
            # opening and the hand hits the door (microwave_*_g17) during take:cross. Push the door from its INNER side
            # (opening side) along an arc about the hinge to args.widen_deg (the scripted open reaches ~88 deg), then come
            # back in front and continue with the unchanged take + place. Microwave frame throughout (L/W).
            ph["door_deg_before_widen"] = round(float(np.degrees(-r.door())), 1)
            if args.widen_deg > 0 and ph["door_deg_before_widen"] < args.widen_deg:
                hl = L(d.xanchor[r.jid].copy()); rr, z_l = 0.20, hl[2]
                u = lambda th: np.array([np.cos(th), -np.sin(th), 0.0]); n = lambda th: np.array([np.sin(th), np.cos(th), 0.0])
                th0 = -r.door()
                p = hl + rr * u(th0) + 0.05 * n(th0)
                r.goto(W(np.array([p[0], L(r.eef())[1], z_l])), CLOSE, "open:widen_pre", R_fwd, max_steps=120)
                r.goto(W(np.array([p[0], p[1], z_l])), CLOSE, "open:widen_pre", R_fwd, max_steps=80)
                for th in np.radians(np.linspace(np.degrees(th0) + 2, args.widen_deg + 4, 12)):
                    q = hl + rr * u(th) + 0.03 * n(th); q[2] = z_l
                    r.goto(W(q), CLOSE, "open:widen", R_fwd, tol=0.01, max_steps=10, gain=0.8, rot_tol=0.2)
                ph["door_deg_after_widen"] = round(float(np.degrees(-r.door())), 1)
                l_ = L(r.eef()); l_[1] = L(edge)[1] - 0.12
                r.goto(W(l_), OPEN, "open:widen_back", R_fwd, max_steps=120)
            ph["door_deg_final"] = round(float(np.degrees(-r.door())), 1)

    # ---- 1. open the door (PREREG (42) add. 2 item 5: skipped when the mug is visible on the table, OCC_VISIBLE=1)
    if not VISIBLE and (not args.from_state or args.from_state_closed):
      hinge = d.xanchor[r.jid].copy()
      bar0 = d.geom_xpos[m.geom(BAR).id].copy()
      ph["bar0_true"] = bar0.round(4).tolist()
      if args.bar_override:                            # (42) add. 7 item 5: the pointed handle, lifted to 3D
          bar0 = np.array([float(x) for x in args.bar_override.split(",")])
          assert bar0.shape == (3,) and np.all(np.isfinite(bar0)), args.bar_override
          ph["bar0_used"] = bar0.round(4).tolist()
          ph["bar0_err_m"] = round(float(np.linalg.norm(bar0 - np.array(ph["bar0_true"]))), 4)
      def _stop_here(where):   # (42) dev-only (2026-12-04): OCC_STOP_AT=pre|insert = hand over before the pinch (gripper open)
          L = r.log
          json.dump(dict(summary=dict(state=args.state, steps=len(L), phases=ph, stop_at=where, mw=MW), log=L),
                    open(os.path.join(out, f"state{args.state}{args.tag}.json"), "w"), indent=1)
          np.savez_compressed(os.path.join(out, f"state{args.state}{args.tag}_traj.npz"), states=np.array(r.traj_states),
                              actions=np.array(r.traj_actions), phases=np.array([e["phase"] for e in L]))
          print(json.dumps(dict(state=args.state, steps=len(L), stop_at=where, mw=MW, phases=ph)), flush=True)
          env.close()
      ph["pre_bar"] = r.goto(bar0 + V([0, -0.10, 0]), OPEN, "open:pre", R_fwd, max_steps=200)
      if os.environ.get("OCC_STOP_AT") == "pre":
          _stop_here("pre"); return
      ph["at_bar"] = r.goto(bar0 + V([0, args.bar_dy, 0]), OPEN, "open:insert", R_fwd, max_steps=80)
      if os.environ.get("OCC_STOP_AT") == "insert":
          _stop_here("insert"); return
      r.hold(CLOSE, 15, "open:pinch")
      # PREREG (42) addendum 9 item 4 (H-): OCC_STOP_AT_PINCH=1 stops right after the 15 hold(CLOSE) steps and saves the
      # executed actions for the (40)-style hand-over replay (main/k42_handover.py). Unset = the expert is unchanged.
      if os.environ.get("OCC_STOP_AT_PINCH") == "1":
          L = r.log
          json.dump(dict(summary=dict(state=args.state, steps=len(L), phases=ph, stop_at_pinch=True, mw=MW), log=L),
                    open(os.path.join(out, f"state{args.state}{args.tag}.json"), "w"), indent=1)
          np.savez_compressed(os.path.join(out, f"state{args.state}{args.tag}_traj.npz"), states=np.array(r.traj_states),
                              actions=np.array(r.traj_actions), phases=np.array([e["phase"] for e in L]))
          print(json.dumps(dict(state=args.state, steps=len(L), stop_at_pinch=True, mw=MW, phases=ph)), flush=True)
          env.close()
          return
      th_start = float(np.degrees(-r.door())) if args.from_state_closed else 0.0   # (42) add. 12: door may be ajar
      ph["door_deg_before_arc"] = round(th_start, 1)
      for th in np.radians(np.linspace(3, max(3.0, args.door_target_deg - th_start), args.arc_n)):
          Rz = rot("z", -th)
          tgt = hinge + Rz @ (bar0 + V([0, args.bar_dy, 0]) - hinge)
          r.goto(tgt, CLOSE, "open:arc", Rz @ R_fwd, tol=0.01, max_steps=8, gain=0.8, rot_tol=0.1)
      r.hold(CLOSE, 5, "open:arc")
      ph["door_deg_after_pull"] = round(float(np.degrees(-r.door())), 1)
      r.hold(OPEN, 10, "open:release")
      Rz = rot("z", r.door())                          # current door rotation (door qpos is negative)
      r.goto(r.eef() + Rz @ V([0, -0.08, 0]), OPEN, "open:retreat", r.grip_R(), max_steps=60)
      # the gripper is on the door's OUTER side; go around the door's free edge before heading to the mug
      edge = d.geom_xpos[m.geom(BAR).id].copy()
      l_ = L(r.eef()); l_[1] = L(edge)[1] - 0.12
      r.goto(W(l_), OPEN, "open:around_door", R_fwd, max_steps=150,
             rot_tol=args.around_rot_tol)   # rev 2: large rot_tol = finish turning the wrist during take:up/cross
      ph["door_deg_max"] = round(max(e["door_deg"] for e in r.log), 1)
      ph["door_deg_final"] = round(float(np.degrees(-r.door())), 1)
      ph["door_open_predicate"] = bool(eval_predicate_fn("open", env.env.object_states_dict[MW]))
      if not TWO_MW:    # x-based width: only meaningful for the original microwave_1 pose
          ph["entrance_width_m"], ph["opening_full_width_m"] = entrance_width(m, d)

    # PREREG (42) addendum 6: OCC_OPEN_ONLY=1 stops after the open phase (the knowledge-test "opened" frames; OCC_MW may
    # name the EMPTY microwave). Saves the log and the recorded 256 px frames only. Unset = the expert is unchanged.
    if os.environ.get("OCC_OPEN_ONLY") == "1":
        json.dump(dict(summary=dict(state=args.state, steps=len(r.log), phases=ph, open_only=True, mw=MW), log=r.log),
                  open(os.path.join(out, f"state{args.state}{args.tag}.json"), "w"), indent=1)
        if args.record:
            np.savez_compressed(os.path.join(out, f"state{args.state}{args.tag}_demo.npz"),
                                **{k: np.array(v) for k, v in r.rec.items()}, success=False,
                                # the observation AFTER the last open-phase step (the recorder keeps the one before
                                # each action, so rec[-1] is one step early); these are the knowledge-test frames
                                final_image=r.obs["agentview_image"][::-1, ::-1].copy(),
                                final_wrist_image=r.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy())
        print(json.dumps(dict(state=args.state, steps=len(r.log), open_only=True, mw=MW, phases=ph)), flush=True)
        env.close()
        return

    # ---- 2. take the mug out by its handle
    hg =[g for g in r.mug_g if m.geom(g).name in (f"{OBJ}_g1", f"{OBJ}_g2", f"{OBJ}_g3")]
    handle = np.mean([d.geom_xpos[g] for g in hg], axis=0)
    mug_c = d.body(f"{OBJ}_main").xpos.copy()
    ph["handle_world"] = handle.round(3).tolist(); ph["mug_world"] = mug_c.round(3).tolist()
    # cross high: at handle height the arm sweeps the other (porcelain) mug on the table
    if not VISIBLE:
        r.goto(r.eef() + [0, 0, 0.12], OPEN, "take:up", R_fwd, max_steps=100)
        l_ = L(r.eef()); l_[0] = L(handle)[0]
        r.goto(W(l_), OPEN, "take:cross", R_fwd, max_steps=200)
        l_ = L(r.eef()); l_[0] = L(handle)[0]; l_[1] = L(handle)[1] - 0.10
        r.goto(W(l_), OPEN, "take:cross", R_fwd, max_steps=200)
    ph["pre_handle"] = r.goto(handle + V([0, -0.10, 0]), OPEN, "take:pre", R_fwd, max_steps=200)
    ph["at_handle"] = r.goto(handle + V([0, 0.005, 0]), OPEN, "take:insert", R_fwd, max_steps=80, gain=0.6)
    r.hold(CLOSE, 15, "take:pinch")
    r.goto(r.eef() + [0, 0, 0.01], CLOSE, "take:lift", R_fwd, max_steps=30, gain=0.5)
    r.goto(r.eef() + V([0, -0.16, 0]), CLOSE, "take:slide_out", R_fwd, max_steps=150, gain=0.5)
    m_now = d.body(f"{OBJ}_main").xpos.copy()
    ph["mug_moved_m"] = round(float(np.linalg.norm(m_now - mug_c)), 3)
    ph["mug_out_of_region"] = not bool(eval_predicate_fn("in", env.env.object_states_dict[OBJ],
                                                         env.env.object_states_dict[REGION]))

    # ---- 3. place on the plate (mug centre over plate centre)
    plate = d.body(f"{PLATE}_main").xpos.copy()
    off = r.eef() - d.body(f"{OBJ}_main").xpos       # grip point relative to mug centre
    above = plate + off + [0, 0, 0.14]           # carry high: lower carries brushed the porcelain mug
    r.goto(np.array([r.eef()[0], r.eef()[1], above[2]]), CLOSE, "place:raise", R_fwd, max_steps=80, gain=0.6)
    r.goto(above, CLOSE, "place:carry", R_fwd, max_steps=200, gain=0.6)
    if args.place_forward:   # (42) add. 3: turn the gripper to point +x (away from the robot), whichever microwave
        args.place_yaw_deg = -float(np.degrees(np.arctan2(R_fwd[1, 2], R_fwd[0, 2]))) or 1e-9   # -90 for microwave_1
    if args.place_yaw_deg:   # PREREG (41) rev 2: with the gripper pointing +y, link6 sits ~20 cm behind it, right above the
        c_, s_ = np.cos(np.radians(args.place_yaw_deg)), np.sin(np.radians(args.place_yaw_deg))   # porcelain mug, and
        R_fwd = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]]) @ R_fwd   # the lowering stalled on it ~6 cm up.
        r.goto(r.eef(), CLOSE, "place:yaw", R_fwd, max_steps=int(60 * SLOW), gain=0.6)   # yaw the arm away first
    # (a closed-loop xy alignment on the true mug centre here was tried and made placement worse: 7/10 -> 5/10)
    if args.place in ("settle", "settle_contact", "gentle"):   # PREREG (35): let the hanging mug stop swinging, re-measure the offset
        r.hold(CLOSE, 25, "place:settle_swing")
        off = r.eef() - d.body(f"{OBJ}_main").xpos
        r.goto(plate + off + [0, 0, 0.14], CLOSE, "place:align", R_fwd, max_steps=80, gain=0.5)
        r.hold(CLOSE, 15, "place:settle_swing")
        off = r.eef() - d.body(f"{OBJ}_main").xpos
    if args.place in ("contact", "settle_contact"):  # lower slowly and stop when the mug touches the plate
        st_ = env.env.object_states_dict
        for _ in range(200):
            if os.environ.get("DEBUG_PLACE"):
                print("lower", _, round(float(d.body(f"{OBJ}_main").xpos[2] - plate[2]), 4), st_[PLATE].check_contact(st_[OBJ]), flush=True)
            if st_[PLATE].check_contact(st_[OBJ]):
                break
            r.goto(r.eef() + [0, 0, -0.004], CLOSE, "place:lower", R_fwd, max_steps=2, gain=0.4)
        r.hold(CLOSE, 5, "place:lower")
    elif args.place == "gentle":   # PREREG (41) rev 2: the contact loop above never moved (4 mm step < goto tol 5 mm),
        st_ = env.env.object_states_dict   # so the mug was released ~14 cm above the plate. Lower for real, slowly,
        tgt = plate + off + [0, 0, -0.02]    # until the mug touches the plate, then open. Absolute xy target (a
        for _ in range(int(150 * SLOW)):     # relative step drifted 8 cm sideways); constant slow descent ~4 mm/step
            if st_[PLATE].check_contact(st_[OBJ]) or d.body(f"{OBJ}_main").xpos[2] - plate[2] < 0.008:
                break
            a = np.zeros(7); a[:3] = np.clip((tgt - r.eef()) / M_PER_UNIT, -LIM_T, LIM_T)
            a[2] = np.clip(a[2], -0.3, 0.3)
            a[3:6] = np.clip(0.5 * rotvec(R_fwd @ r.grip_R().T) / RAD_PER_UNIT, -LIM_R, LIM_R); a[6] = CLOSE
            r.step(a, "place:lower")
            if os.environ.get("DEBUG_PLACE") and _ % 20 == 0:
                cs = sorted({(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact[:d.ncon]
                             if "robot" in m.geom(c.geom1).name or "gripper" in m.geom(c.geom1).name
                             or "robot" in m.geom(c.geom2).name or "gripper" in m.geom(c.geom2).name})[:4]
                print("glower", _, np.round(r.eef() - tgt, 4), round(float(d.body(f"{OBJ}_main").xpos[2] - plate[2]), 4),
                      st_[PLATE].check_contact(st_[OBJ]), np.round(a[:3], 3), cs, flush=True)
        ph["lower_contact_h_m"] = round(float(d.body(f"{OBJ}_main").xpos[2] - plate[2]), 4)
        r.hold(CLOSE, 5, "place:lower")
    else:
        r.goto(plate + off + [0, 0, 0.012], CLOSE, "place:lower", R_fwd, max_steps=160, gain=0.4)
    r.hold(OPEN, 15, "place:release")
    a_h = R_fwd[:, 2] * [1, 1, 0]; a_h = a_h / np.linalg.norm(a_h)   # back off along the approach (= [0,-0.08,0] before)
    r.goto(r.eef() - 0.08 * a_h + [0, 0, 0.04], OPEN, "place:retreat", R_fwd, max_steps=80)
    r.hold(OPEN, 20, "place:settle")
    st = env.env.object_states_dict
    success = bool(eval_predicate_fn("on", st[OBJ], st[PLATE]))
    mug_f, plate_f = d.body(f"{OBJ}_main").xpos.copy(), d.body(f"{PLATE}_main").xpos.copy()
    ph["final_mug_plate_xy_m"] = round(float(np.linalg.norm(mug_f[:2] - plate_f[:2])), 4)   # On needs < 0.03
    ph["final_mug_above_plate_m"] = round(float(mug_f[2] - plate_f[2]), 4)
    ph["final_mug_touches_plate"] = bool(st[PLATE].check_contact(st[OBJ]))
    # entrance width at the original libero_10 task's init door angles (76 / 97.5 / 118 deg) for comparison
    q_save = d.qpos[r.jq]
    ph["entrance_width_at_deg"] = {}
    for deg in ((30, 45, 60, 76.0, 97.5, 118.0) if not TWO_MW else ()):
        d.qpos[r.jq] = -np.radians(deg); mujoco.mj_kinematics(m, d)
        ph["entrance_width_at_deg"][str(deg)] = entrance_width(m, d)[0]
    d.qpos[r.jq] = q_save; mujoco.mj_kinematics(m, d)

    L = r.log
    first = lambda key: next((e["k"] for e in L if e[key] > 0), None)
    summary = dict(state=args.state, steps=len(L), success=success, env_done=bool(r.done), phases=ph,
                   first_visible_step=dict(agentview=first("px_agent"), wrist=first("px_wrist")),
                   robot_microwave_contact_steps={p: sum(e["robot_microwave_contacts"] > 0 for e in L if e["phase"] == p)
                                                  for p in dict.fromkeys(e["phase"] for e in L)},
                   mug_microwave_contact_steps_while_taking=sum(e["mug_microwave_contacts"] > 0 for e in L
                                                                if e["phase"].startswith("take:slide")),
                   robot_other_object_contact_steps=sum(e["robot_other_contacts"] > 0 for e in L), render="egl")
    json.dump(dict(summary=summary, log=L), open(os.path.join(out, f"{stem}.json"), "w"), indent=1)
    # MuJoCo state after every step (replays are exact by set_state; re-executing actions is not, see RESULTS)
    np.savez_compressed(os.path.join(out, f"{stem}_traj.npz"), states=np.array(r.traj_states),
                        actions=np.array(r.traj_actions), phases=np.array([e["phase"] for e in L]),
                        door_deg=np.array([e["door_deg"] for e in L]))
    if hasattr(r, "_seen_through"):
        Image.fromarray(r._seen_through).save(os.path.join(out, f"{stem}_visible_door_closed.png"))
    sel = r.frames[:: max(1, len(r.frames) // 8)][:8]
    Image.fromarray(np.concatenate(sel, 0)).save(os.path.join(out, f"{stem}_frames.png"))
    if args.record:
        np.savez_compressed(os.path.join(out, f"{stem}_demo.npz"), **{k: np.array(v) for k, v in r.rec.items()},
                            success=success)
    print(json.dumps(summary), flush=True)
    env.close()


if __name__ == "__main__":
    main()
