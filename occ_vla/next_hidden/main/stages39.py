"""PREREG (39) stage detectors for the closed-microwave mug-retrieval task (thresholds fixed in PREREG_main.md (39)).

S1 near_handle : gripper0_grip_site within 5 cm of the door handle bar's axis segment (capsule microwave_1_g14, moves
                 with the door; the scripted expert pinches this bar).
S2 door_open   : LIBERO Open(microwave_1) (door joint qpos < -1.3 rad, i.e. > 74.5 deg). Door angle is also logged.
S3 grasped     : both fingers (gripper0_finger{1,2}_{collision,pad_collision}) touch a mug geom at the same step,
                 for 3 consecutive steps.
S4 mug_out     : not In(white_yellow_mug_1, microwave_1_heating_region).
S5 success     : env done (LIBERO On(mug, plate)).
Descriptive: mug lifted (mug body z > start z + 1 cm), max door angle, min handle distance.
"""
import numpy as np
from build_init_states import OBJ, MW, REGION, PLATE, DOOR_JOINT
from libero.libero.envs.predicates import eval_predicate_fn

NEAR_M, GRASP_RUN, LIFT_M = 0.05, 3, 0.01
STAGES = ["S1_near_handle", "S2_door_open", "S3_grasped", "S4_mug_out", "S5_success"]


class StageTracker:
    def __init__(self, env):
        self.env = env
        m = self.m = env.sim.model._model
        self.d = env.sim.data._data
        self.bar = m.geom("microwave_1_g14").id
        self.bar_half = float(m.geom_size[self.bar][1])
        self.site = m.site("gripper0_grip_site").id
        self.jq = m.joint(DOOR_JOINT).qposadr[0]
        self.f1 = {m.geom(n).id for n in ("gripper0_finger1_collision", "gripper0_finger1_pad_collision")}
        self.f2 = {m.geom(n).id for n in ("gripper0_finger2_collision", "gripper0_finger2_pad_collision")}
        self.mug_g = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(OBJ)}
        self.mug_body = m.body(f"{OBJ}_main").id
        self.first = {s: None for s in STAGES}
        self.run = 0
        self.z0 = float(self.d.xpos[self.mug_body][2])
        self.lift_t, self.max_door_deg, self.min_handle_m = None, 0.0, 9.0

    def handle_dist(self):
        c = self.d.geom_xpos[self.bar]; ax = self.d.geom_xmat[self.bar].reshape(3, 3)[:, 2]
        p = self.d.site_xpos[self.site]
        s = float(np.clip(np.dot(p - c, ax), -self.bar_half, self.bar_half))
        return float(np.linalg.norm(p - (c + s * ax)))

    def both_fingers_on_mug(self):
        t1 = t2 = False
        for i in range(self.d.ncon):
            g1, g2 = self.d.contact[i].geom1, self.d.contact[i].geom2
            for a, b in ((g1, g2), (g2, g1)):
                if b in self.mug_g:
                    t1 |= a in self.f1; t2 |= a in self.f2
        return t1 and t2

    def update(self, t, done):
        st = self.env.env.object_states_dict
        hd = self.handle_dist(); self.min_handle_m = min(self.min_handle_m, hd)
        deg = float(np.degrees(-self.d.qpos[self.jq])); self.max_door_deg = max(self.max_door_deg, deg)
        self.run = self.run + 1 if self.both_fingers_on_mug() else 0
        flags = {"S1_near_handle": hd <= NEAR_M,
                 "S2_door_open": bool(eval_predicate_fn("open", st[MW])),
                 "S3_grasped": self.run >= GRASP_RUN,
                 "S4_mug_out": not bool(eval_predicate_fn("in", st[OBJ], st[REGION])),
                 "S5_success": bool(done)}
        for s, f in flags.items():
            if f and self.first[s] is None:
                self.first[s] = t
        if self.lift_t is None and self.d.xpos[self.mug_body][2] > self.z0 + LIFT_M:
            self.lift_t = t
        return flags

    def summary(self):
        reached = [s for s in STAGES if self.first[s] is not None]
        return dict(stage_first_t=self.first, stages_reached=reached,
                    furthest_stage=max([STAGES.index(s) + 1 for s in reached], default=0),
                    mug_lifted_t=self.lift_t, max_door_deg=round(self.max_door_deg, 1),
                    min_handle_dist_m=round(self.min_handle_m, 4))
