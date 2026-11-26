"""PREREG (18) CQBS: instead of CBF fences, scale the commanded motion near bystanders that the consequence check
predicted to move. s = 1 at r >= 6 cm, 0.25 at r <= 1 cm, linear between; r = min distance from the robot's collision
surface (and the held target, when both fingers touch it) to the predicted bystanders' surfaces. Gripper untouched."""
import numpy as np
from scipy.spatial import cKDTree
from stowsafe.spheres import body_surface_points

HOLD, R_FAR, R_NEAR, S_MIN = 20, 0.06, 0.01, 0.25


class SlowZone:
    def __init__(self, m, d, rec):
        self.m, self.d, self.rec = m, d, rec
        self.robot_b = [b for b in range(m.nbody) if rec.is_robot[b]]
        self.byst_root = {b: m.body_rootid[b] for b in rec.bystanders}
        bodies = set(self.robot_b) | {b for b in range(m.nbody) if rec.obj_root(b) in rec.p.target_roots}
        bodies |= {b for b in range(1, m.nbody) if m.body_rootid[b] in set(self.byst_root.values())}
        self.P = {b: p for b in bodies for p in [body_surface_points(m, b, include_visual=False, spacing=0.01)] if len(p)}
        self.until, self.t = {}, 0
        self.slowed = 0

    def _w(self, bodies):
        d = self.d
        L = [self.P[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in bodies if b in self.P]
        return np.concatenate(L) if L else np.zeros((0, 3))

    def scale(self, predicted, u):
        self.t += 1
        m = self.m
        for b in predicted:
            self.until[m.body_rootid[b]] = self.t + HOLD
        roots = {r for r, x in self.until.items() if x >= self.t}
        if not roots:
            return np.asarray(u, float), 1.0, None
        obs_b = [b for b in range(1, m.nbody) if m.body_rootid[b] in roots]
        held = [b for b in range(m.nbody) if self.rec.obj_root(b) in self.rec._held()]
        Q = self._w(obs_b)
        if not len(Q):
            return np.asarray(u, float), 1.0, None
        r = float(cKDTree(Q).query(self._w(self.robot_b + held))[0].min())
        s = 1.0 if r >= R_FAR else max(S_MIN, S_MIN + (1 - S_MIN) * (r - R_NEAR) / (R_FAR - R_NEAR)) if r > R_NEAR else S_MIN
        a = np.asarray(u, float).copy()
        a[:6] *= s
        if s < 1.0:
            self.slowed += 1
        return a, s, r
