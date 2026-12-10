"""PREREG (60) draft (drafts/PREREG_60_gated_cbf_draft.md): CBFG = chapter-5 point-cloud CBF applied only when the
hand path predicted from pi0.5's own action chunk enters an obstacle point; CBFGD = CBFG + a deadlock escape.
Nothing in main/cbf_depth.py is changed: the cloud and `correct()` are reused as they are (same values as CBF).

Prediction (no simulator copy): at each executed step, the not-yet-executed actions of the current pi0.5 chunk
(the executed one first; pi05_libero returns 10, the loop executes 5) are integrated into a hand path with the
per-axis scale measured for (30b) CQBGD: p_k = eef + sum_{j<=k} a_xyz,j * PATH_SCALE. "Hit" = some p_k is within
POINT_R (0.01 m) of a cloud point, i.e. the CBF's own distance min||P - p|| - POINT_R is < 0 on the path.
Only then is `correct()` applied to the popped action (unchanged CBF rule, its own 1-step look and 0.04 m margin).

Escape (CBFGD only): if, over the last WIN steps, the CBF corrected >= MIN_CORR times and the hand moved
< MIN_MOVE m (start to end), the next ESC_STEPS actions get xyz = (0, 0, ESC_Z), rotation 0, gripper = pi0.5's;
the gate is still applied to them. At the end the filter asks for a re-plan (last_replan), so pi0.5 is queried again.
No new escape for COOLDOWN steps after one ends; at most MAX_ESC per episode.

The chunk is read through TapClient, a wrapper of the policy client that remembers the last returned chunk; the
filter advances its index once per executed step. run_closed_loop.py is not changed (it is in use by other runs)."""
import numpy as np
from cbf_depth import DepthCBF, cloud, correct, DEPTH_KEY, SEG_KEY, POINT_R

PATH_SCALE = np.array([0.0099, 0.0045, 0.0081])   # m per unit action per step, (30b) CQBGD hand path
WIN, MIN_CORR, MIN_MOVE = 20, 10, 0.03
ESC_STEPS, ESC_Z, COOLDOWN, MAX_ESC = 12, 1.0, 30, 5   # 12 x 1.0 x 0.0081 m ~ 10 cm up


def predict_path(eef, actions):
    """Hand positions after each of `actions` (N x >=3), integrated with PATH_SCALE."""
    A = np.asarray(actions, float).reshape(-1, np.asarray(actions).shape[-1])
    return np.asarray(eef, float)[None, :] + np.cumsum(A[:, :3] * PATH_SCALE, axis=0)


def path_clearance(path, pts, r=POINT_R):
    """min over the path of (distance to the nearest cloud point - r). +inf without points or path."""
    if not len(pts) or not len(path):
        return float("inf")
    P = np.asarray(pts, float)
    return float(min(np.min(np.linalg.norm(P - p[None, :], axis=1)) for p in np.asarray(path, float)) - r)


class TapClient:
    """Wraps a policy client; remembers the last chunk so the filter can see the not-yet-executed actions."""

    def __init__(self, client):
        self.client, self.chunk, self.i = client, None, 0

    def infer(self, el):
        resp = self.client.infer(el)
        self.chunk, self.i = np.asarray(resp["actions"], float), 0
        return resp

    def remaining(self):
        return None if self.chunk is None else self.chunk[self.i:]

    def advance(self):
        self.i += 1


class GatedDepthCBF(DepthCBF):
    def __init__(self, env, obs, target_names, tap, escape=False, stride=7):
        super().__init__(env, obs, target_names, stride=stride)
        self.tap, self.escape = tap, bool(escape)
        self.esc_left = self.cool = 0
        self.n_esc = self.n_hit = self.n_esc_steps = self.n_mismatch = 0
        self.hist_c, self.hist_e = [], []
        self.esc_log = []
        self.t = 0

    def _path_actions(self, u):
        rem = self.tap.remaining()
        self.tap.advance()
        if rem is None or not len(rem) or not np.allclose(rem[0], u, atol=1e-6):
            self.n_mismatch += rem is not None
            return np.asarray(u, float)[None, :]
        return rem

    def act(self, obs, u):
        self.last_replan = False
        u = np.asarray(u, float)
        eef = np.asarray(obs["robot0_eef_pos"], float)
        pts = cloud(obs[DEPTH_KEY], obs[SEG_KEY], self.sim, self.cam2world, self.exclude, self.stride, self.table_z)
        self.n_checked += 1; self.npts.append(len(pts))
        acts = self._path_actions(u)
        escaping = self.esc_left > 0
        if escaping:
            b = u.copy(); b[:3] = (0.0, 0.0, ESC_Z); b[3:6] = 0.0
            acts = np.repeat(b[None, :], self.esc_left, axis=0)
            self.n_esc_steps += 1
        else:
            b = u
        hit = path_clearance(predict_path(eef, acts), pts) < 0.0
        self.n_hit += hit
        if hit:
            a, c, h = correct(b, eef, pts, self.margin, self.gain)
        else:
            a, c, h = b.copy(), False, None
        if c:
            self.n_corrected += 1; self.corr_norm.append(float(np.linalg.norm(a[:3] - b[:3])))
        if escaping:
            self.esc_left -= 1
            if self.esc_left == 0:
                self.last_replan, self.cool = True, COOLDOWN
        elif self.cool > 0:
            self.cool -= 1
        self.hist_c.append(bool(c)); self.hist_e.append(eef)
        if (self.escape and not escaping and self.cool == 0 and self.n_esc < MAX_ESC and len(self.hist_c) >= WIN
                and sum(self.hist_c[-WIN:]) >= MIN_CORR and np.linalg.norm(eef - self.hist_e[-WIN]) < MIN_MOVE):
            self.esc_left = ESC_STEPS; self.n_esc += 1; self.esc_log.append(self.t)
        self.t += 1
        return a, {"corrected": bool(c), "h": h, "gate": bool(hit), "escape": escaping}

    def summary(self):
        s = super().summary()
        s.update(gate_hits=self.n_hit, escapes=self.n_esc, escape_steps=self.n_esc_steps, escape_at=self.esc_log,
                 chunk_mismatch=self.n_mismatch, escape_on=self.escape)
        return s
