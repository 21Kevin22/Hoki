"""Unit tests for main/cbf_gated.py (no simulator: the cloud is replaced by fixed points)."""
import numpy as np
import cbf_gated as G
from cbf_depth import correct, POINT_R


class FakeTap:
    def __init__(self, chunk):
        self.chunk, self.i = np.asarray(chunk, float), 0
    def remaining(self):
        return self.chunk[self.i:]
    def advance(self):
        self.i += 1


def make(pts, tap, escape=False):
    f = G.GatedDepthCBF.__new__(G.GatedDepthCBF)
    f.sim = f.cam2world = None; f.exclude = set(); f.stride = 7; f.table_z = [None]
    f.margin, f.gain = 0.04, 2.0; f.last_replan = False
    f.n_checked = f.n_corrected = 0; f.npts, f.corr_norm = [], []
    f.tap, f.escape = tap, escape
    f.esc_left = f.cool = 0; f.n_esc = f.n_hit = f.n_esc_steps = f.n_mismatch = 0
    f.hist_c, f.hist_e, f.esc_log, f.t = [], [], [], 0
    G.cloud = lambda *a, **k: np.asarray(pts, float)
    return f


def obs(eef):
    return {"robot0_eef_pos": np.asarray(eef, float), G.DEPTH_KEY: None, G.SEG_KEY: None}


def test_predict_path():
    p = G.predict_path([0, 0, 0], [[1, 1, 1, 0, 0, 0, 0], [1, 0, -1, 0, 0, 0, 0]])
    assert np.allclose(p[0], G.PATH_SCALE) and np.allclose(p[1], G.PATH_SCALE * [2, 1, 0])


def test_clearance():
    assert G.path_clearance(np.zeros((1, 3)), np.zeros((0, 3))) == float("inf")
    assert np.isclose(G.path_clearance([[0, 0, 0], [0.1, 0, 0]], [[0.12, 0, 0]]), 0.02 - POINT_R)


def test_no_hit_passes_through():
    u = np.array([1, 0, 0, 0.1, 0, 0, -1.0])
    f = make([[0, 0.5, 0]], FakeTap([u] * 10))           # far point: CBF would not act, gate off
    a, info = f.act(obs([0, 0, 0]), u)
    assert np.allclose(a, u) and not info["gate"] and not info["corrected"]


def test_near_but_no_hit_is_not_corrected():
    # point 3.5 cm beside the path, ahead of the CBF's 1-step look (0.05 m/unit, 4 cm margin): plain CBF corrects,
    # the gate (path within 1 cm of the point) does not
    u = np.array([1, 0, 0, 0, 0, 0, -1.0])
    pts = [[0.06, 0.035, 0]]
    a_cbf, c_cbf, _ = correct(u, [0, 0, 0], np.asarray(pts, float))
    f = make(pts, FakeTap([u] * 10))
    a, info = f.act(obs([0, 0, 0]), u)
    assert c_cbf and not info["gate"] and np.allclose(a, u)


def test_hit_equals_cbf():
    u = np.array([1, 0, 0, 0, 0, 0, -1.0])
    pts = [[0.05, 0, 0]]                                  # on the predicted path within 10 steps
    a_cbf, c_cbf, _ = correct(u, [0, 0, 0], np.asarray(pts, float))
    f = make(pts, FakeTap([u] * 10))
    a, info = f.act(obs([0, 0, 0]), u)
    assert info["gate"] and np.allclose(a, a_cbf) and info["corrected"] == c_cbf


def test_mismatch_falls_back_to_u():
    u = np.array([1, 0, 0, 0, 0, 0, -1.0])
    f = make([[0, 0.5, 0]], FakeTap([np.zeros(7)] * 10))
    f.act(obs([0, 0, 0]), u)
    assert f.n_mismatch == 1


def test_escape():
    u = np.array([1, 0, 0, 0.2, 0, 0, 0.7])
    pts = [[0.08, 0, 0]]                                  # blocked straight ahead: always hit + corrected
    f = make(pts, FakeTap([u] * 1000), escape=True)
    outs = [f.act(obs([0, 0, 0]), u) for _ in range(G.WIN)]
    assert all(i["corrected"] for _, i in outs) and f.n_esc == 1 and f.esc_left == G.ESC_STEPS
    esc = [f.act(obs([0, 0, 0]), u) for _ in range(G.ESC_STEPS)]
    assert all(i["escape"] for _, i in esc)
    assert esc[0][0][6] == 0.7 and np.allclose(esc[0][0][3:6], 0)
    assert f.last_replan and f.cool == G.COOLDOWN
    a, i = f.act(obs([0, 0, 0]), u)
    assert not f.last_replan and not i["escape"] and f.cool == G.COOLDOWN - 1


def test_no_escape_when_moving():
    u = np.array([1, 0, 0, 0, 0, 0, -1.0])
    f = make([[0.08, 0, 0]], FakeTap([u] * 1000), escape=True)
    for k in range(G.WIN + 5):
        f.act(obs([0, 0.01 * k, 0]), u)                  # hand keeps moving 1 cm/step
    assert f.n_esc == 0


def test_cbfg_never_escapes():
    u = np.array([1, 0, 0, 0, 0, 0, -1.0])
    f = make([[0.08, 0, 0]], FakeTap([u] * 1000), escape=False)
    for _ in range(G.WIN + 5):
        f.act(obs([0, 0, 0]), u)
    assert f.n_esc == 0


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("PASS", k)
