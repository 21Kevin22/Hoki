"""Unit tests for main/active_look.py (no simulator: clouds, true positions and contacts are replaced)."""
import numpy as np
import active_look as A

SEG, WSEG, DEP = A.SEG_KEY, A.WRIST_SEG_KEY, A.DEPTH_KEY


def make(oracle=False, targets=None, clouds=None, true=None):
    f = A.ActiveLook.__new__(A.ActiveLook)
    f.oracle, f.stride = oracle, 7
    f.cam_xy = np.array([0.0, 0.0])
    f.targets = targets if targets is not None else {"pot_1": 5}
    f.occ_ids = {9: ["box_1_main"]}
    f.last_replan, f.guard = False, A._Guard()
    f.t, f.run, f.cool, f.grip, f.look, f.looks = 0, {}, 0, -1.0, None, []
    f.n_look_steps = f.n_look_contact = 0
    f.touched, f.occ_dropped = set(), {}
    f._touch_now = set()
    f.occluder_clouds = lambda obs: clouds if clouds is not None else {}
    f.true_pos = lambda name: None if true is None else np.asarray(true, float)
    f._scan = lambda: (False, set(f._touch_now))
    return f


def box_cloud(cx=1.0, cy=0.0, half=0.1, top=0.3):
    g = np.linspace(-half, half, 5)
    return np.array([[cx + x, cy + y, top] for x in g for y in g])


def obs(eef, agent_px=0, wrist_px=0, oid=5):
    a = np.zeros((16, 16, 1), int); w = np.zeros((16, 16, 1), int)
    a.reshape(-1)[:agent_px] = oid; w.reshape(-1)[:wrist_px] = oid
    return {"robot0_eef_pos": np.asarray(eef, float), SEG: a, WSEG: w, DEP: None}


U = np.array([0.3, -0.2, 0.1, 0.0, 0.0, 0.0, 1.0])


def step_until_look(f, eef):
    for k in range(A.TRIG - 1):
        a, info = f.act(obs(eef), U)
        assert not info["look"] and np.allclose(a, U), k
    a, info = f.act(obs(eef), U)
    assert info["look"]
    return a


def test_instance_id_longest_owner():
    inst = ["box_1", "box_1_lid", "pot_1"]
    assert A.instance_id(inst, "box_1_lid_main") == 2
    assert A.instance_id(inst, "box_1_main") == 1
    assert A.instance_id(inst, "cup_1") is None


def test_visible_and_unseen_counter():
    seg = np.array([[5, 5, 0], [3, 5, 0]])
    assert A.visible_px(seg, {5}) == 3 and A.visible_px(seg, set()) == 0
    r = A.unseen_update({"a": 3, "b": 7}, {"a": 0, "b": 25}, {"a": 0, "b": 0})
    assert r == {"a": 4, "b": 0}
    assert A.unseen_update({"a": 3}, {"a": 0}, {"a": 20}) == {"a": 0}       # wrist alone counts as seen


def test_edge_points():
    far, left, right = A.edge_points(box_cloud(), [0.0, 0.0])
    assert np.allclose(far, [1.1, 0.0]) and np.allclose(left, [1.0, 0.1]) and np.allclose(right, [1.0, -0.1])


def test_move_action():
    a = A.move_action([0, 0, 0], [1.0, -0.001, 0.5], 1.0)
    assert np.allclose(a[:3], [1.0, -0.001 / A.PATH_SCALE[1], 1.0]) and a[6] == 1.0 and not a[3:6].any()
    b = A.move_action([0, 0, 0], [1.0, 1.0, 0.5], -1.0, lift_only=True)
    assert np.allclose(b[:3], [0, 0, 1.0])
    c = A.move_action([0, 0, 0.6], [1.0, 1.0, 0.5], -1.0, lift_only=True)
    assert np.allclose(c[:3], 0.0)                       # lift never goes down


def test_no_trigger_while_seen_or_without_id():
    f = make()
    for _ in range(3 * A.TRIG):
        a, info = f.act(obs([0, 0, 0.2], agent_px=A.VIS_PX), U)
        assert not info["look"]
    g = make(targets={"pot_1": None})
    for _ in range(3 * A.TRIG):
        a, info = g.act(obs([0, 0, 0.2]), U)
        assert not info["look"]
    assert g.looks == []


def test_looks_search_sequence_found_at_second_point():
    f = make(clouds={9: box_cloud()})
    eef = np.array([0.5, 0.0, 0.2])
    a = step_until_look(f, eef)
    rec = f.looks[0]
    assert rec["occ"] == "box_1_main" and len(rec["goals"]) == 3
    assert np.isclose(rec["goals"][0][2], 0.3 + A.RISE)
    assert a[2] > 0 and a[0] == 0 and a[1] == 0 and a[6] == U[6]      # lift first, gripper kept
    # finish lift: put the hand at the goal height
    eef = np.array([0.5, 0.0, 0.3 + A.RISE])
    f.act(obs(eef), U)
    # move to the far edge, hold without seeing -> next point
    g0 = np.array(rec["goals"][0]); f.act(obs(g0), U)
    for _ in range(A.HOLD):
        a, info = f.act(obs(g0), U)
    assert not f.last_replan and f.look["k"] == 1
    # second point: seen at the end of the hold -> look ends, re-plan asked
    g1 = np.array(rec["goals"][1]); f.act(obs(g1), U)
    for _ in range(A.HOLD - 1):
        f.act(obs(g1), U); assert not f.last_replan
    f.act(obs(g1, wrist_px=A.VIS_PX), U)
    assert f.last_replan and f.look is None and rec["found_at"] == 1 and f.cool == A.COOLDOWN
    a, info = f.act(obs(g1), U)                         # next step: policy again, no re-plan flag
    assert not f.last_replan and np.allclose(a, U)


def test_looks_not_found_after_three_points_and_cooldown():
    f = make(clouds={9: box_cloud()})
    eef = np.array([0.5, 0.0, 0.3 + A.RISE])
    step_until_look(f, eef)
    rec = f.looks[0]
    for k in range(3):
        g = np.array(rec["goals"][k]); f.act(obs(g), U)  # move -> at the point -> hold
        for _ in range(A.HOLD):
            f.act(obs(g), U)
    assert f.look is None and rec["found_at"] is None and f.last_replan
    for _ in range(A.COOLDOWN):
        a, info = f.act(obs(eef), U); assert not info["look"]
    assert len(f.looks) == 1


def test_move_budget():
    f = make(clouds={9: box_cloud()})
    eef = np.array([0.5, 0.0, 0.3 + A.RISE])
    step_until_look(f, eef)
    f.act(obs(eef), U)
    for _ in range(A.MOVE_MAX - 1):                      # never reaches the goal
        f.act(obs(eef), U)
    assert f.look["phase"] == "hold"


def test_max_looks_and_no_cloud():
    f = make(clouds={})
    for _ in range(A.MAX_LOOKS * (A.TRIG + A.COOLDOWN + 5)):
        f.act(obs([0, 0, 0.2]), U)
    assert len(f.looks) == A.MAX_LOOKS and all(not r["goals"] and r["no_occ_points"] for r in f.looks)
    assert f.summary()["no_goal"] == A.MAX_LOOKS


def test_oracle_goal_above_true_position():
    f = make(oracle=True, clouds={9: box_cloud(top=0.3)}, true=[1.05, 0.02, 0.25])
    step_until_look(f, np.array([0.5, 0.0, 0.2]))
    rec = f.looks[0]
    assert len(rec["goals"]) == 1 and np.allclose(rec["goals"][0], [1.05, 0.02, 0.3 + A.RISE])
    g = make(oracle=True, clouds={}, true=[1.0, 0.0, 0.4])
    step_until_look(g, np.array([0.5, 0.0, 0.2]))
    assert np.allclose(g.looks[0]["goals"][0], [1.0, 0.0, 0.4 + A.RISE])


def test_oracle_ends_after_one_point_even_unseen():
    f = make(oracle=True, clouds={9: box_cloud()}, true=[1.0, 0.0, 0.25])
    step_until_look(f, np.array([1.0, 0.0, 0.3 + A.RISE]))     # already at the goal: straight to hold
    g = np.array(f.looks[0]["goals"][0])
    for _ in range(A.HOLD):
        f.act(obs(g), U)
    assert f.look is None and f.last_replan and f.looks[0]["found_at"] is None


def test_touched_object_stops_counting():
    f = make()
    for _ in range(A.TRIG - 5):
        f.act(obs([0, 0, 0.2]), U)
    f._touch_now = {"pot_1"}; f.act(obs([0, 0, 0.2]), U); f._touch_now = set()
    for _ in range(3 * A.TRIG):
        a, info = f.act(obs([0, 0, 0.2]), U)
        assert not info["look"]
    assert f.looks == [] and f.touched == {"pot_1"}


def test_split_ids_drops_target_ids():
    kept, dropped = A.split_ids({"pot_1": 5, "x": None}, {5: ["pot_1_lid"], 9: ["box_1_main"]})
    assert kept == {9: ["box_1_main"]} and dropped == {5: ["pot_1_lid"]}


def test_one_budget_per_point_lift_plus_move():
    f = make(clouds={9: box_cloud()})
    eef = np.array([0.5, 0.0, 0.2])                      # never rises (fake): lift uses the whole budget
    step_until_look(f, eef)
    for _ in range(A.MOVE_MAX - 1):
        f.act(obs(eef), U)
    assert f.look["phase"] == "hold"


def test_touch_target_during_look_ends_look_without_error():
    for phase_steps in (1, A.MOVE_MAX - 1):              # touched during the lift, or during the hold
        f = make(clouds={9: box_cloud()})
        eef = np.array([0.5, 0.0, 0.2])                  # never rises (fake)
        step_until_look(f, eef)
        for _ in range(phase_steps):
            f.act(obs(eef), U)
        f._touch_now = {"pot_1"}
        a, info = f.act(obs(eef), U)
        f._touch_now = set()
        assert f.look is None and f.last_replan and info["look"]
        assert np.allclose(a[:6], 0)
        rec = f.looks[0]
        assert rec["ended_by_touch"] and "steps" in rec and rec["found_at"] is None
        for _ in range(A.HOLD + A.COOLDOWN + 2 * A.TRIG):  # no KeyError, and the touched object never triggers again
            a, info = f.act(obs(eef), U)
            assert not info["look"]
        s = f.summary()
        assert s["looks"] == 1 and s["replans"] == 1 and s["ended_by_touch"] == 1
