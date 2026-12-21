"""PREREG (85) suppl. 4 §3: log plan (1) ("are the targets visible?") at the first frame after the wait, inside
run_closed_loop.run_episode, WITHOUT changing the episode.

Frame = what the gates scored (render_vis83 --det-out / uni85_plan1.plan1): the front camera, 256, from the current sim
state, flipped rows only ([::-1]). It is rendered with sim.render (the same call robosuite's camera_rgb sensor makes) instead
of env._get_observations(force_update=True), because a forced update also resets the observables' sampling flags and could
change the next step's observation the policy gets. Rendering does not change the physics state.
Score = uni85_plan1.plan1's rule for any instruction: targets by targets85s1.targets_s1 from phrase2class.json, visible iff
every target with alternatives has a detection of one of them with conf >= 0.25 (detector M via det85_server.py).

Enabled only when PLAN1_PORT is set (also PLAN1_ROLES = dir with phrase2class.json and class_labels.json);
otherwise run_episode is unchanged."""
import hashlib, io, json, os, pathlib
from multiprocessing.connection import Client

import numpy as np
from PIL import Image

CONF = 0.25


def front_frame(env, side=256):
    import robosuite.macros as macros
    conv = {"opengl": 1, "opencv": -1}[macros.IMAGE_CONVENTION]
    img = env.sim.render(camera_name="agentview", width=side, height=side, depth=False)
    return np.ascontiguousarray(np.asarray(img)[::conv][::-1])


def score(im, instr, port, roles_dir, name):
    import roles71 as R
    import targets85s1 as T
    b = io.BytesIO(); Image.fromarray(im).save(b, format="PNG")
    c = Client(("127.0.0.1", port), authkey=b"d85")
    try:
        c.send(dict(op="det", png=b.getvalue(), name=name)); D = c.recv()
    finally:
        c.close()
    assert "error" not in D, D
    rd = pathlib.Path(roles_dir)
    P = json.load(open(rd / "phrase2class.json"))
    R.LABELS.clear(); R.LABELS.update(json.load(open(rd / "class_labels.json")))
    tg = T.targets_s1(P["map"][instr], instr, P["classes"])
    sc = [max([p for k, p in zip(D["cls"], D["conf"]) if k in e["alts"]], default=0.0) for e in tg if e["alts"]]
    s = min(sc) if sc else 1.0
    return dict(visible=bool(s >= CONF), score=round(float(s), 4), targets=tg,
                det=dict(cls=D["cls"], conf=[round(x, 4) for x in D["conf"]]), weights_md5=D["weights_md5"],
                frame_md5=hashlib.md5(im.tobytes()).hexdigest(),
                roles_md5=hashlib.md5(open(rd / "phrase2class.json", "rb").read()).hexdigest())


def log(env, instr, out_stem):
    """Called once at t == NUM_WAIT. Returns the record (stored as res['plan1']) or None when disabled."""
    port = os.environ.get("PLAN1_PORT")
    if not port:
        return None
    im = front_frame(env)
    if os.environ.get("PLAN1_SAVE_FRAME") == "1":
        Image.fromarray(im).save(f"{out_stem}_plan1.png")
    return score(im, instr, int(port), os.environ["PLAN1_ROLES"], os.path.basename(out_stem))
