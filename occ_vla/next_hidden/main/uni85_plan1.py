"""PREREG (85) stage 1: plan (1) for uni85.py (sim venv; the detector runs in det85_server.py). Frame = the post-wait front
256 raw[::-1] after G.reset, forced render (as g85_items.py 'neg'). Targets by targets85s1 (classes / labels of detector M)."""
import io, json, sys
from multiprocessing.connection import Client

import numpy as np
from PIL import Image

import roles71 as R
import targets85s1 as T

INSTR = "take the chocolate pudding out and put it on the plate"   # G78.bddl :language
CONF = 0.25


def plan1(env, port, roles_dir, png_path, name):
    o = env.env._get_observations(force_update=True)
    im = np.ascontiguousarray(o["agentview_image"][::-1])
    b = io.BytesIO(); Image.fromarray(im).save(b, format="PNG"); Image.fromarray(im).save(png_path)
    c = Client(("127.0.0.1", port), authkey=b"d85")
    try:
        c.send(dict(op="det", png=b.getvalue(), name=name)); D = c.recv()
    finally:
        c.close()
    assert "error" not in D, D
    P = json.load(open(roles_dir / "phrase2class.json"))
    R.LABELS.clear(); R.LABELS.update(json.load(open(roles_dir / "class_labels.json")))
    tg = T.targets_s1(P["map"][INSTR], INSTR, P["classes"])
    sc = [max([p for k, p in zip(D["cls"], D["conf"]) if k in e["alts"]], default=0.0) for e in tg if e["alts"]]
    s = min(sc) if sc else 1.0
    return dict(visible=bool(s >= CONF), score=round(float(s), 4), targets=tg, det=dict(cls=D["cls"], conf=[round(x, 4) for x in D["conf"]]),
                weights_md5=D["weights_md5"], frame_md5=__import__("hashlib").md5(im.tobytes()).hexdigest())
