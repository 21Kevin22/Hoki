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


# ---------------------------------------------------------------- UNIS: the R73 safety layer on the G78 scene
R73_PARAMS = {"rho": 0.8, "delta_m": 0.03, "spheres": "hand_held_arm", "lam": 0.1}   # = main/jobs73.txt (R73, CQBGRGT)


def make_env_depth(res=256):
    """probe76.make_env plus the front/wrist depth (needed by the R73 view). RGB rendering is unchanged."""
    import probe76 as P
    return P.Env76(bddl_file_name=P.BDDL, camera_heights=res, camera_widths=res, camera_names=P.CAMS,
                   camera_segmentations="element", camera_depths=True, horizon=10 ** 7)


def r73_record(path, instr=INSTR):
    """The (73) roles rule (roles71.stage_map + stage_roles, build_roles73.py): status 'ok' only if every target and destination
    phrase of parse_instruction(instr) got a detection mask. With no target or no destination phrase the status is 'empty_roles'
    whatever is detected, so no detection is needed then; any other case needs the detector and is refused here."""
    from roles59_io import load_record, save_record
    Pi = R.parse_instruction(instr)
    if Pi["targets"] and Pi["destinations"]:
        raise NotImplementedError("roles with phrases need the (73) detector masks; not built for this scene")
    save_record(str(path), "empty_roles", (256, 256), targets=[], dests=[], obstacles_from_depth=True,
                built_from="uni85 r73_record: parse_instruction gave targets=%d destinations=%d" % (len(Pi["targets"]), len(Pi["destinations"])))
    return load_record(str(path)), Pi


def build_safety(env, rec_path):
    import r59_runtime as R59
    import cqbgr as CR
    rec, Pi = r73_record(rec_path)
    o = env.env._get_observations(force_update=True)
    rm, rd = R59.robot_only_model(env)
    v = R59.make_view(env, o, rm, rd)
    r59 = CR.CQBGR(v, rec, "RGT", R73_PARAMS, INSTR)
    return dict(r59=r59, rm=rm, rd=rd, env=env, lam=R73_PARAMS["lam"], guided=[], parse=Pi,
                view_md5=[R59.md5(v.rgb), R59.md5(v.depth_m)])


def view(S, ep):
    import r59_runtime as R59
    return R59.make_view(S["env"], ep.obs, S["rm"], S["rd"])


def safety_summary(S):
    s = S["r59"].summary()
    keep = ("off", "roles_status", "n_boxes", "no_box", "drop", "filter", "boxes")
    return dict({k: s.get(k) for k in keep}, n_guided=len(S["guided"]), guided=S["guided"][:40], parse=S["parse"],
                view_md5=S["view_md5"], n_cue_steps=sum(1 for _, c in s.get("cue_step", []) if c))
