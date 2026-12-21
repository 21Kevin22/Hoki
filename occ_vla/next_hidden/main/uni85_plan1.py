"""PREREG (85) stage 1: plan (1) for uni85.py (sim venv; the detector runs in det85_server.py). Frame = the post-wait front
256 raw[::-1] after G.reset, forced render (as g85_items.py 'neg'). Targets by targets85s1 (classes / labels of detector M)."""
import io, json, re, sys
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


TAKE_RE = re.compile(r"^take the (.+?) out(?: of the .+?)? and (?:put|place) it (?:on top of|on|in|into|inside) the (.+)$")


def parse85s2(instr=INSTR):
    """PREREG (85) suppl. 2: (73)'s parse_instruction; only if it returns no target and no destination, the take pattern."""
    Pi = R.parse_instruction(instr)
    if Pi["targets"] or Pi["destinations"]:
        return Pi
    m = TAKE_RE.match(instr.lower().strip().rstrip("."))
    return dict(targets=[R.head(m.group(1))], destinations=[R.head(m.group(2))]) if m else Pi


def detect(port, im, name, masks=False):
    b = io.BytesIO(); Image.fromarray(im).save(b, format="PNG")
    c = Client(("127.0.0.1", port), authkey=b"d85")
    try:
        c.send(dict(op="det", png=b.getvalue(), name=name, masks=masks)); D = c.recv()
    finally:
        c.close()
    assert "error" not in D, D
    return D


def r85_record(path, im, port, roles_dir, name, instr=INSTR):
    """PREREG (85) suppl. 2: roles as roles71.stage_roles, from detector M on the front frame im (raw[::-1], 256): parse85s2 ->
    to_class (M's labels) -> pick among detections with conf >= roles71.CONF; 'ok' only if every phrase of both roles has a mask."""
    from roles59_io import load_record, save_record
    Pi = parse85s2(instr)
    P = json.load(open(roles_dir / "phrase2class.json"))
    R.LABELS.clear(); R.LABELS.update(json.load(open(roles_dir / "class_labels.json")))
    D = detect(port, im, name, masks=True)
    keep = [k for k in range(len(D["cls"])) if D["conf"][k] >= R.CONF]
    Dk = dict(cls=[D["cls"][k] for k in keep], conf=np.array([D["conf"][k] for k in keep]), xyxy=np.array([D["xyxy"][k] for k in keep]))
    Mk = [np.unpackbits(D["masks"][k])[:R.SIDE * R.SIDE].reshape(R.SIDE, R.SIDE).astype(bool) for k in keep]
    out, chosen = {}, {}
    for role in ("targets", "destinations"):
        out[role], chosen[role] = [], []
        for ph in Pi[role]:
            ent = dict(phrase=ph, cls=R.to_class(ph, P["classes"]), side=None, rel=None)
            j = R.pick(Dk, ent) if ent["cls"] else None
            chosen[role].append(dict(phrase=ph, cls=ent["cls"], conf=None if j is None else round(float(Dk["conf"][j]), 4),
                                     px=None if j is None else int(Mk[j].sum())))
            if j is not None and Mk[j].any():
                out[role].append(Mk[j])
    status = "ok" if all(len(out[k]) == len(Pi[k]) and len(Pi[k]) for k in out) else "empty_roles"
    save_record(str(path), status, (R.SIDE, R.SIDE), targets=out["targets"], dests=out["destinations"], obstacles_from_depth=True,
                built_from=f"uni85 r85_record (PREREG (85) suppl. 2) {name}")
    return load_record(str(path)), dict(parse=Pi, chosen=chosen, status=status, weights_md5=D["weights_md5"])


def build_safety(env, rec_path, port, roles_dir, name, when):
    """The R73 safety layer from the current front view; the record by r85_record on the same frame (view.rgb)."""
    import r59_runtime as R59
    import cqbgr as CR
    o = env.env._get_observations(force_update=True)
    rm, rd = R59.robot_only_model(env)
    v = R59.make_view(env, o, rm, rd)
    rec, info = r85_record(rec_path, v.rgb, port, roles_dir, name)
    r59 = CR.CQBGR(v, rec, "RGT", R73_PARAMS, INSTR)
    s = r59.summary()
    info.update(when=when, off=s.get("off"), n_boxes=s.get("n_boxes"), view_md5=[R59.md5(v.rgb), R59.md5(v.depth_m)])
    return dict(r59=r59, rm=rm, rd=rd, env=env, lam=R73_PARAMS["lam"], guided=[], builds=[info])


def view(S, ep):
    import r59_runtime as R59
    return R59.make_view(S["env"], ep.obs, S["rm"], S["rd"])


def safety_summary(S):
    s = S["r59"].summary()
    keep = ("off", "roles_status", "n_boxes", "no_box", "drop", "filter", "boxes")
    return dict({k: s.get(k) for k in keep}, n_guided=len(S["guided"]), guided=S["guided"][:40], builds=S["builds"],
                n_cue_steps=sum(1 for _, c in s.get("cue_step", []) if c), n_filtered=S.get("n_filtered", 0),
                n_steps_on=S.get("n_steps_on", 0))


class Contact85:
    """PREREG (85) suppl. 3 D2: every free-joint body except the target (chocolate_pudding*); base = the pose at construction
    (after G.reset); per body the max L1 displacement and the first step / phase / policy-or-script where it exceeded 1 mm."""
    THR = 0.001

    def __init__(self, env, target_prefix="chocolate_pudding"):
        m = env.sim.model._model
        self.d = env.sim.data._data
        self.bodies = {}
        for j in range(m.njnt):
            if m.jnt_type[j] == 0:                              # mjJNT_FREE
                b = int(m.jnt_bodyid[j]); nm = m.body(b).name
                if not nm.startswith(target_prefix):
                    self.bodies[nm] = b
        self.base = {nm: self.d.xpos[b].copy() for nm, b in self.bodies.items()}
        self.mx = {nm: 0.0 for nm in self.bodies}
        self.first = {nm: None for nm in self.bodies}
        self.mx_policy = {nm: 0.0 for nm in self.bodies}

    def update(self, k, phase, policy):
        for nm, b in self.bodies.items():
            v = float(np.abs(self.d.xpos[b] - self.base[nm]).sum())
            inc = v - self.mx[nm]
            if inc > 0:
                self.mx[nm] = v
                if policy:
                    self.mx_policy[nm] += inc               # growth of the max that happened on policy steps
            if self.first[nm] is None and v > self.THR:
                self.first[nm] = dict(k=int(k), phase=str(phase), policy=bool(policy))

    def summary(self):
        hit = {nm: f for nm, f in self.first.items() if f is not None}
        return dict(bodies=sorted(self.bodies), max_l1_m={k: round(v, 5) for k, v in self.mx.items()},
                    max_l1_policy_m={k: round(v, 5) for k, v in self.mx_policy.items()}, first=hit,
                    collide=bool(hit), collide_policy=any(f["policy"] for f in hit.values()))
