"""PREREG (76) stage 0 PROBE (not counted): after the scripted door opening, put the hand at a fixed 'look' pose in front of
the opened microwave (hand pointing into it, R_fwd, at --dist m in front of the heating-region site, --dz up) and record
mug pixels in the wrist / front cameras (element segmentation), then return_arm. States from main/init_states_hidden/<npz>.
  python main/look76.py --npz try76a --dist 0.25 --dz 0.0 --tag l0
"""
import argparse, json, pathlib, sys
import numpy as np, cv2
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import probe76 as P, states76 as S
import run_abl70 as R
import gen69_g3_check as g3


def look(ep, mw, dist, dz, phase="look"):
    d = ep.d
    site = d.site(f"{mw}_heating_region").xpos.copy()
    ap_ = ep.R_fwd[:, 2]
    tgt = site - dist * ap_ + np.array([0, 0, dz])
    top = site[2] + 0.25
    ep.goto2(np.r_[ep.eef()[:2], max(ep.eef()[2], top)], g3.G_OPEN, phase + ":up", ep.R_fwd, n=80, tol=0.02, rot_tol=0.1)
    ok = ep.goto2(tgt, g3.G_OPEN, phase + ":go", ep.R_fwd, n=150, tol=0.01, rot_tol=0.05)
    ep.hold(g3.G_OPEN, 5, phase + ":still")
    return ok, float(np.linalg.norm(tgt - ep.eef()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--npz", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--dist", type=float, default=0.25); ap.add_argument("--dz", type=float, default=0.0); ap.add_argument("--dz-upper", type=float, default=None); ap.add_argument("--dz-lower", type=float, default=None); ap.add_argument("--dist-lower", type=float, default=None)
    ap.add_argument("--idx", default="0-3")
    a = ap.parse_args()
    Z = np.load(HERE / "main" / "init_states_hidden" / f"{a.npz}.npz")
    out = HERE / "main" / "runs" / f"look76_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    env = P.make_env(256); env.seed(7)
    lo, hi = map(int, a.idx.split("-"))
    for i in range(lo, hi + 1):
        env.reset(); obs = env.set_init_state(Z["states"][i])
        for _ in range(R.WAIT):
            obs, *_ = env.step(R.DUMMY)
        vw = cv2.VideoWriter(str(out / f"{i}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (448, 224))
        res = dict(i=i, empty=str(Z["empty"][i]), drawer=str(Z["drawer"][i]), views=[])
        for which in ("upper", "lower"):
            ep = P.make_ep(env, obs, vw, P.MWS[which])
            ep.open_mw(bar_dy=P.BAR_DY[which]); ret0 = ep.return_arm()
            dz = {"upper": a.dz_upper, "lower": a.dz_lower}[which]; dz = a.dz if dz is None else dz
            dist = a.dist_lower if (which == "lower" and a.dist_lower is not None) else a.dist
            ok, err = look(ep, P.MWS[which], dist, dz)
            o = ep.obs; m = ep.m
            v = dict(mw=which, occupied=which != res["empty"], door_deg=ep.door_deg(), look_reached=bool(ok), look_err_mm=round(err * 1000, 1),
                     mug_px=[S.pix(o, m, c, S.MUG) for c in P.CAMS], pudding_px=[S.pix(o, m, c, P.OBJ) for c in P.CAMS])
            for c in P.CAMS:
                cv2.imwrite(str(out / f"{i}_{which}_{c}.png"), cv2.cvtColor(o[f"{c}_image"][::-1, ::-1], cv2.COLOR_RGB2BGR))
            v["ret"] = ep.return_arm(); obs = ep.obs
            res["views"].append(v)
        vw.release()
        json.dump(res, open(out / f"{i}.json", "w"), indent=1, default=str)
        print(json.dumps(res, default=str), flush=True)


if __name__ == "__main__":
    main()
