"""PREREG (76) draft, stage 0 gates 6 and 7: calibration images for Qwen (2 images: front agentview, then wrist), captured with
the same scripted motions and arm poses as the main flow (main/flow76.py), on NEW calibration states (states76.py,
obj: --base 951000, dest: --base 951500). No policy, no Qwen here.
  --kind obj : open BOTH drawers in turn (order alternates with the state index): open -> back_off -> return_arm -> capture
               (object check pose = episode-start joints) -> push shut -> return_arm.  One image pair per drawer.
  --kind dest: right drawer -> grasp -> set on the table -> push shut (as flow76), then BOTH microwaves in turn (order
               alternates): open -> return_arm -> look pose (l3) -> capture -> return_arm -> push the door shut -> return_arm.
Images: the 224x224 views pi0.5 gets (flip both axes, resize_with_pad 224), PNG. Label from element segmentation of the raw
256 frames: >= 20 px in EITHER camera = 1, 0 px in both = 0, otherwise None (counted, not scored).
  python main/cal76_capture.py --npz cal76_obj --kind obj --idx 0-14 --out q76cal_obj
"""
import argparse, json, pathlib, sys, time
import numpy as np, cv2
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import probe76 as P, states76 as S, look76 as LK, place76 as PL, flow76 as F
import run_abl70 as R
from openpi_client import image_tools


def view(o, cam):
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(o[f"{cam}_image"][::-1, ::-1]), 224, 224))


def capture(ep, outdir, stem, name, rec):
    o, m = ep.obs, ep.m
    px = [S.pix(o, m, c, name) for c in P.CAMS]
    files = []
    for c in P.CAMS:
        f = f"{stem}_{'front' if c == 'agentview' else 'wrist'}.png"
        cv2.imwrite(str(outdir / "png" / f), cv2.cvtColor(view(o, c), cv2.COLOR_RGB2BGR)); files.append(f)
    lab = 1 if max(px) >= 20 else (0 if max(px) == 0 else None)
    rec.update(files=files, px_front=px[0], px_wrist=px[1], label=lab)
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--npz", required=True); ap.add_argument("--kind", required=True, choices=["obj", "dest"])
    ap.add_argument("--idx", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Z = np.load(HERE / "main" / "init_states_hidden" / f"{a.npz}.npz")
    outdir = HERE / "results" / a.out; (outdir / "png").mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.idx.split("-"))
    labf = outdir / f"labels_{lo}-{hi}.jsonl"; assert not labf.exists(), "never overwritten"
    env = P.make_env(256); env.seed(7)
    with open(labf, "w") as fo:
        for i in range(lo, hi + 1):
            t0 = time.time(); seed = int(Z["seeds"][i])
            env.reset(); obs = env.set_init_state(Z["states"][i])
            for _ in range(R.WAIT):
                obs, *_ = env.step(R.DUMMY)
            empty, lvl = str(Z["empty"][i]), str(Z["drawer"][i]); occ = S.OTHER[empty]
            vw = cv2.VideoWriter(str(outdir / f"{i}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (448, 224))
            ep = P.make_ep(env, obs, vw, P.MWS[empty]); _step = ep.step
            def step_nodone(act, phase, **kw):
                r_ = _step(act, phase, **kw); ep.done = False; return r_
            ep.step = step_nodone
            base = dict(i=i, seed=seed, drawer=lvl, empty=empty)
            try:
                if a.kind == "obj":
                    order = ["top", "middle"] if i % 2 == 0 else ["middle", "top"]
                    for k, dl in enumerate(order):
                        ep._open_script(dl, f"open_{dl}"); q_ = ep.q(dl); ep.back_off(dl); ep.return_arm()
                        rec = capture(ep, outdir, f"s{seed}_open{dl}", P.OBJ, dict(base, opened=dl, pos=k + 1, q=round(q_, 4)))
                        fo.write(json.dumps(rec) + "\n"); fo.flush()
                        PL.close_drawer(ep, dl); ep.return_arm()
                else:
                    ep._open_script(lvl, f"open_{lvl}"); ep.back_off(lvl); ep.return_arm()
                    Rg, ok = PL.grasp_from_drawer(ep, lvl)
                    if ok:
                        PL.stage_on_table(ep, Rg, (0.10, 0.05)); ep.return_arm()
                    PL.close_drawer(ep, lvl); ep.return_arm()
                    order = [occ, empty] if i % 2 == 0 else [empty, occ]
                    for k, w in enumerate(order):
                        mw = F.bind_mw(ep, w)
                        ep.open_mw(bar_dy=P.BAR_DY[w], clear_back=(w == "upper"), widen_deg=(115.0 if w == "upper" else 90.0)); ep.return_arm()
                        door = ep.door_deg(); ok_look, err = LK.look(ep, mw, *F.LOOK[w])
                        rec = capture(ep, outdir, f"s{seed}_mw{w}", S.MUG, dict(base, opened=w, pos=k + 1, occupied=w == occ,
                                      door_deg=door, look_ok=bool(ok_look), look_err_mm=round(err * 1000, 1), staged=bool(ok),
                                      pud_px=[S.pix(ep.obs, ep.m, c, P.OBJ) for c in P.CAMS]))
                        fo.write(json.dumps(rec) + "\n"); fo.flush()
                        ep.return_arm(); ep.close_mw_push(); ep.return_arm()
            except R.Budget:
                fo.write(json.dumps(dict(base, error="budget")) + "\n")
            vw.release()
            print(i, seed, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
