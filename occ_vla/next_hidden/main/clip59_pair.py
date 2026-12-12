# slide clip: C0 (left) vs RGT (right) for one state, upright; RGT panel shows the 3D boxes, cued ones thick orange,
# teal border while the action is corrected (u != a); C0 panel gets a dark border from the SafeLIBERO collision step (first_t).
import sys, json, numpy as np, imageio, cv2
name, R, C, out = sys.argv[1:5]
TEAL, ORANGE, DARK, GRAY = (52, 148, 186), (196, 106, 31), (55, 53, 69), (210, 214, 216)
def frames(p): return [f[:, ::-1].copy() for f in imageio.get_reader(p)]
fc, fr = frames(f"{C}/{name}.mp4"), frames(f"{R}/{name}.mp4")
jc, jr = json.load(open(f"{C}/{name}.json")), json.load(open(f"{R}/{name}.json"))
zc, zr = np.load(f"{C}/{name}.npz"), np.load(f"{R}/{name}.npz")
cal = np.load(f"{C}/{name}_c0log.npz"); K = cal["K"].copy(); T = cal["T"]
S = 2; K[:2] *= 224 / 256 * S; Ti = np.linalg.inv(T)
WAIT = 20
corr = np.abs(zr["u"] - zr["a"]).max(1) > 1e-4   # float noise ~1e-11..1e-6 is not a correction (result-verifier)
ft = jc["collision"]["safelibero"]["first_t"]; first_contact = int(ft) - WAIT if ft is not None else 10**9   # SafeLIBERO collision (obstacle moved > 1 mm)
r59 = jr["r59"]; boxes = r59["boxes"]
cue = {t: set(ix) for t, ix in r59["cue_step"]}
track = sorted((t, {n: np.array(o) for n, o in lst}) for t, lst in r59["track"])
E12 = [(0,1),(0,2),(0,4),(1,3),(1,5),(2,3),(2,6),(3,7),(4,5),(4,6),(5,7),(6,7)]
def proj(P):
    Q = (Ti @ np.c_[P, np.ones(len(P))].T)[:3]; uv = K @ Q; return (uv[:2] / uv[2]).T
def offsets(t):
    off = {}
    for tt, d in track:
        if tt <= t: off.update(d)
    return off
def draw_boxes(img, t):
    off = offsets(t); cued = cue.get(t, set())
    for i, b in enumerate(boxes):
        o = off.get(b["name"], np.zeros(3)); lo, hi = np.array(b["lo"]) + o, np.array(b["hi"]) + o
        P = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        uv = proj(P).astype(int)
        hot = i in cued
        col = ORANGE if hot else (TEAL if b["name"].startswith("obs") else DARK)
        for a, c in E12:
            cv2.line(img, tuple(uv[a]), tuple(uv[c]), col, 5 if hot else 2, cv2.LINE_AA)
def panel(f, border=None):
    img = cv2.resize(np.ascontiguousarray(f), (224 * S, 224 * S), interpolation=cv2.INTER_CUBIC)
    return img
n = max(len(fc), len(fr)); out_frames = []
for i in range(n):
    a = panel(fc[min(i, len(fc) - 1)]); b = panel(fr[min(i, len(fr) - 1)])
    if i < len(fr): draw_boxes(b, WAIT + i)
    for img, on, col in ((a, i >= first_contact, DARK), (b, i < len(corr) and corr[i], TEAL)):
        img = cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=col if on else GRAY)
        out_frames.append(img)
    a2, b2 = out_frames[-2], out_frames[-1]; out_frames = out_frames[:-2]
    canvas = np.full((a2.shape[0], a2.shape[1] * 2 + 24, 3), 252, np.uint8)
    canvas[:, :a2.shape[1]] = a2; canvas[:, a2.shape[1] + 24:] = b2
    for x0, done in ((0, i >= len(fc) - 1), (a2.shape[1] + 24, i >= len(fr) - 1)):
        cv2.putText(canvas, f"step {WAIT + min(i, (len(fc) if x0 == 0 else len(fr)) - 1)}" + ("  (end)" if done else ""),
                    (x0 + 22, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (252, 253, 253), 4, cv2.LINE_AA)
        cv2.putText(canvas, f"step {WAIT + min(i, (len(fc) if x0 == 0 else len(fr)) - 1)}" + ("  (end)" if done else ""),
                    (x0 + 22, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, DARK, 2, cv2.LINE_AA)
    out_frames.append(canvas)
imageio.mimwrite(out, out_frames, fps=10, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=8)
k = int(sys.argv[5]) if len(sys.argv) > 5 else min(first_contact, len(fr) - 1)
imageio.imwrite(out.replace(".mp4", "_still.png"), out_frames[k])
print(name, "frames", n, "C0 contact frame", first_contact, "RGT corrected frames", np.nonzero(corr)[0].tolist(), "still", k,
      "C0 success", jc["success"], "C0 1mm", jc["collision"]["safelibero_1mm"], "RGT success", jr["success"], "RGT 1mm", jr["collision"]["safelibero_1mm"])
