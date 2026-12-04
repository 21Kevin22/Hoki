#!/usr/bin/env python
"""(42) dev-only exploration (Kevin 2026-12-04: "まず 1 と 2 を開発用の場面だけで進めて良い"), not preregistered.
Point -> 3D variants for the microwave handle bar, compared on the DEV split only (never h9/test/fresh/eval):
  near5 : nearest depth in the 5x5 window (add. 9 item 1)
  ridge : snap to the handle bar's depth ridge in the clicked row (bar = thin vertical rod in front of the door): in the
          clicked row and +-R rows, find the column within +-C px whose depth is a local minimum with both sides >= DZ
          deeper (the rod stands out of the door); 3D = median of those ridge pixels' back-projections. Falls back to near5.
Uses only the depth image and camera matrices (no segmentation). Evaluation against the true bar (bar_world endpoints and
the expert's bar0) is for reporting only.
  python main/k42_lift.py eval   -> results/k42/dev_lift/eval.json (errors per source x method)
  python main/k42_lift.py jobs   -> results/k42/dev_lift/jobs_S.txt (scripted open-only runs) and jobs_H.txt"""
import argparse, json, os
import numpy as np

K = "results/k42"; R = 256
SRC = {"molmo": ("molmo", "v3"), "qwen3b": ("3b", "v4")}


def backproject(ex, row, col, z):
    p = np.linalg.inv(ex["world2pix"]) @ np.array([col * z, row * z, z, 1.0])
    return p[:3] / p[3]


def lift(pt, ex, method, RR=3, C=5, DZ=0.008):
    fc, fr = int(round(pt[0])), int(round(pt[1]))
    if not (0 <= fc < R and 0 <= fr < R):
        return None, None
    d = ex["depth_raw"][::-1]; row, col = fr, R - 1 - fc
    def near5(r, c):
        w = d[max(0, r - 2):r + 3, max(0, c - 2):c + 3]; i = np.unravel_index(np.argmin(w), w.shape)
        return max(0, r - 2) + i[0], max(0, c - 2) + i[1]
    if method == "near5":
        r, c = near5(row, col); return backproject(ex, row, col, float(d[r, c])).tolist(), None
    if method.startswith("front"):
        r0, r1, c0, c1 = max(0, row - RR), min(R, row + RR + 1), max(0, col - 8), min(R, col + 9)
        w = d[r0:r1, c0:c1]; zmin = float(w.min()); rr, cc = np.nonzero(w < zmin + 0.015)
        P = np.array([backproject(ex, r0 + a_, c0 + b_, float(w[a_, b_])) for a_, b_ in zip(rr, cc)])
        p = np.median(P, 0)
        back = float(method[5:]) / 100 if len(method) > 5 else 0.0      # e.g. front1.0 = push 1.0 cm along the ray
        cam = np.linalg.inv(ex["world2pix"]) @ np.array([0, 0, 0, 1.0]); cam = cam[:3] / cam[3] if abs(cam[3]) > 1e-9 else None
        if back and cam is not None:
            v = p - cam; p = p + back * v / np.linalg.norm(v)
        return p.tolist(), len(P)
    pts = []
    for r in range(max(0, row - RR), min(R, row + RR + 1)):
        best = None
        for c in range(max(4, col - C), min(R - 4, col + C + 1)):
            z = d[r, c]
            if z <= d[r, c - 1] and z <= d[r, c + 1] and d[r, c - 4] - z >= DZ and d[r, c + 4] - z >= DZ:
                if best is None or abs(c - col) < abs(best - col):
                    best = c
        if best is not None:
            pts.append(backproject(ex, r, best, float(d[r, best])))
    if len(pts) < 2:
        r, c = near5(row, col); return backproject(ex, row, col, float(d[r, c])).tolist(), "fallback"
    return np.median(np.array(pts), 0).tolist(), len(pts)


def items():
    out = []
    for lab in ["lower", "upper"]:
        n = len(np.load(f"{K}/states/dev/{lab}.npz")["states"])
        for k in range(n):
            stem = f"{K}/img/dev/closed/{lab}_{k:03d}_closed"
            if os.path.exists(stem + "_extras.npz"):
                out.append((lab, k, f"T1_{lab}_{lab}_{k:03d}_closed", stem))
    return out


def seg_dist(p, a, b):
    ab = b - a; t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1); return float(np.linalg.norm(p - (a + t * ab)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["eval", "jobs"]); a = ap.parse_args()
    G = f"{K}/dev_lift"; os.makedirs(G, exist_ok=True)
    vlm = {s: {r["id"]: r for r in json.load(open(f"{K}/vlm/dev/{m}_{v}.json"))["rows"]} for s, (m, v) in SRC.items()}
    METHODS = ["near5", "front", "front1.0"] if a.cmd == "eval" else ["near5", "front"]
    rows = []
    for lab, k, iid, stem in items():
        ex = np.load(stem + "_extras.npz")
        bt = np.array(json.load(open(f"{K}/grasp/dev/molmo/{lab}/state{k}.json"))["summary"]["phases"]["bar0_true"])
        rec = dict(id=iid, label=lab, state=k, world={}, err={}, perp={}, note={})
        for s in SRC:
            pt = vlm[s].get(iid, {}).get("point_256")
            for meth in METHODS:
                key = f"{s}_{meth}"
                w, note = lift(pt, ex, meth) if pt else (None, None)
                rec["world"][key] = w; rec["note"][key] = note
                if w is not None:
                    e = np.array(w) - bt
                    rec["perp"][key] = round(float(np.hypot(e[0], e[1])), 4); rec["err"][key] = e.round(4).tolist()
        rows.append(rec)
    if a.cmd == "eval":
        summ = {}
        for key in rows[0]["perp"]:
            v = np.array([r["perp"][key] for r in rows if key in r["perp"]])
            E = np.array([r["err"][key] for r in rows if key in r["err"]])
            summ[key] = dict(n=len(v), xy_median_cm=round(float(np.median(v)) * 100, 2), xy_within_1cm=int((v <= 0.01).sum()),
                             xy_within_2cm=int((v <= 0.02).sum()), med_abs_dx_dy_dz_cm=(np.median(np.abs(E), 0) * 100).round(2).tolist(),
                             med_dy_cm=round(float(np.median(E[:, 1])) * 100, 2))
        json.dump(dict(summary=summ, rows=rows), open(f"{G}/eval.json", "w"), indent=1)
        print(json.dumps(summ, indent=1)); return
    jS = []
    for r in rows:
        jS.append(f"{r['label']} {r['state']} gt none")
        for key, w in r["world"].items():
            if w is not None:
                jS.append(f"{r['label']} {r['state']} {key} {w[0]:.5f},{w[1]:.5f},{w[2]:.5f}")
    open(f"{G}/jobs_S.txt", "w").write("".join(x + "\n" for x in jS)); print(len(jS), "S jobs")


if __name__ == "__main__":
    main()
