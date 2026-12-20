"""PREREG (80) Stage 0 (no policy, own states only): checks the code from the R59_CHECK_ONLY runs of main/run80_dlsta.sh.
  1. s0def (the (80) code, fixture records, no new keys) == s0old (the code before (80), the (73) records): per state the
     same off, box counts, boxes (kind, name, lo, hi, n_base) and step-20 view md5. FX/VX runs: same view md5 and targets.
  2. FX: obstacle boxes made "fix" (counts per suite / task), pictures (frame, obstacle masks red = fenced, blue = fix,
     fixture masks outlined yellow).
  3. VX (補足 1): columns per obstacle box, their footprint area as a share of the box's, boxes without voxels (whole box),
     a recount of the columns from the dumped voxels, top-down pictures (black = the box, orange = its columns).
usage: python main/analyze_80_stage0.py <v80 dir> <v80old dir> <out dir>"""
import collections, glob, json, os, sys

import numpy as np
from PIL import Image, ImageDraw

V, OLD, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
GRID_O, VOX, MIN_PTS, RAISED = np.array([-0.5, -0.5, 0.0]), 0.01, 20, 0.03   # = cqbgr.py


def runs(d, tag):
    out = {}
    for f in glob.glob(f"{d}/main/runs/CQBGRGT_{tag}/SL_*_ep[0-9][0-9].json"):
        out[os.path.basename(f)[:-5]] = (json.load(open(f))["r59"], f[:-5] + "_r80.npz")
    return out


R = {t: runs(OLD if t == "s0old" else V, t) for t in ("s0old", "s0def", "s0fx", "s0vx")}
kind = lambda s: "std" if s.startswith("SL_STD_") else "dev"
group = lambda s: "_".join(s.split("_")[2:4]) if kind(s) == "std" else "_".join(s.split("_")[1:4])
rep = {"n": {t: collections.Counter(kind(s) for s in R[t]) for t in R}}

# 1. defaults reproduce R73
key = lambda r: json.dumps(dict(off=r["off"], n=r["n_boxes"], b=r["boxes"], md5=r["view_md5"]), sort_keys=True)
miss = sorted(set(R["s0old"]) ^ set(R["s0def"]))
diff = [s for s in sorted(set(R["s0old"]) & set(R["s0def"])) if key(R["s0old"][s][0]) != key(R["s0def"][s][0])]
tg = lambda r: [b for b in r["boxes"] if b["kind"] == "tgt"]
same_view = {t: [s for s in R[t] if s in R["s0old"] and (R[t][s][0]["view_md5"] != R["s0old"][s][0]["view_md5"]
                                                       or tg(R[t][s][0]) != tg(R["s0old"][s][0]))] for t in ("s0fx", "s0vx")}
rep["default_equals_r73"] = dict(states=len(set(R["s0old"]) & set(R["s0def"])), not_in_both=miss, differ=diff,
                                 fx_vx_view_or_target_differ={t: v for t, v in same_view.items()})

# 2. FX
fx = collections.defaultdict(lambda: collections.Counter())
for s, (r, _) in R["s0fx"].items():
    k, g = kind(s), group(s)
    nb = collections.Counter(b["kind"] for b in r["boxes"])
    for c in (k, f"{k}:{g}"):
        fx[c]["states"] += 1; fx[c]["obs"] += nb["obs"]; fx[c]["fix"] += nb["fix"]
        fx[c]["states_with_fix"] += int(nb["fix"] > 0); fx[c]["off"] += int(bool(r["off"]))
        fx[c]["fixture_masks"] += r["n_fixture_masks"] or 0
rep["fx"] = {c: dict(v) for c, v in sorted(fx.items())}


def unpack(a):
    return [np.unpackbits(x)[:256 * 256].reshape(256, 256).astype(bool) for x in a]


def fx_tile(npz):
    z = np.load(npz)
    img = z["img"].astype(float)
    om, fm = unpack(z["obs_masks"]), unpack(z["fixtures"])
    kinds = {int(n[3:]): str(k) for n, k in zip(z["names"], z["kinds"]) if str(k) in ("obs", "fix")}
    for j, m in enumerate(om):
        col = {"obs": (255, 40, 40), "fix": (40, 120, 255)}.get(kinds.get(j), (150, 150, 150))   # grey = no box
        img[m] = 0.45 * img[m] + 0.55 * np.array(col)
    F = np.any(np.stack(fm), 0) if fm else np.zeros((256, 256), bool)
    edge = F & ~(np.roll(F, 1, 0) & np.roll(F, -1, 0) & np.roll(F, 1, 1) & np.roll(F, -1, 1))
    img[edge] = (255, 230, 0)
    return Image.fromarray(img.clip(0, 255).astype(np.uint8))


def sheet(items, path, title_fn, tile_fn, cols=8):
    if not items:
        return
    tiles = [tile_fn(x) for x in items]
    w, h = tiles[0].size
    S = Image.new("RGB", (cols * w, ((len(tiles) + cols - 1) // cols) * (h + 14)), "white")
    d = ImageDraw.Draw(S)
    for i, (x, t) in enumerate(zip(items, tiles)):
        X, Y = (i % cols) * w, (i // cols) * (h + 14)
        S.paste(t, (X, Y + 14)); d.text((X + 2, Y + 1), title_fn(x), fill="black")
    S.save(path)


for k in ("std", "dev"):
    ep0 = sorted(s for s in R["s0fx"] if kind(s) == k and s.endswith("_ep00"))
    def ttl(s):
        nb = collections.Counter(b["kind"] for b in R["s0fx"][s][0]["boxes"])
        return f"{group(s)} obs{nb['obs']} fix{nb['fix']}"
    sheet(ep0, f"{OUT}/fx_{k}_ep00.png", ttl, lambda s: fx_tile(R["s0fx"][s][1]))


# 3. VX (補足 1 rule: every column with >= 1 voxel, from the box bottom; a box without voxels keeps itself)
def columns(Vx, side, bottom_z):
    if not len(Vx):
        return []
    key_ = np.floor((Vx[:, :2] - GRID_O[:2]) / side).astype(int)
    _, inv = np.unique(key_, axis=0, return_inverse=True)
    out = []
    for c in range(inv.max() + 1):
        C = Vx[inv.ravel() == c]
        lo, hi = C.min(0) - VOX / 2, C.max(0) + VOX / 2
        lo[2] = min(bottom_z, lo[2]); hi[2] = max(hi[2], lo[2] + 0.005)
        out.append((lo, hi))
    return out


area = lambda lo, hi: max(hi[0] - lo[0], 0) * max(hi[1] - lo[1], 0)
vx = collections.defaultdict(lambda: collections.Counter())
chk = 0
for s, (r, npz) in R["s0vx"].items():
    k = kind(s)
    if r["off"]:                       # layer off: no columns are built (and none are used)
        vx[k]["states_off"] += 1; continue
    z = np.load(npz)
    names = [str(n) for n in z["names"]]
    for b in r["boxes"]:
        if b["kind"] != "obs":
            continue
        B = z["base"][z["base_idx"] == names.index(b["name"])]
        got = r["cols"].get(b["name"], [])
        mine = columns(B, 0.03, b["lo"][2]) or [(np.array(b["lo"]), np.array(b["hi"]))]
        chk += int(len(mine) != len(got) or not np.allclose(np.array(mine).round(4), np.array(got), atol=2e-4))
        c = vx[k]
        c["boxes"] += 1; c["cols"] += len(got); c["no_voxel_whole_box"] += int(not len(B))
        c["box_area_cm2"] += 1e4 * area(b["lo"], b["hi"]); c["col_area_cm2"] += 1e4 * sum(area(lo, hi) for lo, hi in got)
rep["vx"] = {k: dict(v) | dict(cols_per_box=round(v["cols"] / max(v["boxes"], 1), 2),
                                col_area_share=round(v["col_area_cm2"] / max(v["box_area_cm2"], 1e-9), 3)) for k, v in vx.items()}
rep["vx_recount_mismatch"] = chk


def vx_tile(s, px=200, span=0.9):
    r = R["s0vx"][s][0]
    T = Image.new("RGB", (px, px), "white"); d = ImageDraw.Draw(T)
    xy = lambda p: (int((p[1] + span / 2) / span * px), int((p[0] + span / 2) / span * px))   # top-down, y right
    for b in r["boxes"]:
        a, c = xy(b["lo"]), xy(b["hi"])
        d.rectangle([a, c], outline={"tgt": "green", "obs": "black", "fix": "blue"}[b["kind"]])
        for lo, hi in r["cols"].get(b["name"], []):
            d.rectangle([xy(lo), xy(hi)], fill=(255, 160, 40), outline=(200, 90, 0))
    return T


for k in ("std", "dev"):
    ep0 = sorted(s for s in R["s0vx"] if kind(s) == k and s.endswith("_ep00"))
    sheet(ep0, f"{OUT}/vx_{k}_ep00.png", lambda s: f"{group(s)} cols{sum(len(v) for v in R['s0vx'][s][0]['cols'].values())}", vx_tile)

json.dump(rep, open(f"{OUT}/stage0_80.json", "w"), indent=1, default=str)
print(json.dumps(rep, indent=1, default=str))
