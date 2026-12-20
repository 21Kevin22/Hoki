"""PREREG (81) Stage 0 (no policy, own states only), from the R59_CHECK_ONLY runs of main/run81_dlsta.sh:
  1. default = R73: s0def (the (81) code, the (81) records, no new keys) == (80)'s s0old (the code before (80), the (73)
     records): per state the same off, box counts, boxes (kind, name, lo, hi, n_base) and step-20 view md5.
  2. Qwen's naming (main/roles81/<set>/hazard81.json + the prep jsons): candidates per state, the named class, the
     probability mass on the option letters; plain LIBERO and SafeLIBERO.
  3. Gate (§3 Stage 0 item 3): SafeLIBERO dev 96, the one "obs" box of s0hq (its obstacle mask) holds >= 50 % of the
     ground-truth obstacle's pixels (the step-20 frame's segmentation, *_seg.npz: the free body whose name has "obstacle"
     and that is in the workspace, |x|, |y| < 0.5, z > 0). 0 ground-truth pixels, layer off, or no "obs" box = miss.
     Passes iff hits >= 86.
  4. Descriptive: per suite / level, what was named on a miss; plain LIBERO: states with an "obs" box.
  Pictures: SafeLIBERO and plain LIBERO ep00, red = the kept obstacle box's mask, blue = "fix" masks, yellow outline = the
  ground-truth obstacle (SafeLIBERO).
usage: python main/analyze_81_stage0.py <v81 dir> <v80old dir> <std frames dir> <dev frames dir> <out dir> [7b]
  7b = PREREG (82): the s0hq7 runs, the main/roles82 records and the <stem>_ans7b.json answers; adds a 3B vs 7B comparison."""
import collections, glob, json, os, sys

import numpy as np
from PIL import Image, ImageDraw

V, OLD, FSTD, FDEV, OUT = sys.argv[1:6]
M7 = len(sys.argv) > 6 and sys.argv[6] == "7b"                  # PREREG (82)
HQT, RDIR, SUBS, ANS = ("s0hq7", "roles82", ("std_all40_hq7", "dev16_rule7_hq7"), "_ans7b.json") if M7 else \
    ("s0hq", "roles81", ("std_all40_hq", "dev16_rule7_hq"), "_ans.json")
os.makedirs(OUT, exist_ok=True)
GATE = 86


def runs(d, tag):
    return {os.path.basename(f)[:-5]: (json.load(open(f))["r59"], f[:-5] + "_r80.npz")
            for f in glob.glob(f"{d}/main/runs/CQBGRGT_{tag}/SL_*_ep[0-9][0-9].json")}


R = dict(s0old=runs(OLD, "s0old"), s0def=runs(V, "s0def"), s0hq=runs(V, HQT))
kind = lambda s: "std" if s.startswith("SL_STD_") else "dev"
group = lambda s: "_".join(s.split("_")[2:4]) if kind(s) == "std" else "_".join(s.split("_")[1:4])
rep = {"n": {t: collections.Counter(kind(s) for s in R[t]) for t in R}}

# 1
key = lambda r: json.dumps(dict(off=r["off"], n=r["n_boxes"], b=r["boxes"], md5=r["view_md5"]), sort_keys=True)
both = sorted(set(R["s0old"]) & set(R["s0def"]))
tg = lambda r: [b for b in r["boxes"] if b["kind"] == "tgt"]
rep["default_equals_r73"] = dict(
    states=len(both), not_in_both=sorted(set(R["s0old"]) ^ set(R["s0def"])),
    differ=[s for s in both if key(R["s0old"][s][0]) != key(R["s0def"][s][0])],
    hq_view_or_target_differ=[s for s in R["s0hq"] if s in R["s0old"] and (R["s0hq"][s][0]["view_md5"] != R["s0old"][s][0]["view_md5"]
                                                                       or tg(R["s0hq"][s][0]) != tg(R["s0old"][s][0]))])

# 2
Q = {}
for k, sub in (("std", SUBS[0]), ("dev", SUBS[1])):
    H = json.load(open(f"{V}/main/{RDIR}/{sub}/hazard81.json"))
    pre = "prep_" + k
    mass = []
    for s in H:
        a = json.load(open(f"{V}/main/roles81/{pre}/{s}{ANS}"))
        mass.append(a.get("mass", np.nan))
    Q[k] = dict(states=len(H), n_cand=dict(sorted(collections.Counter(v["n_cand"] for v in H.values()).items())),
                named_class=dict(collections.Counter(v["cls"] for v in H.values()).most_common()),
                named_obstacle_class=sum(bool(v["cls"]) and v["cls"].endswith("_obstacle") for v in H.values()),
                letter_mass_median=float(np.nanmedian(mass)), letter_mass_min=float(np.nanmin(mass)))
rep["qwen"] = Q
if M7:                                                           # PREREG (82) §3 item 4: 3B vs 7B
    for k, sub3, sub7 in (("std", "std_all40_hq", "std_all40_hq7"), ("dev", "dev16_rule7_hq", "dev16_rule7_hq7")):
        A3 = json.load(open(f"{V}/main/roles81/{sub3}/hazard81.json")); A7 = json.load(open(f"{V}/main/roles82/{sub7}/hazard81.json"))
        Q[k]["vs_3b"] = dict(same_letter=sum(A3[s]["letter"] == A7[s]["letter"] for s in A7),
                             obstacle_class_3b=sum(bool(v["cls"]) and v["cls"].endswith("_obstacle") for v in A3.values()),
                             obstacle_class_7b=sum(bool(v["cls"]) and v["cls"].endswith("_obstacle") for v in A7.values()),
                             letters_3b=dict(sorted(collections.Counter(v["letter"] for v in A3.values()).items())),
                             letters_7b=dict(sorted(collections.Counter(v["letter"] for v in A7.values()).items())))


def unpack(a):
    return [np.unpackbits(x)[:256 * 256].reshape(256, 256).astype(bool) for x in a]


def gt_obstacle(stem, fdir):
    z = np.load(os.path.join(fdir, stem + "_seg.npz"))
    names, xpos, free = [str(x) for x in z["body_name"]], z["body_xpos"], z["body_free"]
    ok = [n for n, p, f in zip(names, xpos, free)       # geom_root holds the body name itself (with "_main")
          if f and "obstacle" in n and abs(p[0]) < 0.5 and abs(p[1]) < 0.5 and p[2] > 0]
    roots = np.array([str(x) for x in z["geom_root"]])
    seg = z["seg"]
    M = np.zeros(seg.shape, bool)
    for gid in np.unique(seg):
        if 0 <= gid < len(roots) and roots[gid] in ok:
            M |= seg == gid
    return M, ok


# 3 and 4
gate = collections.defaultdict(collections.Counter)
miss, rows = [], {}
std_obs = collections.Counter()
for s, (r, npz) in sorted(R["s0hq"].items()):
    k, g = kind(s), group(s)
    nb = collections.Counter(b["kind"] for b in r["boxes"])
    if k == "std":
        std_obs["states"] += 1; std_obs["with_obs_box"] += int(nb["obs"] > 0); std_obs["off"] += int(bool(r["off"]))
        continue
    lv = s.split("_")[3]
    M, names = gt_obstacle(s, FDEV)
    hz = r.get("hazard") or {}
    keep = hz.get("keep")
    hit, why, share = False, None, 0.0
    if r["off"]:
        why = "off:" + str(r["off"])
    elif not M.sum():
        why = "gt_not_visible"
    elif keep is None:
        why = "no_obs_box"
    else:
        om = unpack(np.load(npz)["obs_masks"])[keep]
        share = float((om & M).sum() / M.sum())
        hit = share >= 0.5
        why = None if hit else "other_object"
    for c in ("all", g.split("_")[0], f"level_{lv}"):
        gate[c]["n"] += 1; gate[c]["hit"] += int(hit)
    rows[s] = dict(hit=hit, why=why, share=round(share, 3), gt=names, gt_px=int(M.sum()),
                   named=json.load(open(f"{V}/main/{RDIR}/{SUBS[1]}/hazard81.json"))[s]["cls"])
    if not hit:
        miss.append(s)
hits = gate["all"]["hit"]
rep["gate"] = dict(hits=hits, n=gate["all"]["n"], line=GATE, passes=bool(hits >= GATE),
                   by=dict((c, dict(v)) for c, v in sorted(gate.items())),
                   miss_why=dict(collections.Counter(rows[s]["why"] for s in miss)),
                   miss_named=dict(collections.Counter(rows[s]["named"] for s in miss)))
rep["std_hq"] = dict(std_obs)
rep["dev_rows"] = rows


def tile(s, fdir):
    r, npz = R["s0hq"][s]
    z = np.load(npz)
    img = z["img"].astype(float)
    om = unpack(z["obs_masks"])
    keep = (r.get("hazard") or {}).get("keep")
    kinds = {int(n[3:]): str(kd) for n, kd in zip(z["names"], z["kinds"]) if str(kd) in ("obs", "fix")}
    for j, m in enumerate(om):
        col = (255, 40, 40) if j == keep else (40, 120, 255) if kinds.get(j) == "fix" else (150, 150, 150)
        img[m] = 0.45 * img[m] + 0.55 * np.array(col)
    if kind(s) == "dev":
        F, _ = gt_obstacle(s, fdir)
        edge = F & ~(np.roll(F, 1, 0) & np.roll(F, -1, 0) & np.roll(F, 1, 1) & np.roll(F, -1, 1))
        img[edge] = (255, 230, 0)
    return Image.fromarray(img.clip(0, 255).astype(np.uint8))


def sheet(items, path, fdir, cols=8):
    if not items:
        return
    tiles = [tile(s, fdir) for s in items]
    w, h = tiles[0].size
    S = Image.new("RGB", (cols * w, ((len(tiles) + cols - 1) // cols) * (h + 14)), "white")
    d = ImageDraw.Draw(S)
    for i, (s, t) in enumerate(zip(items, tiles)):
        X, Y = (i % cols) * w, (i // cols) * (h + 14)
        S.paste(t, (X, Y + 14))
        lab = group(s) + (" HIT" if rows.get(s, {}).get("hit") else " miss" if s in rows else "")
        d.text((X + 2, Y + 1), lab, fill="black")
    S.save(path)


sheet(sorted(s for s in R["s0hq"] if kind(s) == "dev" and s.endswith("_ep00")), f"{OUT}/hq_dev_ep00.png", FDEV)
sheet(sorted(s for s in R["s0hq"] if kind(s) == "std" and s.endswith("_ep00")), f"{OUT}/hq_std_ep00.png", FSTD)
sheet(sorted(miss), f"{OUT}/hq_dev_miss.png", FDEV)
json.dump(rep, open(f"{OUT}/stage0_81.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in rep.items() if k != "dev_rows"}, indent=1, default=str))
