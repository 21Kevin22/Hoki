"""PREREG (80) FX: copy existing CQBG-R role records and add the (73) detector's masks of the fixture classes as "fixtures".
Everything already in a record (status, targets, dests, auto, obstacles, flags, meta) is copied unchanged; only the key
"fixtures" (bit-packed (256, 256) masks, packed and oriented exactly like the targets roles71.py writes from the same masks) is added.
Fixture classes (fixed in PREREG (80) §2, before any run): wooden_cabinet, flat_stove, box_base, box_small_base, wine_rack.
The detector already keeps only detections with conf >= 0.25 (roles71.py CONF).
Stops (exit 1, nothing written) unless every record has a detector file of the same stem.
usage: python main/build_roles80.py <records dir> <roles71 det dir> <out dir>. numpy only."""
import glob, json, os, sys

import numpy as np

FIXTURE = ("wooden_cabinet", "flat_stove", "box_base", "box_small_base", "wine_rack")
SIDE = 256
REC, DET, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
stems = sorted(os.path.basename(p)[:-4] for p in glob.glob(REC + "/SL_*.npz"))
miss = [s for s in stems if not os.path.exists(os.path.join(DET, s + ".npz"))]
if not stems or miss:
    sys.exit(f"records {len(stems)}; no detector file for {len(miss)}: {miss[:10]}")
if os.path.exists(OUT) and os.listdir(OUT):
    sys.exit(f"{OUT} exists and is not empty")
os.makedirs(OUT, exist_ok=True)
log = {}
for s in stems:
    z = dict(np.load(os.path.join(REC, s + ".npz"), allow_pickle=False))
    assert "fixtures" not in z, s
    D = np.load(os.path.join(DET, s + ".npz"))
    keep = [i for i, c in enumerate(D["cls"]) if str(c) in FIXTURE]
    for i in keep:
        assert len(D["masks"][i]) == SIDE * SIDE // 8, (s, D["masks"].shape)
    z["fixtures"] = (np.array([D["masks"][i] for i in keep], np.uint8) if keep else np.zeros((0, SIDE * SIDE // 8), np.uint8))
    z["fixture_classes"] = np.array([str(D["cls"][i]) for i in keep])
    np.savez_compressed(os.path.join(OUT, s + ".npz"), **z)
    log[s] = [str(D["cls"][i]) for i in keep]
json.dump(log, open(os.path.join(OUT, "fixtures80.json"), "w"), indent=0)
n_with = sum(bool(v) for v in log.values())
print("records", len(stems), "with fixture masks", n_with, "masks", sum(len(v) for v in log.values()))
