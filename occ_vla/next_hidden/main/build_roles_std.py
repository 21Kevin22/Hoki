"""Requirement 2: CQBG-R records for plain-LIBERO states, roles from the (73) detector (roles71.py on render_std.py frames)
and obstacles from the saved depth. Same as build_roles76.py without the fixed count of 1,600.
Stops (exit 1, nothing written) unless every rendered frame <frames>/SL_*.png has a detector record. Records whose roles
are not 'ok' are written as they are (CQBG-R turns itself off for them, the frozen behaviour) and counted.
usage: python main/build_roles_std.py <roles71 out>/rec <records dir> <frames dir>. numpy only."""
import glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from roles59_io import load_record, save_record  # noqa: E402
SRC, OUT, FR = sys.argv[1], sys.argv[2], sys.argv[3]
want = sorted(os.path.basename(p)[:-4] for p in glob.glob(FR + "/SL_*.png"))
have = sorted(os.path.basename(p)[:-4] for p in glob.glob(SRC + "/*.npz"))
if not want or want != have:
    sys.exit(f"frames {len(want)} vs records {len(have)}; missing {sorted(set(want) - set(have))[:10]}, extra {sorted(set(have) - set(want))[:10]}")
os.makedirs(OUT, exist_ok=True)
fs = [os.path.join(SRC, s + ".npz") for s in have]
n_ok = 0
for f in fs:
    stem = os.path.basename(f)[:-4]
    r = load_record(f)
    shape = r["targets"][0].shape if r["targets"] else (256, 256)
    save_record(os.path.join(OUT, stem + ".npz"), r["status"], shape, targets=r["targets"], dests=r["dests"],
                obstacles_from_depth=True, built_from=f"roles73-std:{stem}")
    n_ok += r["status"] == "ok"
print("records", len(fs), "ok", n_ok)
