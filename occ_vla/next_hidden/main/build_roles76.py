"""PREREG (76): CQBG-R records for confirm16b with roles from the (73) detector and obstacles from the step-20 depth.
Same as build_roles73.py, with the paths as arguments and 1,600 states.
usage: python main/build_roles76.py <roles71 out>/rec main/roles59/confirm16b_roles73. numpy only."""
import glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from roles59_io import load_record, save_record  # noqa: E402
SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
fs = sorted(glob.glob(SRC + "/*.npz")); assert len(fs) == 1600, len(fs)
n_ok = 0
for f in fs:
    stem = os.path.basename(f)[:-4]
    r = load_record(f)
    shape = r["targets"][0].shape if r["targets"] else (256, 256)
    save_record(os.path.join(OUT, stem + ".npz"), r["status"], shape, targets=r["targets"], dests=r["dests"],
                obstacles_from_depth=True, built_from=f"roles73-confirm:{stem}")
    n_ok += r["status"] == "ok"
print("records", len(fs), "ok", n_ok)
