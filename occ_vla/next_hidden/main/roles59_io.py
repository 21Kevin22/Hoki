"""PREREG (59): read / write the per-state roles + masks record (LIBERO-free, numpy only; used on adam and dlsta).
One npz per state, named like the run's episode stem (SL_<suite>_<task>_<level>_epNN.npz). Masks are (256, 256) bool in the
raw[::-1] orientation, bit-packed. status: "ok" | "parse_fail" | ... (anything but "ok" turns the safety layer off, §5)."""
import os

import numpy as np


def load_record(path):
    """A missing record = roles not determined (PREREG (59) §5 (a)): status 'missing', the layer is off."""
    if not os.path.exists(path):
        return dict(status="missing", targets=[], dests=[], auto=[], obstacles=[], prefiltered=False, fixtures=[], hazard=[])
    z = np.load(path, allow_pickle=False)
    shape = tuple(int(x) for x in z["shape"])
    n = int(np.prod(shape))
    unpack = lambda k: [np.unpackbits(x)[:n].reshape(shape).astype(bool) for x in z[k]] if k in z and len(z[k]) else []
    return dict(status=str(z["status"]), targets=unpack("targets"), dests=unpack("dests"), auto=unpack("auto"),
                obstacles=unpack("obstacles"), prefiltered=bool(z["prefiltered"]),
                # (59) 追記 7: obstacles made at run time from the step-20 depth (追記 4 §2) instead of masks in the record
                obstacles_from_depth=bool(z["obstacles_from_depth"]) if "obstacles_from_depth" in z else False,
                # PREREG (80) FX: detector masks of the fixture classes (absent in older records = none)
                fixtures=unpack("fixtures"),
                # PREREG (81) HQ: the mask of the detection Qwen named (absent = none)
                hazard=unpack("hazard"))


def save_record(path, status, shape, targets=(), dests=(), auto=(), obstacles=(), prefiltered=False, **meta):
    n = int(np.prod(shape))
    pk = lambda L: (np.array([np.packbits(np.asarray(x, bool).ravel()) for x in L], np.uint8) if len(L)
                    else np.zeros((0, (n + 7) // 8), np.uint8))
    np.savez_compressed(path, status=np.array(status), shape=np.array(shape), targets=pk(targets), dests=pk(dests),
                        auto=pk(auto), obstacles=pk(obstacles), prefiltered=np.array(bool(prefiltered)),
                        **{k: np.array(v) for k, v in meta.items()})
