"""(37) task assets, step 2: dev/eval split per PREREG_main.md (37): per location, sort the kept states by seed,
even index -> dev, odd index -> eval. Reads results/drawer37/build/<loc>/states.npz,
writes results/drawer37/{dev,eval}_states.npz with arrays states, location, seed (location order top, middle,
bottom, none; seed order within a location)."""
import os
import numpy as np
from build_drawer37 import OUT, LOCATIONS

if __name__ == "__main__":
    parts = {"dev": [], "eval": []}
    for loc in LOCATIONS:
        z = np.load(os.path.join(OUT, "build", loc, "states.npz"))
        order = np.argsort(z["seed"], kind="stable")
        for k, i in enumerate(order):
            parts["dev" if k % 2 == 0 else "eval"].append((z["states"][i], loc, int(z["seed"][i])))
    for name, rows in parts.items():
        np.savez_compressed(os.path.join(OUT, f"{name}_states.npz"), states=np.array([r[0] for r in rows]),
                            location=np.array([r[1] for r in rows]), seed=np.array([r[2] for r in rows]))
        locs = [r[1] for r in rows]
        print(name, len(rows), {L: locs.count(L) for L in LOCATIONS})
