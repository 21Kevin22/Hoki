"""PREREG (30) gate 0: pre-grasp target hit rate per (layer, head), pooled over queries."""
import glob, json, numpy as np
def load(idxs):
    H = []; S = []
    for f in sorted(glob.glob("main/runs/GATE30/*.npz")):
        i = int(f[-6:-4])
        if i not in idxs: continue
        z = np.load(f); pre = ~z["held"]
        if pre.any(): H.append(z["hit"][pre]); S.append(z["sep"][pre])
    return np.concatenate(H), np.concatenate(S)
H, S = load(range(10)); print("pre-grasp queries", len(H), "sep rate", round(S.mean(), 3))
print("layer12/head3 (0-based) hit", round(H[:, 12, 3].mean(), 3), "| 1-based (11,2)", round(H[:, 11, 2].mean(), 3))
for t in ("T1", "T2", "T5"):
    Ht = np.concatenate([np.load(f)["hit"][~np.load(f)["held"]] for f in sorted(glob.glob(f"main/runs/GATE30/{t}_*.npz"))])
    print(t, "n", len(Ht), "12/3", round(Ht[:, 12, 3].mean(), 3), "best", np.unravel_index(Ht.mean(0).argmax(), (18, 8)), round(Ht.mean(0).max(), 3))
Ha, _ = load(range(5)); Hb, _ = load(range(5, 10)); m = Ha.mean(0); L, h = np.unravel_index(m.argmax(), m.shape)
print("select on diag0-4: best", (int(L), int(h)), round(m.max(), 3), "-> confirm diag5-9:", round(Hb[:, L, h].mean(), 3))
print("top5 on 0-4:", [(int(a), int(b), round(m[a, b], 3)) for a, b in zip(*np.unravel_index(np.argsort(-m.ravel())[:5], m.shape))])
r = [json.load(open(f)) for f in sorted(glob.glob("main/runs/GATE30/*.json"))]; print("episodes", len(r), "success", sum(x["success"] for x in r))
