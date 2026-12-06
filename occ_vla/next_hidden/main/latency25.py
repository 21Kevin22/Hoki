"""Exploratory (no new runs): per-control-step wall time and pi0.5 inference time from the (25) SafeLIBERO run records."""
import json, glob, numpy as np
for c in ["C0_main25", "CQB_main25", "CQBG_main25"]:
    fs = glob.glob(f"main/runs/{c}/SL_*.json"); D = [json.load(open(f)) for f in fs]
    W = np.array([d["wall_s"] for d in D]); S = np.array([d["steps"] for d in D])
    NI = np.array([d.get("n_infer") or 0 for d in D]); MI = np.array([d.get("mean_infer_s") or np.nan for d in D])
    ck = [d["cq"]["checks"] for d in D if d.get("cq")]
    print(f"{c}: n={len(D)} ms_per_step={1000*W.sum()/S.sum():.0f} episode_wall_median_s={np.median(W):.1f} steps_median={np.median(S):.0f} "
          f"pi05_calls_median={np.median(NI):.0f} pi05_infer_median_s={np.nanmedian(MI):.3f} twin_checks_median={np.median(ck) if ck else 0:.0f}")
