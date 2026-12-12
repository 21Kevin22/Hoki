"""(59) Follow-up checks for ood59_post_correction.py (descriptive).
  E. first correction segment only: d/tau at offsets around its start, RGT vs C0 same steps.
  F. pre-correction divergence: max |eef_RGT - eef_C0| over steps before RGT's first correction.
  G. fixed window: mean d/tau over [t0, t0+40) after the first correction, RGT success vs failure
     (removes the 'failed episodes run to max_steps' length effect).
"""
import glob, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, wilcoxon
ROOT = os.path.dirname(os.path.abspath(__file__))
RGT = os.path.join(ROOT, 'runs/CQBGRGT_main59dev_RGT'); C0 = os.path.join(ROOT, 'runs/C0LOG_main59dev_C0')
D = np.load(sys.argv[1]); base = json.load(open(sys.argv[2])); tau = base['tau_m']
tree = {k: cKDTree(D[k + '__state'][:, :3]) for k in tau}
OFFS = [-10, -5, 0, 5, 10, 20, 30, 40]
er, ec, pre, gs, gf, wr, wc_ = {o: [] for o in OFFS}, {o: [] for o in OFFS}, [], [], [], [], []
for f in sorted(glob.glob(RGT + '/*.npz')):
    n = os.path.basename(f)[:-4]; task = n.rsplit('_', 2)[0]
    if n.startswith('SL_goal_3_II_'):
        task = 'SL_goal_3_II'  # level II is 'put the cream cheese in the bowl'
    zr = np.load(f); zc = np.load(os.path.join(C0, n + '.npz'))
    jr = json.load(open(f[:-4] + '.json'))
    corr = np.abs(zr['u'] - zr['a']).max(1) > 1e-4
    if not corr.any():
        continue
    t0 = int(np.argmax(corr))
    dr = tree[task].query(zr['eef'])[0] / tau[task]; dc = tree[task].query(zc['eef'])[0] / tau[task]
    m = min(t0, len(zc['eef']))
    pre.append(float(np.abs(zr['eef'][:m] - zc['eef'][:m]).max()) if m > 0 else 0.0)
    for o in OFFS:
        t = t0 + o
        if 0 <= t < len(dr) and t < len(dc):
            er[o].append(dr[t]); ec[o].append(dc[t])
    w = dr[t0:t0 + 40]
    (gs if jr['success'] else gf).append(float(w.mean()))
    if len(dc) >= t0 + 40 and len(dr) >= t0 + 40:
        wr.append(float(dr[t0:t0 + 40].mean())); wc_.append(float(dc[t0:t0 + 40].mean()))
out = dict(
    E_first_segment={o: dict(n=len(er[o]), rgt_mean=float(np.mean(er[o])), c0_mean=float(np.mean(ec[o])),
                             rgt_frac_out=float(np.mean(np.array(er[o]) > 1)), c0_frac_out=float(np.mean(np.array(ec[o]) > 1)))
                     for o in OFFS},
    F_pre_divergence_m=dict(n=len(pre), median=float(np.median(pre)), p90=float(np.percentile(pre, 90)),
                            max=float(np.max(pre)), n_over_1cm=int(np.sum(np.array(pre) > 0.01))),
    G_window40_success_vs_fail=dict(n_success=len(gs), n_fail=len(gf), success_mean=float(np.mean(gs)),
                                    fail_mean=float(np.mean(gf)), success_median=float(np.median(gs)),
                                    fail_median=float(np.median(gf)), mannwhitney_p=float(mannwhitneyu(gs, gf).pvalue)),
    G_window40_rgt_vs_c0=dict(n=len(wr), rgt_mean=float(np.mean(wr)), c0_mean=float(np.mean(wc_)),
                              n_rgt_higher=int(np.sum(np.array(wr) > np.array(wc_))), wilcoxon_p=float(wilcoxon(wr, wc_).pvalue)))
json.dump(out, open(sys.argv[3], 'w'), indent=1); print(json.dumps(out, indent=1))
