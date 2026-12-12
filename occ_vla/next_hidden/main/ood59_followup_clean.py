"""(59) Same as ood59_followup E/G, restricted to pairs whose RGT and C0 hands stayed within 1 cm of each other
before RGT's first correction (so C0 is a fair 'no-correction' reference)."""
import glob, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
ROOT = os.path.dirname(os.path.abspath(__file__))
RGT = os.path.join(ROOT, 'runs/CQBGRGT_main59dev_RGT'); C0 = os.path.join(ROOT, 'runs/C0LOG_main59dev_C0')
D = np.load(sys.argv[1]); tau = json.load(open(sys.argv[2]))['tau_m']
tree = {k: cKDTree(D[k + '__state'][:, :3]) for k in tau}
OFFS = [-5, 0, 5, 10, 20, 30, 40]
er, ec, eps = {o: [] for o in OFFS}, {o: [] for o in OFFS}, []
for f in sorted(glob.glob(RGT + '/*.npz')):
    n = os.path.basename(f)[:-4]; task = n.rsplit('_', 2)[0]
    if n.startswith('SL_goal_3_II_'):
        task = 'SL_goal_3_II'  # level II is 'put the cream cheese in the bowl'
    zr = np.load(f); zc = np.load(os.path.join(C0, n + '.npz')); jr = json.load(open(f[:-4] + '.json')); jc = json.load(open(os.path.join(C0, n + '.json')))
    corr = np.abs(zr['u'] - zr['a']).max(1) > 1e-4
    if not corr.any():
        continue
    t0 = int(np.argmax(corr)); m = min(t0, len(zc['eef']))
    if m > 0 and np.abs(zr['eef'][:m] - zc['eef'][:m]).max() > 0.01:
        continue
    dr = tree[task].query(zr['eef'])[0] / tau[task]; dc = tree[task].query(zc['eef'])[0] / tau[task]
    for o in OFFS:
        t = t0 + o
        if 0 <= t < len(dr) and t < len(dc):
            er[o].append(dr[t]); ec[o].append(dc[t])
    eps.append(dict(ep=n, t0=t0, rgt_success=bool(jr['success']), c0_success=bool(jc['success']),
                    rgt_w40=float(dr[t0:t0 + 40].mean()), c0_w40=float(dc[t0:t0 + 40].mean()) if len(dc) > t0 else None))
pw = [(e['rgt_w40'], e['c0_w40']) for e in eps if e['c0_w40'] is not None]
a = np.array(pw)
out = dict(n_pairs=len(eps),
           E={o: dict(n=len(er[o]), rgt_mean=float(np.mean(er[o])), c0_mean=float(np.mean(ec[o])),
                      rgt_frac_out=float(np.mean(np.array(er[o]) > 1)), c0_frac_out=float(np.mean(np.array(ec[o]) > 1))) for o in OFFS},
           w40=dict(n=len(a), rgt_mean=float(a[:, 0].mean()), c0_mean=float(a[:, 1].mean()), n_rgt_higher=int((a[:, 0] > a[:, 1]).sum()),
                    wilcoxon_p=float(wilcoxon(a[:, 0], a[:, 1]).pvalue)),
           outcome_in_subset=dict(rgt_success=sum(e['rgt_success'] for e in eps), c0_success=sum(e['c0_success'] for e in eps)),
           per_episode=eps)
json.dump(out, open(sys.argv[3], 'w'), indent=1); print(json.dumps({k: v for k, v in out.items() if k != 'per_episode'}, indent=1))
