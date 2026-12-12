"""(59) Descriptive: how far from pi0.5's training data the hand goes right after CQBG-R corrects an action.

No new runs. Inputs:
  - main/runs/CQBGRGT_main59dev_RGT/*.npz|json and main/runs/C0LOG_main59dev_C0/*.npz|json (96 paired dev states)
  - demo npz from main/ood59_extract_demo.py (physical-intelligence/libero = pi05_libero training data,
    same 16 LIBERO tasks matched by instruction; same world frame, checked at t=0).

OOD score d(t): distance (m) from the end-effector position to the nearest training-data end-effector
position of the same task. In-distribution threshold tau (per task): 99th percentile of leave-one-episode-out
distances inside the training data. A step is "outside" if d > tau.

Corrected step: |u - a| > 1e-4 in any dim (same as clip59_pair.py). u = pi0.5's planned action, a = executed action.

Analyses (descriptive, dev set, no prereg entry; A-D written before looking):
  A. paired episodes with >=1 correction: mean d and fraction outside, from RGT's first corrected step to the
     end of the shorter episode, RGT vs C0 on the same steps (Wilcoxon signed-rank).
  B. event-aligned d around each correction-segment start (offsets -10..+60), RGT, plus C0 at the same steps.
  C. RGT episodes with correction: success vs failure, mean d / fraction outside after the first correction
     (Mann-Whitney U).
  D. pi0.5's own planned action change |u_t - u_{t-1}| (xyz, normalized action units) after the first correction, RGT vs C0 same steps.
"""
import glob, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon, mannwhitneyu

ROOT = os.path.dirname(os.path.abspath(__file__))
RGT = os.path.join(ROOT, 'runs/CQBGRGT_main59dev_RGT')
C0 = os.path.join(ROOT, 'runs/C0LOG_main59dev_C0')
DEMO = sys.argv[1]
OUT = sys.argv[2]
TOL = 1e-4
OFFS = list(range(-10, 61))

D = np.load(DEMO)
tasks = sorted({k.split('__')[0] for k in D.files})
tree, tau = {}, {}
for k in tasks:
    p = D[k + '__state'][:, :3]; ep = D[k + '__ep']
    tree[k] = cKDTree(p)
    loo = []
    for e in np.unique(ep):
        m = ep == e
        loo.append(cKDTree(p[~m]).query(p[m])[0])
    tau[k] = float(np.percentile(np.concatenate(loo), 99))


def load(d, name):
    z = np.load(os.path.join(d, name + '.npz'))
    j = json.load(open(os.path.join(d, name + '.json')))
    return z, j


def succ(j):
    return bool(j['success'])


def collide(j):
    c = j.get('collision') or {}
    s = c.get('safelibero') if isinstance(c, dict) else None
    return bool(s.get('collide')) if isinstance(s, dict) else None


rows, ev_r, ev_c = [], {o: [] for o in OFFS}, {o: [] for o in OFFS}
for f in sorted(glob.glob(os.path.join(RGT, '*.npz'))):
    name = os.path.basename(f)[:-4]
    task = name.rsplit('_', 2)[0]
    if name.startswith('SL_goal_3_II_'):
        task = 'SL_goal_3_II'  # level II is 'put the cream cheese in the bowl'
    zr, jr = load(RGT, name); zc, jc = load(C0, name)
    dr = tree[task].query(zr['eef'])[0]; dc = tree[task].query(zc['eef'])[0]
    corr = np.abs(zr['u'] - zr['a']).max(1) > TOL
    row = dict(ep=name, task=task, suite=name.split('_')[1], tau=tau[task], rgt_success=succ(jr),
               c0_success=succ(jc), rgt_collide=collide(jr), n_corr=int(corr.sum()), len_r=len(dr), len_c=len(dc))
    row['rgt_frac_out_all'] = float((dr > tau[task]).mean()); row['c0_frac_out_all'] = float((dc > tau[task]).mean())
    if corr.any():
        t0 = int(np.argmax(corr)); t1 = min(len(dr), len(dc))
        row['t0'] = t0
        if t1 > t0:
            row['rgt_mean_d_post'] = float(dr[t0:t1].mean()); row['c0_mean_d_post'] = float(dc[t0:t1].mean())
            row['rgt_frac_out_post'] = float((dr[t0:t1] > tau[task]).mean())
            row['c0_frac_out_post'] = float((dc[t0:t1] > tau[task]).mean())
        row['rgt_mean_d_post_own'] = float(dr[t0:].mean())
        row['rgt_frac_out_post_own'] = float((dr[t0:] > tau[task]).mean())
        row['rgt_mean_d_pre'] = float(dr[:t0].mean()) if t0 > 0 else None
        # u = pi0.5's own planned action, a = executed (corrected in RGT); in C0 u == a
        ar, ac = zr['u'][:, :3], zc['u'][:, :3]
        if t1 > t0 + 1:
            row['rgt_dact_post'] = float(np.linalg.norm(np.diff(ar[t0:t1], axis=0), axis=1).mean())
            row['c0_dact_post'] = float(np.linalg.norm(np.diff(ac[t0:t1], axis=0), axis=1).mean())
        starts = np.flatnonzero(corr & ~np.r_[False, corr[:-1]])
        for s in starts:
            for o in OFFS:
                t = s + o
                if 0 <= t < len(dr):
                    ev_r[o].append(dr[t] / tau[task])
                if 0 <= t < len(dc):
                    ev_c[o].append(dc[t] / tau[task])
        row['n_segments'] = int(len(starts))
    rows.append(row)


def paired(key_r, key_c, sel):
    x = [(r[key_r], r[key_c]) for r in sel if r.get(key_r) is not None and r.get(key_c) is not None]
    a = np.array(x)
    if len(a) == 0:
        return None
    diff = a[:, 0] - a[:, 1]
    p = float(wilcoxon(a[:, 0], a[:, 1]).pvalue) if np.any(diff != 0) else None
    return dict(n=len(a), rgt_mean=float(a[:, 0].mean()), c0_mean=float(a[:, 1].mean()),
                rgt_median=float(np.median(a[:, 0])), c0_median=float(np.median(a[:, 1])),
                n_rgt_higher=int((diff > 0).sum()), n_c0_higher=int((diff < 0).sum()), wilcoxon_p=p)


wc = [r for r in rows if r['n_corr'] > 0]
res = dict(tau_m=tau, n_episodes=len(rows), n_with_correction=len(wc),
           A_mean_d_post=paired('rgt_mean_d_post', 'c0_mean_d_post', wc),
           A_frac_out_post=paired('rgt_frac_out_post', 'c0_frac_out_post', wc),
           D_dact_post=paired('rgt_dact_post', 'c0_dact_post', wc),
           all_frac_out=paired('rgt_frac_out_all', 'c0_frac_out_all', rows))
res['A_by_suite'] = {s: paired('rgt_frac_out_post', 'c0_frac_out_post', [r for r in wc if r['suite'] == s])
                     for s in ['spatial', 'object', 'goal', 'long']}
res['B_event_ratio_d_over_tau'] = {o: dict(n_rgt=len(ev_r[o]), rgt_mean=float(np.mean(ev_r[o])) if ev_r[o] else None,
                                           rgt_frac_out=float(np.mean(np.array(ev_r[o]) > 1)) if ev_r[o] else None,
                                           n_c0=len(ev_c[o]), c0_mean=float(np.mean(ev_c[o])) if ev_c[o] else None,
                                           c0_frac_out=float(np.mean(np.array(ev_c[o]) > 1)) if ev_c[o] else None)
                                   for o in OFFS}
for key in ['rgt_mean_d_post_own', 'rgt_frac_out_post_own']:
    s = [r[key] for r in wc if r['rgt_success']]; f = [r[key] for r in wc if not r['rgt_success']]
    res['C_' + key] = dict(n_success=len(s), n_fail=len(f), success_mean=float(np.mean(s)), fail_mean=float(np.mean(f)),
                           success_median=float(np.median(s)), fail_median=float(np.median(f)),
                           mannwhitney_p=float(mannwhitneyu(s, f).pvalue))
sbf = [r for r in wc if not r['rgt_success'] and r['rgt_collide'] is False]
res['C_safe_but_failed_n'] = len(sbf)
res['per_episode'] = rows
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('per_episode', 'B_event_ratio_d_over_tau')}, indent=1))
for o in [-10, -5, -1, 0, 5, 10, 20, 30, 40, 60]:
    print(o, res['B_event_ratio_d_over_tau'][o])
