# (40) recompute (independent check): per-frame fraction of normalised actions outside [-1,1] (first action of each chunk, gripper excluded), held-out 41 demos
import json,numpy as np,collections,sys
sys.path.insert(0,'main')
NH='results/demo35/'
ns=json.load(open('/home/ubuntu/.cache/openpi/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json'))['norm_stats']['actions']
q01=np.array(ns['q01'])[:7];q99=np.array(ns['q99'])[:7]
print('q01',q01,'\nq99',q99)
def keep_idx(acts):
    keep, prev = [], None
    for t, a in enumerate(acts):
        if np.abs(a[:6]).max() < 1e-4 and (prev is None or a[6] == prev): continue
        keep.append(t); prev = a[6]
    return keep
GROUP = {"settle": "approach", "open:pre": "approach", "open:insert": "approach", "open:pinch": "pinch","open:arc": "pull_arc", "open:release": "release", "open:retreat": "retreat", "open:around_door": "around_door","take:up": "reach_in", "take:cross": "reach_in", "take:pre": "reach_in", "take:insert": "reach_in","take:pinch": "grasp", "take:lift": "grasp", "take:slide_out": "slide_out"}
g=lambda p:'place' if p.startswith('place:') else GROUP[p]
ids=[int(x) for x in open(NH+'heldout41.txt').read().strip().split(',')]
cnt=collections.Counter(); out=collections.Counter(); outd=collections.defaultdict(lambda: np.zeros(7)); alt=collections.Counter()
for k in ids:
  z=np.load(NH+f'state{k}_demo.npz'); tr=np.load(NH+f'state{k}_traj.npz')
  assert np.array_equal(tr['actions'][1:],z['actions'])
  keep=keep_idx(z['actions']); act=np.clip(z['actions'][keep],-1,1)
  for t in range(len(keep)-9):
    gg=g(str(tr['phases'][keep[t]+1])); cnt[gg]+=1
    c=act[t:t+10]; n=(c-q01)/(q99-q01+1e-6)*2-1
    o=np.abs(n)>1; out[gg]+=o.any(); outd[gg]+=o.any(0)
    alt[gg]+=o[0,:6].any()
print(len(ids),sum(cnt.values()))
for gg in cnt: print('%-12s %5d out_any=%.3f first_action_excl_grip=%.3f perdim=%s'%(gg,cnt[gg],out[gg]/cnt[gg],alt[gg]/cnt[gg],np.round(outd[gg]/cnt[gg],3)))
