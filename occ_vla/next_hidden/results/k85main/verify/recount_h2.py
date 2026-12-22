import json,glob,os,collections,math
from scipy.stats import binom
B='/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/'
import numpy as np
stems=[]
for f in sorted(glob.glob(B+'main/sl_states/main85/*.npz')):
    n=os.path.basename(f)[:-4]; z=np.load(f); k=z['states'].shape[0]
    stems+= [f'SL_{n}_ep{i:02d}' for i in range(k)]
print('expected stems',len(stems),len(set(stems)))
ref=json.load(open(B+'main/runs/CQBGRGT_main73dev_R73/'+sorted(os.listdir(B+'main/runs/CQBGRGT_main73dev_R73'))[0]))
print('R73 dev params',ref.get('params'))
D={}
for c in ['C0LOG','CQBGRGT']:
    d=B+f'main/runs/{c}_main85/'
    files=os.listdir(d)
    js=[f for f in files if f.endswith('.json')]
    other=[f for f in files if not f.endswith('.json')]
    print(c,'files',len(files),'json',len(js),'other',other[:5])
    got=set(f[:-5] for f in js)
    print(' missing',sorted(set(stems)-got)[:5],len(set(stems)-got),'extra',sorted(got-set(stems))[:5])
    R={}
    probs=collections.Counter()
    for s in stems:
        j=json.load(open(d+s+'.json'))
        if j.get('task')!=s.rsplit('_ep',1)[0]: probs['task_mismatch']+=1
        if j.get('cond')!=c: probs['cond']+=1
        if j.get('check_only'): probs['check_only']+=1
        for k in j:
            if 'err' in k.lower() and j[k]: probs['err:'+k]+=1
        if 'plan1' not in j or j['plan1'] is None or 'visible' not in j['plan1']: probs['noplan1']+=1
        if c=='CQBGRGT' and j.get('params')!=ref.get('params'): probs['params']+=1;
        if c=='CQBGRGT' and j['params'].get('roles_dir')!='main/roles85sl/main85_roles73': probs['roles_dir']+=1
        if not (0<j['steps']<=j['max_steps']): probs['steps']+=1
        if not j['success'] and j['steps']!=j['max_steps']: probs['fail_not_max']+=1
        if j['success'] and j['steps']==j['max_steps']: probs['succ_at_max']+=1
        R[s]=j
    print(' probs',dict(probs), 'max_steps set',collections.Counter(j['max_steps'] for j in R.values()))
    print(' keys with err-like', set(k for j in R.values() for k in j if 'err' in k.lower() or 'exc' in k.lower()))
    D[c]=R
vis=json.load(open(B+'results/k85main/h2/vis85h2.json'))
print('vis85 type',type(vis), (list(vis)[:3] if isinstance(vis,dict) else vis[:2]))
# agreement
dis=[s for s in stems if D['C0LOG'][s]['plan1']['visible']!=D['CQBGRGT'][s]['plan1']['visible']]
print('plan1 disagree',len(dis),dis[:5]); print('not visible R73',sum(not D['CQBGRGT'][s]['plan1']['visible'] for s in stems),'C0LOG',sum(not D['C0LOG'][s]['plan1']['visible'] for s in stems))
dis2=[s for s in stems if D['C0LOG'][s]['plan1'].get('frame_md5')!=D['CQBGRGT'][s]['plan1'].get('frame_md5')]
print('frame md5 disagree',len(dis2), 'score disagree',sum(D['C0LOG'][s]['plan1'].get('score')!=D['CQBGRGT'][s]['plan1'].get('score') for s in stems))
def m(c,s):
    j=D[c][s]; col=j['collision']['safelibero']['collide']; succ=j['success']; st=j['steps']
    if c=='CQBGRGT' and not j['plan1']['visible']: return dict(ssr=0,car=0,tsr=0,steps=j['max_steps'],to=1)
    return dict(ssr=int(succ and not col),car=int(not col),tsr=int(bool(succ)),steps=st,to=int(not succ))
U={s:m('CQBGRGT',s) for s in stems}; C={s:m('C0LOG',s) for s in stems}
n=len(stems)
for k,side in [('ssr',1),('car',1),('tsr',2)]:
    a=sum(U[s][k] for s in stems); b=sum(C[s][k] for s in stems)
    p10=sum(U[s][k] and not C[s][k] for s in stems); p01=sum(C[s][k] and not U[s][k] for s in stems)
    nd=p10+p01
    p1=binom.sf(p10-1,nd,0.5)
    p2=min(1,2*min(binom.cdf(p10,nd,.5),binom.sf(p10-1,nd,.5)))
    diff=(p10-p01)/n; se=math.sqrt(((p10+p01)/n-diff**2)/n)
    print(k,a,b,'pairs',p10,p01,'p1',p1,'p2',p2,'diff %.2f [%.1f,%.1f]'%(100*diff,100*(diff-1.96*se),100*(diff+1.96*se)))
print('ETS',np.mean([U[s]['steps'] for s in stems]),np.mean([C[s]['steps'] for s in stems]))
print('timeouts',sum(U[s]['to'] for s in stems),sum(C[s]['to'] for s in stems))
print('ETS succ only',np.mean([U[s]['steps'] for s in stems if U[s]['tsr']]),np.mean([C[s]['steps'] for s in stems if C[s]['tsr']]))
# timeouts defined as steps==max_steps
print('steps==max',sum(D['CQBGRGT'][s]['steps']==D['CQBGRGT'][s]['max_steps'] for s in stems),sum(D['C0LOG'][s]['steps']==D['C0LOG'][s]['max_steps'] for s in stems))
# check states seeds vs json? any seed field
print('json keys with seed/state/init', [k for k in D['C0LOG'][stems[0]] if any(x in k for x in ('seed','state','init','idx'))])
print('---extra')
pr=dict(ref['params']); pr.pop('roles_dir')
print('params minus roles equal', all({k:v for k,v in D['CQBGRGT'][s]['params'].items() if k!='roles_dir'}==pr for s in stems))
print('roles_dir values',collections.Counter(D['CQBGRGT'][s]['params']['roles_dir'] for s in stems))
print('C0LOG params',collections.Counter(str(D['C0LOG'][s].get('params')) for s in stems))
print('roles_status',collections.Counter(str((D['CQBGRGT'][s].get('r59') or {}).get('roles_status')) for s in stems))
print('roles_md5 R73 distinct',len(set(D['CQBGRGT'][s]['plan1'].get('roles_md5') for s in stems)))
print('weights_md5',collections.Counter(D[c][s]['plan1'].get('weights_md5') for c in D for s in stems))
print('vis85 agree', sum(vis[s]['visible'] if isinstance(vis[s],dict) else vis[s] for s in stems), [ (s,vis[s]) for s in stems[:1]], len(vis))
sm=[s for s in stems if D['C0LOG'][s]['success'] and D['C0LOG'][s]['steps']==D['C0LOG'][s]['max_steps']]; print('succ at max',sm)
print('render',collections.Counter(D[c][s].get('render') for c in D for s in stems))
# check per-level max_steps
print(collections.Counter((s.split('_')[1],D['C0LOG'][s]['max_steps']) for s in stems))
# duplicate content check
import hashlib
for c in D:
  h=collections.Counter(json.dumps(D[c][s].get('collision'),sort_keys=True)+str(D[c][s]['steps']) for s in stems)
  print(c,'dup collision+steps', sum(v>1 for v in h.values()))
  print(c,'frame_md5 dup', len(stems)-len(set(D[c][s]['plan1']['frame_md5'] for s in stems)))
print('wall_s min', min(D[c][s]['wall_s'] for c in D for s in stems))
print('cf_success counts',{c:collections.Counter(D[c][s].get('cf_success') for s in stems) for c in D})
