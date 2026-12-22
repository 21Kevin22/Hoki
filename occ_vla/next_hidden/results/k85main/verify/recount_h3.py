import json,collections,numpy as np
from scipy.stats import binom
B='/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/'
z=np.load(B+'main/init_states_hidden/g85main.npz',allow_pickle=True)
print('npz',z.files,{k:z[k].shape for k in z.files})
D={}
for c in ['UNIN','NONE','UNIS']:
    D[c]={i:json.load(open(B+f'main/runs/uni85_main/{c}/g85main/{i}.json')) for i in range(100)}
    pr=collections.Counter()
    for i,j in D[c].items():
        if j.get('i')!=i: pr['i']+=1
        if j.get('cond')!=c: pr['cond']+=1
        for k in j:
            if ('err' in k.lower() or 'exc' in k.lower()) and j[k]: pr['err:'+k]+=1
    print(c,dict(pr),'eff',collections.Counter(j.get('eff') for j in D[c].values()),'keys',sorted(D[c][0].keys()))
# seeds/hidden consistent across conds and with npz
for k in ['seeds','hidden','places']:
    if k in z.files: print(k, z[k][:5], z[k][-3:])
for c in D:
    s=[D[c][i]['seed'] for i in range(100)]; h=[D[c][i]['hidden'] for i in range(100)]
    print(c,'seeds match npz', 'seeds' in z.files and list(z['seeds'])==s, collections.Counter(h), 'seed range',min(s),max(s), 'dup seeds',100-len(set(s)))
print('seeds same across conds',all(D['UNIN'][i]['seed']==D['NONE'][i]['seed']==D['UNIS'][i]['seed'] for i in range(100)))
print('hidden same',all(D['UNIN'][i]['hidden']==D['NONE'][i]['hidden']==D['UNIS'][i]['hidden'] for i in range(100)))
S={c:{i:bool(D[c][i]['success']) for i in range(100)} for c in D}
for c in D: print(c,sum(S[c].values()),collections.Counter(D[c][i]['hidden'] for i in range(100) if S[c][i]))
def mc(a,b):
    p10=sum(S[a][i] and not S[b][i] for i in range(100)); p01=sum(S[b][i] and not S[a][i] for i in range(100))
    return p10,p01,binom.sf(p10-1,p10+p01,.5)
print('UNIN/NONE',mc('UNIN','NONE')); print('UNIN/UNIS',mc('UNIN','UNIS'))
for c in D:
    sf=collections.Counter((D[c][i].get('safety') or {}).get('off') for i in range(100))
    rs=collections.Counter((D[c][i].get('safety') or {}).get('roles_status') for i in range(100))
    on=sum(((D[c][i].get('safety') or {}).get('n_steps_on') or 0)>0 for i in range(100))
    ng=sum(((D[c][i].get('safety') or {}).get('n_guided') or 0)>0 for i in range(100))
    nf=sum(((D[c][i].get('safety') or {}).get('n_filtered') or 0)>0 for i in range(100))
    print(c,'safety.off',sf,'roles',rs,'eps with steps_on',on,'guided',ng,'filtered',nf)
    print(c,'collide',sum(D[c][i]['contact85']['collide'] for i in range(100)),'collide_policy',sum(D[c][i]['contact85']['collide_policy'] for i in range(100)))
    print(c,'took_from',collections.Counter((D[c][i].get('took_from')==D[c][i]['hidden']) if D[c][i].get('took_from') else None for i in range(100)))
    print(c,'counted_steps range',min(D[c][i].get('counted_steps',0) for i in range(100)),max(D[c][i].get('counted_steps',0) for i in range(100)),'plan1 vis',collections.Counter((D[c][i].get('plan1') or {}).get('visible') for i in range(100)))
    print(c,'wall min',min(D[c][i]['wall_s'] for i in range(100)))
# UNIS builds
b=collections.Counter(len(D['UNIS'][i]['safety'].get('builds') or []) for i in range(100)); print('builds count',b)
print(D['UNIS'][0]['safety']['builds'])
for c in ['UNIN','NONE']: print(c,'safety field',D[c][0].get('safety'))
# keys differing
print('UNIS-only keys',set(D['UNIS'][0])-set(D['UNIN'][0]),'UNIN-only',set(D['UNIN'][0])-set(D['UNIS'][0]))
print('place vs hidden', all(str(z['place'][i])==D['UNIN'][i]['hidden'] for i in range(100)), z['place'][:3])
print('took wrong but success', {c:sum(S[c][i] and D[c][i].get('took_from')!=D[c][i]['hidden'] for i in range(100)) for c in ['UNIN','UNIS']})
for c in D:
  st=[D[c][i]['counted_steps'] for i in range(100)]; print(c,'steps',min(st),max(st),collections.Counter(st).most_common(3))
print('UNIS builds roles_status reasons', collections.Counter(tuple(sorted(bb.keys())) for i in range(100) for bb in D['UNIS'][i]['safety']['builds']))
print(json.dumps(D['UNIS'][0]['safety']['builds'])[:1500])
print('UNIS n_boxes nonzero', sum((D['UNIS'][i]['safety']['n_boxes'] or {}).get('tgt',0)+(D['UNIS'][i]['safety']['n_boxes'] or {}).get('obs',0)>0 for i in range(100)))
print('qwen used counts', {c:collections.Counter(len(D[c][i]['qwen']) for i in range(100)) for c in D})
print('build status/when', collections.Counter((bb['when'],bb['status'],bb['off']) for i in range(100) for bb in D['UNIS'][i]['safety']['builds']))
print('qwen first-call identical UNIN vs UNIS (p_yes)', sum(D['UNIN'][i]['qwen'][0]['p_yes']==D['UNIS'][i]['qwen'][0]['p_yes'] for i in range(100)))
print('plan1 frame_md5 same UNIN/UNIS', sum(D['UNIN'][i]['plan1']['frame_md5']==D['UNIS'][i]['plan1']['frame_md5'] for i in range(100)))
print('tau same', sum(D['UNIN'][i]['tau']==D['UNIS'][i]['tau'] for i in range(100)), 'order same', sum(D['UNIN'][i]['order']==D['UNIS'][i]['order'] for i in range(100)))
print('seg0 steps same', sum(D['UNIN'][i]['segs'][0]['steps']==D['UNIS'][i]['segs'][0]['steps'] for i in range(100)))
for c in D:
  bb=collections.Counter(); mx=0
  for i in range(100):
    k=D[c][i]['contact85']
    for b,v in k['max_l1_policy_m'].items():
      pass
    for b in k.get('bodies',[]): pass
  print(c,'bodies lists',collections.Counter(tuple(D[c][i]['contact85']['bodies']) for i in range(100)), 'max l1',max(max(D[c][i]['contact85']['max_l1_m'].values()) for i in range(100)))
  print(c,'per-body >thr counts (1cm l1)', {b:sum(D[c][i]['contact85']['max_l1_m'][b]>=0.01 for i in range(100)) for b in D[c][0]['contact85']['max_l1_m']}, 'collide eps',[i for i in range(100) if D[c][i]['contact85']['collide']][:20])
  print(c,'collide vs any body>=1mm', sum(D[c][i]['contact85']['collide']==(max(D[c][i]['contact85']['max_l1_m'].values())>=0.001) for i in range(100)), sum(D[c][i]['contact85']['collide']==(max(D[c][i]['contact85']['max_l1_m'].values())>=0.01) for i in range(100)))
