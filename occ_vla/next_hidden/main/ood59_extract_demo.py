import json, glob, numpy as np, pyarrow.parquet as pq, sys
root='/home/ubuntu/.cache/huggingface/lerobot/physical-intelligence/libero'
want={
 'SL_spatial_0':'pick up the black bowl between the plate and the ramekin and place it on the plate',
 'SL_spatial_1':'pick up the black bowl on the ramekin and place it on the plate',
 'SL_spatial_2':'pick up the black bowl on the stove and place it on the plate',
 'SL_spatial_3':'pick up the black bowl on the wooden cabinet and place it on the plate',
 'SL_object_0':'pick up the orange juice and place it in the basket',
 'SL_object_1':'pick up the chocolate pudding and place it in the basket',
 'SL_object_2':'pick up the milk and place it in the basket',
 'SL_object_3':'pick up the bbq sauce and place it in the basket',
 'SL_goal_0':'put the bowl on the plate','SL_goal_1':'put the bowl on top of the cabinet',
 'SL_goal_2':'put the bowl on the stove','SL_goal_3':'open the top drawer and put the bowl inside',
 # SafeLIBERO goal task 3 is a different task at level II (checked on adam with safety_level='II')
 'SL_goal_3_II':'put the cream cheese in the bowl',
 'SL_long_0':'put both the alphabet soup and the cream cheese box in the basket',
 'SL_long_1':'put both the alphabet soup and the tomato sauce in the basket',
 'SL_long_2':'put the white mug on the left plate and put the yellow and white mug on the right plate',
 'SL_long_3':'put the white mug on the plate and put the chocolate pudding to the right of the plate'}
t2i={json.loads(l)['task']:json.loads(l)['task_index'] for l in open(root+'/meta/tasks.jsonl')}
idx={t2i[v]:k for k,v in want.items()}
out={k:{'state':[],'actions':[],'ep':[],'t':[]} for k in want}
for f in sorted(glob.glob(root+'/data/chunk-*/*.parquet')):
    tb=pq.read_table(f,columns=['task_index'])
    ti=int(tb.column('task_index')[0].as_py())
    if ti not in idx: continue
    k=idx[ti]; tb=pq.read_table(f,columns=['state','actions','episode_index','frame_index'])
    s=np.array(tb.column('state').to_pylist()); a=np.array(tb.column('actions').to_pylist())
    out[k]['state'].append(s); out[k]['actions'].append(a)
    out[k]['ep'].append(np.array(tb.column('episode_index').to_pylist())); out[k]['t'].append(np.array(tb.column('frame_index').to_pylist()))
sv={}
for k,v in out.items():
    for kk in v: sv[k+'__'+kk]=np.concatenate(v[kk])
    print(k, len(v['state']), sv[k+'__state'].shape)
np.savez_compressed(sys.argv[1], **sv)
