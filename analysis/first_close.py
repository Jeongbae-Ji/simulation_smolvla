import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
# where does each hand first close its gripper (open<0.5)? distances to scene objects. usage: first_close.py TASK dir1 dir2 ...
import glob,json,numpy as np,sys,os
T=sys.argv[1]
for d in sys.argv[2:]:
    rows=[]
    for f in sorted(glob.glob(f'{HOME}/vla_lab_runs/{d}/{T}/*.npz')):
        z=np.load(f,allow_pickle=True); tr=[json.loads(s) for s in z['trace']]
        objs={k:np.array(v) for k,v in tr[0].items() if isinstance(v,list) and not k.startswith('tcp')}
        for i,s in enumerate(tr):
            h=[x for x in ('left','right') if s[f'open_{x}']<0.5]
            if h:
                p=np.array(s[f'tcp_{h[0]}']); dist={k:np.linalg.norm((p-v)[:2]) for k,v in objs.items()}
                n=min(dist,key=dist.get); rows.append((h[0],i,p,n,dist[n],bool(z['success']))); break
        else: rows.append(('none',-1,None,None,None,bool(z['success'])))
    from collections import Counter
    print('==',d,'n',len(rows),'succ',sum(r[5] for r in rows))
    print('  hand',Counter(r[0] for r in rows))
    print('  nearest obj at close',Counter(r[3] for r in rows))
    ps=np.array([r[2] for r in rows if r[2] is not None])
    if len(ps): print('  close xyz mean',ps.mean(0).round(3),'std',ps.std(0).round(3),' step mean',np.mean([r[1] for r in rows if r[1]>=0]).round(0))
    if len(ps): print('  obj',{k:v.round(3).tolist() for k,v in objs.items()})
