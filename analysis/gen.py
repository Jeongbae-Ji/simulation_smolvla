import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
import json,glob,numpy as np
OBJ={'T1':'bowl','T2':None,'T7':'bowl','T8':'middle_bowl'}
z=np.load(glob.glob(HOME+'/vla_lab_runs/eval_smolvla_t1_t10/T2/*.npz')[0]); print('T2 keys',list(json.loads(z['trace'][0]).keys()))
OBJ['T2']=[k for k in json.loads(z['trace'][0]) if 'bowl' in k][0]
for T,o in OBJ.items():
  out={True:[],False:[]}
  for f in glob.glob(f'{HOME}/vla_lab_runs/eval_smolvla_t1_t10/{T}/*.npz'):
    z=np.load(f); tr=[json.loads(x) for x in z['trace']]; b=np.array([t[o] for t in tr])
    best=None
    for side in ('left','right'):
        op=np.array([t['open_'+side] for t in tr]); p=np.array([t['tcp_'+side] for t in tr])
        prev=1.0
        for i in range(1,len(tr)):
            if op[i]<0.9<=op[i-1]:
                d=np.linalg.norm((p[i]-b[i])[:2])
                if d<0.12 and best is None: best=(i,d,side)
                if d<0.12: break
    if best: out[bool(z['success'])].append(best[1]*100)
  print(T,o,' '.join(f"{'success' if k else 'fail'} n={len(v)} horiz tcp-centre med {np.median(v):.1f}cm [p25 {np.percentile(v,25):.1f}, p75 {np.percentile(v,75):.1f}]" for k,v in out.items() if v))
