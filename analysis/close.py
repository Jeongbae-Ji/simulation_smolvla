import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
import json,glob,numpy as np
H=np.array([0.5804,0.18,0.9874]); NEED=0.0689
fa={(r['task'],r['seed']):r for r in json.load(open(HOME+'/vla_lab_runs/eval_smolvla_t1_t10/failure_analysis.json'))['episodes']}
cat={'never_enough':0,'opened_then_closed':0}
ev=[]
for f in sorted(glob.glob(HOME+'/vla_lab_runs/eval_smolvla_t1_t10/T7/*.npz')):
    seed=int(f[-10:-4]); r=fa.get(('T7',seed))
    if not r or r['stage']!='place': continue
    z=np.load(f); tr=[json.loads(x) for x in z['trace']]; q=np.array([t['StorageFurniture136_Drawer001_joint'] for t in tr])
    im=int(np.argmax(q))
    if q.max()<NEED: cat['never_enough']+=1; continue
    cat['opened_then_closed']+=1
    # first step after peak where q drops 1.5cm below peak
    k=im+int(np.argmax(q[im:]<q.max()-0.015)); front=H-np.array([q[k],0,0])
    L=np.array(tr[k]['tcp_left']); Rr=np.array(tr[k]['tcp_right']); b=np.array(tr[k]['bowl'])
    ev.append((seed,round(q.max(),3),round(q[-1],3),im,k,round(np.linalg.norm(L-front)*100,1),round(np.linalg.norm(Rr-front)*100,1),round(tr[k]['open_left'],2), (b-front).round(2).tolist()))
print(cat)
print('seed qmax final peak@ drop@ Ldist_cm Rdist_cm Lgrip bowl-front')
for e in ev: print(*e)
