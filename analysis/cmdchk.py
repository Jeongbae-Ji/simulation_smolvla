import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
import json,glob,numpy as np
def fc(op):
    i=np.where(op<0.9)[0]; return i[0] if len(i) else None
for root in ['eval_smolvla_t1_t10','eval_nas10']:
  for want in (True,False):
    fr=[];first=[];mins=[]
    for f in glob.glob(f'{HOME}/vla_lab_runs/{root}/T7/*.npz'):
        z=np.load(f)
        if bool(z['success'])!=want: continue
        tr=[json.loads(x) for x in z['trace']]; op=np.array([r['open_left'] for r in tr]); a=z['actions'][:,15]
        i=fc(op); w=a[i:i+45]
        fr.append((w>0.5).mean()); k=np.where(w>0.5)[0]; first.append(k[0] if len(k) else -1)
    if fr: print(root,'success' if want else 'fail','n',len(fr),'| episodes with OPEN cmd during 45-step pull:',sum(x>0 for x in fr),'| median first-open step after grasp:',np.median([x for x in first if x>=0]) if any(x>=0 for x in first) else '-')
# oracle command
o=[]
for ep in sorted(glob.glob(HOME+'/datasets/vla_lab/T7/oracle_raw/episode-*'))[:5]:
    z=np.load(ep+'/trajectory.npz'); s=z['observation.state']; a=z['action']; op=np.abs(s[:,14])/0.045; i=fc(op)
    o.append((np.abs(a[i:i+45,14])/0.045).round(2)[[0,15,30,44]])
print('oracle left finger target (normalized) at +0,+15,+30,+44:',o[0])
