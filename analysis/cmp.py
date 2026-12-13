import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
import json,glob,numpy as np
H=np.array([0.5804,0.18,0.9874])
def first_close(op):  # op: opening 0..1 ; first index after start where it drops below 0.9
    idx=np.where(op<0.9)[0]; return idx[0] if len(idx) else None
# oracle
ores=[]
for ep in sorted(glob.glob(HOME+'/datasets/vla_lab/T7/oracle_raw/episode-*')):
    z=np.load(ep+'/trajectory.npz'); s=z['observation.state']; ee=z['observation.ee_pose']
    f=s[:,14]; op=(f-f.min())/(f.max()-f.min()+1e-9) if False else f/0.045 if f.max()>0 else -f/0.045
    op=np.abs(s[:,14])/0.045
    i=first_close(op)
    if i is None: continue
    j=min(i+10,len(s)-1)  # settle after closing
    p=ee[j,:3]; ores.append(np.r_[p-H, op[j], i])
ores=np.array(ores)
print('ORACLE n',len(ores),'offset from handle (x,y,z) median cm',(np.median(ores[:,:3],0)*100).round(1),'|dist| median',np.median(np.linalg.norm(ores[:,:3],axis=1))*100,'grip open after close median',np.median(ores[:,3]).round(2),'close step median',np.median(ores[:,4]))
print('  dist p10/p90', np.percentile(np.linalg.norm(ores[:,:3],axis=1)*100,[10,90]).round(1))
for root in ['eval_smolvla_t1_t10','eval_nas10']:
    res=[];succ=[]
    for f in glob.glob(f'{HOME}/vla_lab_runs/{root}/T7/*.npz'):
        z=np.load(f); tr=[json.loads(x) for x in z['trace']]
        op=np.array([r['open_left'] for r in tr]); i=first_close(op)
        if i is None: continue
        j=min(i+10,len(tr)-1); p=np.array(tr[j]['tcp_left']); res.append(np.r_[p-H,op[j],i]); succ.append(bool(z['success']))
    res=np.array(res); succ=np.array(succ)
    for name,m in (('all',np.ones(len(res),bool)),('success',succ),('fail',~succ)):
        if m.sum()==0: continue
        r=res[m]; print(root,name,'n',m.sum(),'offset med cm',(np.median(r[:,:3],0)*100).round(1),'|dist| med',round(float(np.median(np.linalg.norm(r[:,:3],axis=1))*100),1),'grip open',np.median(r[:,3]).round(2),'close step',np.median(r[:,4]))
