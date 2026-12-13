import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
import json,glob,numpy as np
def closes(op):
    ev=[];closed=False
    for i,v in enumerate(op):
        if not closed and v<0.9: ev.append(i); closed=True
        elif closed and v>0.95: closed=False
    return ev
o=[]
for ep in sorted(glob.glob(HOME+'/datasets/vla_lab/T7/oracle_raw/episode-*')):
    z=np.load(ep+'/trajectory.npz'); op=np.abs(z['observation.state'][:,14])/0.045; ee=z['observation.ee_pose'][:,:3]
    c=closes(op)
    if len(c)>=2: i=c[1]; o.append([op[i+15],op[i+30], ee[i+40,2]-ee[i,2], ee[c[0]+60,0]-ee[c[0],0], i])
o=np.array(o); print('ORACLE n',len(o),'bowl grip@+15 %.2f @+30 %.2f  hand lift@+40 %.3f m | drawer pull total %.3f m | bowl close step %d'%tuple(np.median(o,0)))
for want in (True,False):
    r=[]
    for f in glob.glob(HOME+'/vla_lab_runs/eval_smolvla_t1_t10/T7/*.npz'):
        z=np.load(f)
        if bool(z['success'])!=want: continue
        tr=[json.loads(x) for x in z['trace']]; op=np.array([t['open_left'] for t in tr]); p=np.array([t['tcp_left'] for t in tr]); b=np.array([t['bowl'] for t in tr])
        c=closes(op)
        if len(c)<2: continue
        i=c[1]; g=lambda k:min(i+k,len(tr)-1)
        r.append([op[g(15)],op[g(30)],p[g(40),2]-p[i,2],b[g(40),2]-b[i,2], *(p[i]-b[i])*100])
    r=np.array(r); print('POLICY','success' if want else 'fail','n',len(r),'grip@+15 %.2f @+30 %.2f hand lift %.3f bowl lift %.3f | tcp-bowl at close (cm) dx %.1f dy %.1f dz %.1f'%tuple(np.median(r,0)))
