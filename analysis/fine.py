import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
import json,glob,numpy as np
H=np.array([0.5804,0.18,0.9874])
def fc(op):
    i=np.where(op<0.9)[0]; return i[0] if len(i) else None
def row(p,op,i):
    g=lambda k:min(i+k,len(p)-1)
    return [ (p[g(10)]-H)[0]*100,(p[g(10)]-H)[1]*100,(p[g(10)]-H)[2]*100, op[g(10)], op[g(15)], (p[g(30)]-p[g(10)])[1]*100]
lab=['grasp dx cm','grasp dy cm','grasp dz cm','grip@+10','grip@+15','pull dy cm (+10→+30)']
z=np.load(sorted(glob.glob(HOME+'/datasets/vla_lab/T7/oracle_raw/episode-*'))[0]+'/trajectory.npz')
op=np.abs(z['observation.state'][:,14])/0.045; o=row(z['observation.ee_pose'][:,:3],op,fc(op))
R={}
for root in ['eval_smolvla_t1_t10']:
  for f in glob.glob(f'{HOME}/vla_lab_runs/{root}/T7/*.npz'):
    zz=np.load(f); tr=[json.loads(x) for x in zz['trace']]
    p=np.array([r['tcp_left'] for r in tr]); op=np.array([r['open_left'] for r in tr]); q=max(r['StorageFurniture136_Drawer001_joint'] for r in tr)
    R.setdefault('drawer_ok' if q>=0.0689 else 'drawer_fail',[]).append(row(p,op,fc(op)))
print(f"{'':22s}{'oracle':>8s}" + ''.join(f"{k+' (n='+str(len(v))+')':>22s}" for k,v in R.items()))
for j,l in enumerate(lab):
    print(f"{l:22s}{o[j]:8.2f}"+''.join(f"{np.median(np.array(v)[:,j]):12.2f} [{np.percentile(np.array(v)[:,j],25):5.2f},{np.percentile(np.array(v)[:,j],75):5.2f}]" for v in R.values()))
