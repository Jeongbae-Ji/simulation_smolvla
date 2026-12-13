import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
import json,glob,numpy as np
H=np.array([0.5804,0.18,0.9874])
def fc(op):
    i=np.where(op<0.9)[0]; return i[0] if len(i) else None
def summarize(name, rows):
    a=np.array(rows); print(name,'n',len(a))
    for k,lab in enumerate(['dx@+15','dx@+30','dx@+45','dz@+30','dz@+45','grip@+30','grip@+45','grip@+60']):
        print(f'   {lab:9s} med {np.median(a[:,k]):+.3f}  p10 {np.percentile(a[:,k],10):+.3f} p90 {np.percentile(a[:,k],90):+.3f}')
rows=[]
for ep in sorted(glob.glob(HOME+'/datasets/vla_lab/T7/oracle_raw/episode-*')):
    z=np.load(ep+'/trajectory.npz'); s=z['observation.state']; ee=z['observation.ee_pose'][:,:3]; op=np.abs(s[:,14])/0.045
    i=fc(op); g=lambda k:min(i+k,len(s)-1)
    rows.append([ee[g(15),0]-ee[i,0],ee[g(30),0]-ee[i,0],ee[g(45),0]-ee[i,0],ee[g(30),2]-ee[i,2],ee[g(45),2]-ee[i,2],op[g(30)],op[g(45)],op[g(60)]])
summarize('ORACLE',rows)
for root in ['eval_smolvla_t1_t10','eval_nas10']:
  for want in (True,False):
    rows=[]
    for f in glob.glob(f'{HOME}/vla_lab_runs/{root}/T7/*.npz'):
        z=np.load(f)
        if bool(z['success'])!=want: continue
        tr=[json.loads(x) for x in z['trace']]; p=np.array([r['tcp_left'] for r in tr]); op=np.array([r['open_left'] for r in tr]); q=np.array([r['StorageFurniture136_Drawer001_joint'] for r in tr])
        i=fc(op); g=lambda k:min(i+k,len(tr)-1)
        rows.append([p[g(15),0]-p[i,0],p[g(30),0]-p[i,0],p[g(45),0]-p[i,0],p[g(30),2]-p[i,2],p[g(45),2]-p[i,2],op[g(30)],op[g(45)],op[g(60)]])
    if rows: summarize(f'{root} {"success" if want else "fail"}',rows)
