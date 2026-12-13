import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
# T7 drawer pull: oracle vs policy. Handle moves along -x with drawer joint q.
import json,glob,numpy as np,sys
H=np.array([0.5804,0.18,0.9874])
def analyse(p,op,q):
    # first gripper-close near handle
    c=[k for k in range(1,len(op)) if op[k]<0.9<=op[k-1] and np.linalg.norm(p[k]-H)<0.08]
    if not c: return None
    i=c[0]; n=len(p); g=lambda k:min(i+k,n-1)
    hp=H[None,:]-np.c_[q,np.zeros(n),np.zeros(n)]          # handle position over time
    rel=p-hp                                               # TCP relative to moving handle
    # start of pull: TCP x moved 1cm back from close position
    s=next((k for k in range(i,n) if p[i,0]-p[k,0]>0.01),None)
    lag=(s-i) if s is not None else np.nan
    open_at_pull=op[s] if s is not None else np.nan
    # min gripper opening reached before pull start (how closed when pulling began)
    v=np.diff(p[i:g(40)],axis=0); sp=np.linalg.norm(v,axis=1)
    return dict(lag=lag,open_at_pull=open_at_pull,
        relx0=rel[i,0],relz0=rel[i,2],rely0=rel[i,1],
        drel15=np.linalg.norm(rel[g(15)]-rel[i])*100,drel30=np.linalg.norm(rel[g(30)]-rel[i])*100,
        dz30=(rel[g(30),2]-rel[i,2])*100,dy30=(rel[g(30),1]-rel[i,1])*100,dx30=(rel[g(30),0]-rel[i,0])*100,
        vmax=sp.max()*100, vmean=sp.mean()*100,
        qmax=q.max()*100)
def show(name,R):
    R=[r for r in R if r]; print(f'{name} n={len(R)}')
    for k in R[0]:
        a=np.array([r[k] for r in R],float); a=a[~np.isnan(a)]
        print(f'   {k:13s} med {np.median(a):7.3f}  p10 {np.percentile(a,10):7.3f}  p90 {np.percentile(a,90):7.3f}')
O=[]
for ep in sorted(glob.glob(HOME+'/datasets/vla_lab/T7/oracle_raw/episode-*')):
    z=np.load(ep+'/trajectory.npz'); s=z['observation.state']; ee=z['observation.ee_pose'][:,:3]
    q=np.array([json.loads(l)['articulations']['storage_furniture_right_group_1']['data']['joint_pos'][0][0] for l in open(ep+'/success_state.jsonl')])
    m=min(len(q),len(ee)); O.append(analyse(ee[:m],np.abs(s[:m,14])/0.045,q[:m]))
show('ORACLE',O)
for root in sys.argv[1:]:
    G={'success':[],'slip':[],'other_fail':[]}
    for f in glob.glob(f'{HOME}/vla_lab_runs/{root}/T7/*.npz'):
        z=np.load(f); tr=[json.loads(x) for x in z['trace']]
        p=np.array([t['tcp_left'] for t in tr]); op=np.array([t['open_left'] for t in tr]); q=np.array([t['StorageFurniture136_Drawer001_joint'] for t in tr])
        r=analyse(p,op,q)
        if r is None: continue
        k='success' if bool(z['success']) else ('slip' if q.max()<0.069 else 'other_fail')
        G[k].append(r)
    for k,v in G.items():
        if v: show(f'{root} {k}',v)
