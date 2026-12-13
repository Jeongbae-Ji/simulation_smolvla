import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
# T7: pull-direction misalignment vs finger widening. Drawer moves only along -x,
# so TCP motion in y/z during the pull is force against the handle.
import json,glob,numpy as np,sys
H=np.array([0.5804,0.18,0.9874])
def feat(p,op,q):
    c=[k for k in range(1,len(op)) if op[k]<0.9<=op[k-1] and np.linalg.norm(p[k]-H)<0.08]
    if not c: return None
    i=c[0]; n=len(p)
    s=next((k for k in range(i,n) if p[i,0]-p[k,0]>0.01),None)
    if s is None: return None
    e=min(s+20,n-1); d=p[e]-p[s-10] if s-10>i else p[e]-p[i]   # motion over the first part of the pull
    lat=np.hypot(d[1],d[2]); ax=-d[0]
    seg=p[i:min(s+20,n)]; sp=np.linalg.norm(np.diff(seg,axis=0),axis=1)
    omin=op[i:s+1].min(); owid=op[s:min(s+25,n)].max()-omin
    return dict(angle_deg=np.degrees(np.arctan2(lat,ax)), dy_cm=d[1]*100, dz_cm=d[2]*100, dx_cm=d[0]*100,
                speed_cm_step=np.median(sp[-20:])*100, open_min=omin, finger_widen=owid,
                grasp_dz_cm=(p[i,2]-H[2])*100, grasp_dy_cm=(p[i,1]-H[1])*100, qmax_cm=q.max()*100)
def show(name,R):
    R=[r for r in R if r]; print(f'{name} n={len(R)}')
    for k in R[0]:
        a=np.array([r[k] for r in R]); print(f'   {k:14s} med {np.median(a):7.2f}  [p25 {np.percentile(a,25):7.2f}, p75 {np.percentile(a,75):7.2f}]')
O=[]
for ep in sorted(glob.glob(HOME+'/datasets/vla_lab/T7/oracle_raw/episode-*'))[:5]:
    z=np.load(ep+'/trajectory.npz'); s=z['observation.state']; ee=z['observation.ee_pose'][:,:3]
    q=np.array([json.loads(l)['articulations']['storage_furniture_right_group_1']['data']['joint_pos'][0][0] for l in open(ep+'/success_state.jsonl')])
    m=min(len(q),len(ee)); O.append(feat(ee[:m],np.abs(s[:m,14])/0.045,q[:m]))
show('ORACLE',O)
for root in sys.argv[1:]:
    G={'success':[],'slip(<6.9cm)':[],'opened_but_fail':[]}
    for f in glob.glob(f'{HOME}/vla_lab_runs/{root}/T7/*.npz'):
        z=np.load(f); tr=[json.loads(x) for x in z['trace']]
        p=np.array([t['tcp_left'] for t in tr]); op=np.array([t['open_left'] for t in tr]); q=np.array([t['StorageFurniture136_Drawer001_joint'] for t in tr])
        r=feat(p,op,q)
        if r is None: continue
        k='success' if bool(z['success']) else ('slip(<6.9cm)' if q.max()<0.069 else 'opened_but_fail')
        G[k].append(r)
    for k,v in G.items():
        if v: show(f'{root} {k}',v)
    allr=[r for v in G.values() for r in v]
    a=np.array([[r['angle_deg'],r['finger_widen'],r['qmax_cm'],r['speed_cm_step'],r['grasp_dz_cm']] for r in allr])
    print('  spearman-ish corr (pearson on ranks): angle~widen %.2f  angle~qmax %.2f  widen~qmax %.2f  speed~qmax %.2f  graspdz~qmax %.2f' % tuple(
        np.corrcoef(np.argsort(np.argsort(a[:,x])),np.argsort(np.argsort(a[:,y])))[0,1] for x,y in [(0,1),(0,2),(1,2),(3,2),(4,2)]))
