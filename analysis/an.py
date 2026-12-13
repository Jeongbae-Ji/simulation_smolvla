import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
import sys, json, glob, collections, numpy as np
sys.path.insert(0, HOME+'/lightwheel_rby1_transfer/vla_lab/scripts')
from failure_analysis import classify
J="StorageFurniture136_Drawer001_joint"
for root in [HOME+"/vla_lab_runs/eval_smolvla_t1_t10",HOME+"/vla_lab_runs/eval_nas10"]:
  for T in ["T4","T7"]:
    eps=json.load(open(f"{root}/{T}/episodes.json"))
    cnt=collections.Counter(); qm=[]; dists=[]; grip=[]
    for e in eps:
        z=np.load(f"{root}/{T}/episode_seed{e['seed']}.npz")
        tr=[json.loads(x) for x in z['trace']]; m=json.loads(str(z['landmarks']))
        q=np.array([r[J] for r in tr]); h=np.array(m['handle']); qmax=q.max(); qm.append(qmax)
        if qmax>0.003:
            ip=int(np.argmax(q>=0.95*qmax)); r=tr[ip]
            dists.append(np.linalg.norm(np.array(r['tcp_left'])-(h-[q[ip],0,0]))); grip.append(r['open_left'])
        else:
            # closest approach of left tcp to handle
            d=min(np.linalg.norm(np.array(r['tcp_left'])-h) for r in tr); dists.append(d); grip.append(np.nan)
        if e['success']: cnt['success']+=1
        else:
            s,w=classify(T,tr,m); cnt[s]+=1
    qm=np.array(qm); dists=np.array(dists)
    print(root.split('/')[-1],T,dict(cnt))
    print(f"   drawer max open: median {np.median(qm):.3f}, never opened(<3mm) {np.sum(qm<0.003)}, ")
    print(f"   handle dist at pull-peak: median {np.median(dists)*100:.1f}cm  p25 {np.percentile(dists,25)*100:.1f} p75 {np.percentile(dists,75)*100:.1f}; grip open median {np.nanmedian(grip):.2f}")
