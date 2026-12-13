import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
import numpy as np,glob,json,sys
for T in sys.argv[1:]:
  for r in ['eval_smolvla_t1_t10','eval_dart']:
    J=[];D=[];M=[];S=[]
    for f in sorted(glob.glob(f'{HOME}/vla_lab_runs/{r}/{T}/*.npz')):
      z=np.load(f); a=z['actions']; arm=a[:,:14] if a.shape[1]>=14 else a
      d=np.abs(np.diff(arm,axis=0)); J.append(np.median(d.sum(1))); D.append(np.percentile(d.sum(1),99))
      S.append(bool(z['success']))
      tr=[json.loads(x) for x in z['trace']]
      if 'microjoint' in tr[0]: M.append(max(abs(np.array(t['microjoint']).ravel()).max() for t in tr))
    s=f"{T} {r:22s} succ {sum(S)}/{len(S)} |da| median {np.median(J):.4f} p99 {np.median(D):.4f}"
    if M:
      M=np.array(M); S=np.array(S); s+=f" | max door angle fail: med {np.median(M[~S]):.2f} (n={(~S).sum()}) succ {np.median(M[S]):.2f}" if (~S).any() else ""
    print(s)
