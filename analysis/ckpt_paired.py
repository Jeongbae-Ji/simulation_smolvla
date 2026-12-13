import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
# paired per-seed comparison of checkpoints on same seeds
import glob,numpy as np,os
import sys
R=dict(a.split('=') for a in sys.argv[1:]) if len(sys.argv)>1 else {'15k':'eval_ckpt15k','20k':'eval_ckpt20k','25k':'eval_smolvla_t1_t10'}
B=HOME+'/vla_lab_runs/'
for T in ['T1','T7','T8']:
    S={}
    for k,d in R.items():
        S[k]={os.path.basename(f):bool(np.load(f)['success']) for f in glob.glob(f'{B}{d}/{T}/*.npz')}
    seeds=sorted(set.intersection(*[set(v) for v in S.values()]))
    v=np.array([[S[k][s] for k in R] for s in seeds])
    print(T,'n',len(seeds),'succ',v.sum(0).tolist(),
      '| all succ',int(v.all(1).sum()),'all fail',int((~v).all(1).sum()),'mixed',int((v.any(1)&~v.all(1)).sum()))
    for a,b in ([(0,2),(1,2),(0,1)] if len(R)==3 else [(0,1)]):
        ka,kb=list(R)[a],list(R)[b]
        print(f'   {ka} vs {kb}: only {ka} {int((v[:,a]&~v[:,b]).sum())}, only {kb} {int((~v[:,a]&v[:,b]).sum())}')
