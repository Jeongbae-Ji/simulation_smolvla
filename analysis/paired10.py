import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
# paired per-seed comparison, all 10 tasks: new run vs two baseline seeds (exact two-sided sign test)
import glob,numpy as np,os,sys
from math import comb
B=HOME+'/vla_lab_runs/'
R=dict(a.split('=') for a in sys.argv[1:])
def p2(a,b):
    n=a+b
    if n==0: return 1.0
    k=min(a,b); return min(1.0,2*sum(comb(n,i) for i in range(k+1))/2**n)
names=list(R); new=names[-1]
for T in [f'T{i}' for i in range(1,11)]:
    S={k:{os.path.basename(f):bool(np.load(f)['success']) for f in glob.glob(f'{B}{d}/{T}/*.npz')} for k,d in R.items()}
    seeds=sorted(set.intersection(*[set(v) for v in S.values()]))
    v={k:np.array([S[k][s] for s in seeds]) for k in R}
    out=f'{T} n{len(seeds)} '+' '.join(f'{k}={v[k].sum()}' for k in R)
    for k in names[:-1]:
        a=int((v[new]&~v[k]).sum()); b=int((~v[new]&v[k]).sum())
        out+=f' | {new} vs {k}: +{a} -{b} p={p2(a,b):.3g}'
    print(out)
