"""T5 microwave: per-episode door angle profile for one or more eval dirs.
usage: t5_door.py name=evaldir ..."""
import sys, json, glob, os
import numpy as np
NEED = 0.6 * np.pi / 2
def ep(f):
    d = np.load(f)
    tr = [json.loads(s) for s in d['trace']]
    q = np.array([r.get('microjoint', 0.0) for r in tr])
    tcp = np.array([r['tcp_right'] for r in tr]); op = np.array([r['open_right'] for r in tr])
    h = np.array(json.loads(str(d['landmarks']))['handle'])
    dist = np.linalg.norm(tcp - h, axis=1)
    # door angle at first step where it reaches its max (within 0.01)
    imax = int(np.argmax(q >= q.max() - 0.01))
    # step where door first exceeds 0.25 rad (push phase started)
    i25 = int(np.argmax(q > 0.25)) if (q > 0.25).any() else -1
    # after door stops: where is the hand? z of tcp at end, distance from home start
    home = tcp[0]
    return dict(seed=int(os.path.basename(f)[12:18]), ok=bool(d['success']), n=len(q), qmax=q.max(), qend=q[-1],
                t_max=imax, t25=i25, hand_home_end=float(np.linalg.norm(tcp[-1] - home)),
                tcp_z_max=float(tcp[:, 2].max()), closed_end=bool(op[-1] < 0.5),
                t_return=int(np.argmax(np.linalg.norm(tcp - home, axis=1)[imax:] < 0.03)) + imax if (np.linalg.norm(tcp - home, axis=1)[imax:] < 0.03).any() else -1)
res = {}
for a in sys.argv[1:]:
    name, dr = a.split('=')
    res[name] = {e['seed']: e for e in map(ep, sorted(glob.glob(f'{dr}/T5/episode_seed*.npz')))}
for name, r in res.items():
    v = list(r.values()); ok = [e for e in v if e['ok']]; bad = [e for e in v if not e['ok']]
    print(f'== {name}: success {len(ok)}/{len(v)}')
    for lab, g in (('success', ok), ('fail', bad)):
        if not g: continue
        f = lambda k: np.median([e[k] for e in g])
        print(f'  {lab:7s} n={len(g):2d} qmax med {f("qmax"):.3f}  qend {f("qend"):.3f}  steps {f("n"):.0f}  t_max {f("t_max"):.0f}  t25 {f("t25"):.0f}')
    for e in bad:
        print(f'    seed {e["seed"]} qmax {e["qmax"]:.3f} qend {e["qend"]:.3f} t25 {e["t25"]} t_max {e["t_max"]} return_home@{e["t_return"]} closed_end {e["closed_end"]}')
if len(res) == 2:
    (n1, a), (n2, b) = res.items()
    s = sorted(set(a) & set(b))
    print('paired: only', n1, sum(a[k]['ok'] and not b[k]['ok'] for k in s), '| only', n2, sum(b[k]['ok'] and not a[k]['ok'] for k in s))
print(f'(success needs door >= {NEED:.3f} rad)')
