"""H7: classify what the policy did in the T4/T8 scenes (identical objects) from the eval traces.
drawer  = top drawer opened > 5 cm                      (T4 behaviour)
lift    = middle bowl raised > 3 cm                      (start of T8 behaviour)
stack   = at the end the middle bowl sits on the back bowl (xy < 5 cm, z > back + 1 cm)
moved   = any bowl moved > 2 cm in total
Usage: h7_behavior.py <eval_dir> [<eval_dir> ...]   (each with T4/ and/or T8/ episode_seed*.npz)"""
import glob, json, os, sys
import numpy as np

def classify(f):
    tr = [json.loads(s) for s in np.load(f)["trace"]]
    a, z = tr[0], tr[-1]
    drawer = max(s["StorageFurniture136_Drawer001_joint"] for s in tr) > 0.05
    mb0 = np.array(a["middle_bowl"]); lift = max(s["middle_bowl"][2] for s in tr) - mb0[2] > 0.03
    m, b = np.array(z["middle_bowl"]), np.array(z["back_bowl"])
    stack = np.linalg.norm(m[:2] - b[:2]) < 0.05 and m[2] > b[2] + 0.01
    moved = any(max(np.linalg.norm(np.array(s[k]) - np.array(a[k])) for s in tr) > 0.02
                for k in ("front_bowl", "middle_bowl", "back_bowl"))
    return drawer, lift, stack, moved

for d in sys.argv[1:]:
    for T in ("T4", "T8"):
        fs = sorted(glob.glob(os.path.join(os.path.expanduser(d), T, "episode_seed*.npz")))
        if not fs:
            continue
        sj = os.path.join(os.path.expanduser(d), T, "summary.json")
        ins = json.load(open(sj))["instruction"] if os.path.exists(sj) else "?"
        r = np.array([classify(f) for f in fs])
        print(f"{d:28s} {T} scene | instr: {ins[:34]:34s} | n={len(fs):2d}  drawer {r[:,0].sum():2d}  "
              f"lift {r[:,1].sum():2d}  stack {r[:,2].sum():2d}  bowl moved {r[:,3].sum():2d}")
