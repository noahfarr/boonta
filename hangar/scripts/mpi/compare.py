import csv, glob, os, re, sys
from collections import defaultdict
import numpy as np

def load(pattern):
    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.expanduser(pattern))):
        name = os.path.basename(os.path.dirname(path))
        key = re.sub(r"_seed\d+", "", name)
        rows = list(csv.DictReader(open(path)))
        groups[key].append({k: np.array([float(r[k]) for r in rows]) for k in rows[0]})
    return groups

print(f"{'setting':34s} {'seeds':>5} {'bad ckpts per seed (of 76)':>28} {'late eval per seed':>34} {'value over':>10}")
for pattern in sys.argv[1:]:
    for key, runs in sorted(load(pattern).items()):
        bad, late_eval, over = [], [], []
        for d in runs:
            late = d["step"] >= 5000
            bad.append(int((late & (d["eval_return"] < -300)).sum()))
            late_eval.append(d["eval_return"][late].mean())
            over.append((d["value_start"] - d["value_true"])[late].mean())
        print(f"{key:34s} {len(runs):>5} {str(bad):>28} {str([int(x) for x in late_eval]):>34} {np.mean(over):>10.0f}")
