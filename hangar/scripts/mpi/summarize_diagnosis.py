import csv, glob, os, re
from collections import defaultdict
import numpy as np

groups = defaultdict(list)
for path in sorted(glob.glob(os.path.expanduser("~/mpi_sweep/diagnose/*/diagnosis.csv"))):
    count, horizon, seed = map(int, re.findall(r"\d+", os.path.basename(os.path.dirname(path))))
    rows = list(csv.DictReader(open(path)))
    data = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    groups[(count, horizon)].append((seed, data))

for (count, horizon), runs in sorted(groups.items()):
    print(f"\n== rollouts {count}, horizon {horizon}")
    for seed, d in runs:
        late = d["step"] >= 5000
        ret = d["eval_return"][late]
        worst = np.argmin(d["eval_return"] + np.where(late, 0, 1e9))
        gap = d["objective_imagined"] - d["objective_real"]
        over = d["value_start"] - d["value_true"]
        err = d[f"observation_error_{horizon}"]
        # around collapses (eval return below -300 after 5k) compared with the good checkpoints after 5k
        bad = late & (d["eval_return"] < -300)
        good = late & (d["eval_return"] >= -200)
        def m(x, mask): return f"{np.mean(x[mask]):8.2f}" if mask.any() else "     n/a"
        print(f"seed {seed}: late eval {ret.mean():7.0f} (worst {d['eval_return'][worst]:6.0f} at {int(d['step'][worst])}), "
              f"{bad.sum():2d} bad/{late.sum()} late ckpts | good vs bad: imag-real gap {m(gap, good)} {m(gap, bad)}, "
              f"err_h {m(err, good)} {m(err, bad)}, value over {m(over, good)} {m(over, bad)}")
