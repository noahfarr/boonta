import glob, os, re
from collections import defaultdict
import numpy as np

rows = defaultdict(list)
for path in sorted(glob.glob(os.path.expanduser("~/mpi_sweep/runs/*/metrics.npz"))):
    name = os.path.basename(os.path.dirname(path))
    count, horizon, seed = map(int, re.findall(r"\d+", name))
    d = np.load(path)
    if "training/episode_return" not in d.files:
        continue
    steps, returns, sps = d["steps"].ravel(), d["training/episode_return"].ravel(), d["monitor/SPS"].ravel()
    if steps[-1] < 20000:
        continue
    solved = steps[np.flatnonzero(returns >= -200)]
    first = solved[0] if len(solved) else np.nan
    rows[(count, horizon)].append((first, np.nanmean(returns[-5:]), np.nanmean(sps[1:])))

print(f"{'rollouts':>8} {'horizon':>7} {'seeds':>5} {'steps to -200 (median, range)':>30} {'last 5k return':>15} {'SPS':>6}")
for (count, horizon), runs in sorted(rows.items()):
    first, last, sps = map(np.array, zip(*runs))
    solved = first[~np.isnan(first)]
    span = f"{np.median(solved):.0f} ({solved.min():.0f}-{solved.max():.0f})" if len(solved) else "never"
    print(f"{count:>8} {horizon:>7} {len(runs):>5} {span + f' {len(solved)}/{len(runs)} solved':>30} {last.mean():>9.0f} ± {last.std():<4.0f} {sps.mean():>6.0f}")
