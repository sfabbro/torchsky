"""Which raw darks make the master of each of our dark frames: same exposure time, the nearest in time, at most eight"""

import csv
import json
import collections
import numpy as np

L = {}
for f in ("r0.csv", "r1.csv", "r2.csv", "d.csv"):
    for r in csv.DictReader(open(f)):
        L[r["observationID"].rstrip("d")] = (
            float(r["time_exposure"] or 0),
            float(r["time_bounds_lower"] or 0),
        )
src = np.unique(np.load("crlib.npz")["src"])
need = collections.defaultdict(list)
plan = {}
miss = []
for s in src:
    i, c = s[:7], int(s[9:11])
    if i not in L:
        miss.append(i)
        continue
    e, t = L[i]
    near = sorted(
        (abs(t2 - t), j)
        for j, (e2, t2) in L.items()
        if abs(e2 - e) < 2 and j != i and abs(t2 - t) < 40
    )[:8]
    plan[s] = dict(exptime=e, others=[(j, round(d, 2)) for d, j in near])
    for j in [i] + [j for _, j in near]:
        need[j].append(c)
print("without an entry", sorted(set(miss)))
json.dump(plan, open("plan.json", "w"))
n = np.array([len(p["others"]) for p in plan.values()])
print(
    "others per frame",
    np.bincount(n),
    "largest distance in days",
    max(p["others"][-1][1] for p in plan.values() if p["others"]),
    "cutouts",
    sum(len(set(v)) for v in need.values()),
    "exposures",
    len(need),
)
json.dump({k: sorted(set(v)) for k, v in need.items()}, open("need.json", "w"))
