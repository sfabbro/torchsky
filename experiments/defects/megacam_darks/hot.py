"""Which of the hits that were cut out of our MegaCam darks lie on pixels that are bright in the other darks of the same weeks as well?

hot.py k/n -> hot_k.npz: one row per hit of the library"""

import json
import os
import sys
import numpy as np
import torch
import torchfits
from scipy import ndimage as ndi

torch.set_num_threads(1)
D = "/dev/shm/md/"
E = np.ones((3, 3))
part, parts = (int(v) for v in sys.argv[1].split("/"))


def flat(path):
    """Both amplifiers in electrons without their column and row pattern, as when the library was made"""
    h = torchfits.read_header(path, hdu=1)
    d = torchfits.read(path, hdu=1).float()
    o = []
    for a, x0 in enumerate((32, 1056)):
        x = d[0:4612, x0 : x0 + 1024].clone()
        x = x - x.median(0, keepdim=True).values
        x = x - x.median(1, keepdim=True).values
        o.append(x * float(h.get("GAINA" if a == 0 else "GAINB", 1.6)))
    return o, float(h.get("EXPTIME", 0)), float(h.get("MJD-OBS", 0))


def hits(x):
    """Same as hits() of crlib.py, with the place and the pixels of each hit"""
    s = 1.4826 * x.abs().median().item()
    X = x.numpy()
    core, grow = X > 6 * s, X > 2.5 * s
    bad = ndi.binary_dilation(core.sum(0) > 12, iterations=1)
    L, n = ndi.label(grow, E)
    keep = np.unique(L[core & ~bad[None]])
    keep = keep[keep > 0]
    sl = ndi.find_objects(L)
    out = []
    for k in keep:
        r, c = sl[k - 1]
        if bad[c].any():
            continue
        if (
            min(r.stop + 2, 4612) - max(r.start - 2, 0) > 200
            or min(c.stop + 2, 1024) - max(c.start - 2, 0) > 200
        ):
            continue
        out.append((k, r, c))
    return s, L, out, X, bad


if __name__ == "__main__":
    plan = json.load(open("plan.json"))
    rows = []
    names = sorted(plan)[part::parts]
    info = []
    for name in names:
        own = D + name
        if not os.path.exists(own):
            print("no", name)
            continue
        fs = [D + f"{j}d_{name[9:11]}.fits.fz" for j, _ in plan[name]["others"]]
        fs = [f for f in fs if os.path.exists(f)]
        if len(fs) < 5:
            print("few", name, len(fs))
            continue
        me, ex, day = flat(own)
        them = [flat(f) for f in fs]
        for a in range(2):
            st = torch.stack([t[0][a] for t in them])
            mast = st.median(0).values.numpy()
            low = st.kthvalue(2, 0).values.numpy()
            sm = 1.4826 * np.median(np.abs(mast))
            s, L, H, X, bad = hits(me[a])
            n0 = len(rows)
            for k, r, c in H:
                m = L[r, c] == k
                v = X[r, c][m]
                w = mast[r, c][m]
                second = low[r, c][m]
                i = int(np.argmax(v))
                rows.append(
                    (
                        sorted(plan).index(name),
                        a,
                        r.start,
                        c.start,
                        m.sum(),
                        v.sum(),
                        v.max(),
                        w.sum(),
                        w[i],
                        second[i],
                        s,
                        sm,
                        ex,
                        v[v > 6 * s].sum(),
                        w[v > 6 * s].sum(),
                        (v > 6 * s).sum(),
                    )
                )
            q = np.array(rows[n0:])
            info.append(
                (
                    name,
                    a,
                    len(H),
                    float((q[:, 8] > 0.5 * q[:, 6]).mean()),
                    float(((mast > 6 * s) & ~bad[None]).sum()),
                )
            )
        print(
            name,
            len(fs),
            [(i[2], round(i[3], 3), i[4]) for i in info[-2:]],
            "noise",
            round(s, 2),
            round(sm, 2),
            flush=True,
        )
    np.savez(
        f"hot_{part}.npz", rows=np.array(rows, np.float64), names=np.array(sorted(plan))
    )
